import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from overcooked_physics.expressions import RobotExpressions
from overcooked_physics.geometry import grid_to_world
from overcooked_physics.items import ItemPhysics
from overcooked_physics.manipulation import ManipulationController
from overcooked_physics.scene_assets import load_mujoco_model


def angle_error(target, current):
    return (target - current + np.pi) % (2 * np.pi) - np.pi


class MujocoKitchen:
    def __init__(self, scene_file, mdp, render=False, render_width=960, render_height=720, speed=1.2):
        self.scene_file = Path(scene_file).resolve()
        self.mdp = mdp
        self.speed = speed
        self.model = load_mujoco_model(self.scene_file)
        self.data = mujoco.MjData(self.model)
        self._initial_qpos = self.data.qpos.copy()
        self.renderer = (
            mujoco.Renderer(self.model, height=render_height, width=render_width) if render else None
        )
        self.actuators = {
            f"{robot}_{name}": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{robot}_{name}")
            for robot in ("robot_A", "robot_B")
            for name in ("fl_motor", "fr_motor", "rl_motor", "rr_motor", "fx", "fy", "roll", "pitch", "yaw")
        }
        self.joints = {
            agent: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot_{label}_chassis")
            for agent, label in enumerate(("A", "B"))
        }
        if any(joint < 0 for joint in self.joints.values()) or any(
            index < 0 for index in self.actuators.values()
        ):
            raise ValueError("The scene must contain both official mecanum-humanoid robots")
        self.items = ItemPhysics(self.model, self.data, mdp)
        self.manipulation = ManipulationController(self.model, self.data, self.items)
        self.expressions = RobotExpressions(self.model, self.data)
        self.pot_geoms = {
            position: self._body_geoms(f"pot_{position[0]}_{position[1]}")
            for position in mdp.get_pot_locations()
        }
        self.yaw_reference = np.zeros(2)
        # World-frame velocity commands (vx, vy, yaw rate), retained between actions.
        self._drive_velocity = np.zeros((2, 3))
        self.position_overrides = {}
        self._backout = {}

    def leave_station(self, agent, state):
        """Reverse into the aisle before turning a chassis parked against a counter."""
        parked = self.position_overrides.pop(agent, None)
        if parked is None:
            return
        centre = self.world_position(state.players[agent].position)
        yaw = self.target_yaw(agent, state)
        front = np.array([np.cos(yaw), np.sin(yaw)])
        if (parked - centre) @ front > 0.04:
            self._backout[agent] = (centre, yaw)

    def set_interaction_pose(self, agent, state, target_grid, offset=0.12):
        player_position = self.world_position(state.players[agent].position)
        direction = self.world_position(target_grid) - player_position
        direction /= np.linalg.norm(direction)
        self.position_overrides[agent] = player_position + offset * direction

    def control_position(self, agent, state):
        if agent in self.position_overrides:
            return np.array(self.position_overrides[agent])
        return self.world_position(state.players[agent].position)

    def _body_geoms(self, name):
        body = self.model.body(name)
        return [int(body.geomadr[0]) + offset for offset in range(int(body.geomnum[0]))]

    def world_position(self, grid_position):
        return np.array(grid_to_world(grid_position, self.mdp.shape))

    def target_yaw(self, agent, state):
        dx, dy = state.players[agent].orientation
        return float(np.arctan2(-dy, dx))

    def robot_position(self, agent):
        return np.array(self.data.body(f"robot_{'A' if agent == 0 else 'B'}").xpos[:2])

    def robot_yaw(self, agent):
        w, x, y, z = self.data.body(f"robot_{'A' if agent == 0 else 'B'}").xquat
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def reset(self, state):
        self.position_overrides = {}
        self._backout.clear()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = 0
        self.data.ctrl[:] = 0
        self._drive_velocity.fill(0)
        self.items.reset()
        for agent, player in enumerate(state.players):
            joint = self.joints[agent]
            address = self.model.jnt_qposadr[joint]
            x, y = self.world_position(player.position)
            yaw = self.target_yaw(agent, state)
            self.data.qpos[address : address + 3] = [x, y, self._initial_qpos[address + 2]]
            self.data.qpos[address + 3 : address + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.data.qvel[self.model.jnt_dofadr[joint] : self.model.jnt_dofadr[joint] + 6] = 0
        self.manipulation.reset()
        self.expressions.reset()
        mujoco.mj_forward(self.model, self.data)
        self.sync_state(state)

    def sync_state(self, state):
        for agent, player in enumerate(state.players):
            self.yaw_reference[agent] = self.target_yaw(agent, state)
        self.items.sync(state)
        self.manipulation.soup.sync(state)
        for position, geoms in self.pot_geoms.items():
            self._set_pot(geoms, state.objects.get(position))
        mujoco.mj_forward(self.model, self.data)

    def _set_pot(self, geoms, soup):
        fill = self.model.geom(geoms[5])
        progress = 0 if soup is None or soup.is_idle else min(1, soup._cooking_tick / soup.cook_time)
        fill.size[0] = max(0.001, 0.20 * progress)
        fill.pos[0] = -0.20 + 0.20 * progress
        fill.rgba = [0.20, 0.80, 0.30, 1] if soup is not None and soup.is_ready else [0.95, 0.55, 0.10, 1]

    def check_drops(self):
        return self.items.check_drops()

    def drive(self, state):
        dt = self.model.opt.timestep
        response_time = max(dt, 0.045)
        for agent in range(len(state.players)):
            robot = self.manipulation.robots[agent]
            task = robot["active"]
            base_locked = task is not None and task.get("started", False)
            target_position = task["base_position"] if base_locked else self.control_position(agent, state)
            # The official state is committed after settling. Steer toward
            # this action's predicted heading during the move itself.
            self.yaw_reference[agent] = self.target_yaw(agent, state)
            target_yaw = task["base_yaw"] if base_locked else self.yaw_reference[agent]
            if agent in self._backout:
                centre, yaw = self._backout[agent]
                # The chassis corners sweep 0.336 m. Leave room within a
                # half-cell (0.4 m) for both this arc and the folded arms.
                if np.linalg.norm(centre - self.robot_position(agent)) < 0.03:
                    del self._backout[agent]
                else:
                    target_position, target_yaw = centre, yaw
            delta = target_position - self.robot_position(agent)
            dof = self.model.jnt_dofadr[self.joints[agent]]
            measured = self.data.qvel[dof : dof + 6]
            holding = robot["grasped"]
            speed_limit = 0.12 if base_locked else 0.35 if holding else self.speed
            yaw_limit = 0.3 if base_locked else 0.8 if holding else 3.0
            acceleration = 1.0 if holding else 3.2
            yaw_acceleration = 2.0 if holding else 7.5

            # Limit the vector change so diagonal and axial moves share the
            # same acceleration bound. Filter small corrections near the goal.
            velocity = 3.5 * delta - 0.7 * measured[:2]
            speed = float(np.linalg.norm(velocity))
            if speed > speed_limit:
                velocity *= speed_limit / speed
            command = self._drive_velocity[agent]
            change = velocity - command[:2]
            command[:2] += change * (dt / max(response_time, np.linalg.norm(change) / acceleration))

            yaw = self.robot_yaw(agent)
            error = angle_error(target_yaw, yaw)
            # Keep turning in the same direction near the +/-pi branch cut.
            if abs(error) > np.pi - 0.06 and command[2] * error < 0:
                error -= np.copysign(2 * np.pi, error)
            rate = np.clip(3.0 * error - 0.25 * measured[5], -yaw_limit, yaw_limit)
            change = rate - command[2]
            command[2] += change * (dt / max(response_time, abs(change) / yaw_acceleration))
            # Feed the yaw servo a moving target, so its position term also
            # ramps up. Compensate for the lower wheel rates under load.
            lead = 1.35 if holding else 1.0 / 3.0
            self.set_controls(agent, *command, yaw + lead * command[2])

    def manipulation_ready(self, agent, state):
        position_error = np.linalg.norm(self.control_position(agent, state) - self.robot_position(agent))
        dof = self.model.jnt_dofadr[self.joints[agent]]
        return bool(
            position_error < 0.05
            and abs(angle_error(self.yaw_reference[agent], self.robot_yaw(agent))) < 0.24
            and np.linalg.norm(self.data.qvel[dof : dof + 2]) < 0.35
        )

    def agent_at_target(self, agent, state):
        if agent in self._backout:
            return False
        position_error = np.linalg.norm(self.control_position(agent, state) - self.robot_position(agent))
        dof = self.model.jnt_dofadr[self.joints[agent]]
        return bool(
            position_error < 0.055
            and abs(angle_error(self.yaw_reference[agent], self.robot_yaw(agent))) < 0.06
            and np.linalg.norm(self.data.qvel[dof : dof + 2]) < 0.12
            and abs(self.data.qvel[dof + 5]) < 0.20
        )

    def at_targets(self, state, skip_agents=()):
        return all(
            self.agent_at_target(agent, state)
            for agent in range(len(state.players))
            if agent not in skip_agents
        )

    def tracking_errors(self, state):
        return [
            np.linalg.norm(self.world_position(player.position) - self.robot_position(agent))
            for agent, player in enumerate(state.players)
        ]

    def set_controls(self, agent, vx, vy, yaw_rate, target_yaw=None):
        robot = f"robot_{'A' if agent == 0 else 'B'}"
        yaw = self.robot_yaw(agent)
        local_vx = np.cos(yaw) * vx + np.sin(yaw) * vy
        local_vy = -np.sin(yaw) * vx + np.cos(yaw) * vy
        radius, arm_x, arm_y = 0.075, 0.22, 0.18
        speeds = {
            "fl": (local_vx - local_vy - yaw_rate * (arm_x + arm_y)) / radius,
            "fr": (local_vx + local_vy + yaw_rate * (arm_x + arm_y)) / radius,
            "rl": (local_vx + local_vy - yaw_rate * (arm_x + arm_y)) / radius,
            "rr": (local_vx - local_vy + yaw_rate * (arm_x + arm_y)) / radius,
        }
        wheel_commands = {"fl": speeds["rr"], "fr": speeds["fr"], "rl": speeds["rl"], "rr": speeds["fl"]}
        for corner, speed in wheel_commands.items():
            self.data.ctrl[self.actuators[f"{robot}_{corner}_motor"]] = np.clip(speed, -20, 20)
        joint = self.joints[agent]
        dof = self.model.jnt_dofadr[joint]
        world_vx, world_vy = self.data.qvel[dof : dof + 2]
        force_gain = 45.0 if self.manipulation.robots[agent]["grasped"] else 70.0
        force_limit = 100.0 if self.manipulation.robots[agent]["grasped"] else 160.0
        self.data.ctrl[self.actuators[f"{robot}_fx"]] = np.clip(
            force_gain * (vx - world_vx), -force_limit, force_limit
        )
        self.data.ctrl[self.actuators[f"{robot}_fy"]] = np.clip(
            force_gain * (vy - world_vy), -force_limit, force_limit
        )
        rotation = self.data.body(robot).xmat.reshape(3, 3)
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arctan2(-rotation[2, 0], np.linalg.norm(rotation[2, 1:]))
        self.data.ctrl[self.actuators[f"{robot}_roll"]] = np.clip(
            -45.0 * roll - 6.0 * self.data.qvel[dof + 3], -55, 55
        )
        self.data.ctrl[self.actuators[f"{robot}_pitch"]] = np.clip(
            -45.0 * pitch - 6.0 * self.data.qvel[dof + 4], -55, 55
        )
        yaw_error = angle_error(self.yaw_reference[agent] if target_yaw is None else target_yaw, yaw)
        self.data.ctrl[self.actuators[f"{robot}_yaw"]] = np.clip(
            4.0 * (yaw_rate - self.data.qvel[dof + 5]) + 2.0 * yaw_error, -24, 24
        )

    def step(self):
        mujoco.mj_step(self.model, self.data)
        self.expressions.update(self.manipulation.robots, self._drive_velocity, float(self.model.opt.timestep))

    def render(self, camera="overview"):
        if self.renderer is None:
            raise RuntimeError("Rendering was not enabled")
        # The overview reads north-up. Keep its flat station labels out of
        # the opposing product views, where the text would be upside down.
        options = mujoco.MjvOption()
        if camera == "overview":
            options.geomgroup[3] = 1
        self.renderer.update_scene(self.data, camera=camera, scene_option=options)
        return np.array(self.renderer.render(), copy=True)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
