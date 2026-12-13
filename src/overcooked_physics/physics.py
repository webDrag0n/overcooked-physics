import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from overcooked_physics.geometry import grid_to_world
from overcooked_physics.items import ItemPhysics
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
        self.renderer = mujoco.Renderer(self.model, height=render_height, width=render_width) if render else None
        self.actuators = {
            f"{robot}_{name}": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{robot}_{name}")
            for robot in ("robot_A", "robot_B")
            for name in ("fl_motor", "fr_motor", "rl_motor", "rr_motor", "fx", "fy", "yaw")
        }
        self.joints = {
            agent: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot_{label}_chassis")
            for agent, label in enumerate(("A", "B"))
        }
        if any(joint < 0 for joint in self.joints.values()) or any(index < 0 for index in self.actuators.values()):
            raise ValueError("The scene must contain both official mecanum robots")
        self.items = ItemPhysics(self.model, self.data, mdp)
        self.pot_geoms = {
            position: self._body_geoms(f"pot_{position[0]}_{position[1]}") for position in mdp.get_pot_locations()
        }
        self.yaw_reference = np.zeros(2)

    def _body_geoms(self, name):
        body = self.model.body(name)
        return [int(body.geomadr) + offset for offset in range(int(body.geomnum))]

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
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = 0
        self.data.ctrl[:] = 0
        self.items.reset()
        for agent, player in enumerate(state.players):
            joint = self.joints[agent]
            address = self.model.jnt_qposadr[joint]
            x, y = self.world_position(player.position)
            yaw = self.target_yaw(agent, state)
            self.data.qpos[address : address + 3] = [x, y, self._initial_qpos[address + 2]]
            self.data.qpos[address + 3 : address + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.data.qvel[self.model.jnt_dofadr[joint] : self.model.jnt_dofadr[joint] + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        self.sync_state(state)

    def sync_state(self, state):
        for agent, player in enumerate(state.players):
            self.yaw_reference[agent] = self.target_yaw(agent, state)
        self.items.sync(state)
        for position, geoms in self.pot_geoms.items():
            self._set_pot(geoms, state.objects.get(position))

    def _set_pot(self, geoms, soup):
        fill = self.model.geom(geoms[5])
        progress = 0 if soup is None or soup.is_idle else min(1, soup._cooking_tick / soup.cook_time)
        fill.size[0] = max(0.001, 0.20 * progress)
        fill.pos[0] = -0.20 + 0.20 * progress
        fill.rgba = [0.20, 0.80, 0.30, 1] if soup is not None and soup.is_ready else [0.95, 0.55, 0.10, 1]

    def check_drops(self):
        return self.items.check_drops()

    def drive(self, state):
        for agent in range(len(state.players)):
            delta = self.world_position(state.players[agent].position) - self.robot_position(agent)
            dof = self.model.jnt_dofadr[self.joints[agent]]
            velocity = 3.5 * delta - 0.7 * self.data.qvel[dof : dof + 2]
            speed = float(np.linalg.norm(velocity))
            if speed > self.speed:
                velocity *= self.speed / speed
            yaw_rate = float(np.clip(3.0 * angle_error(self.yaw_reference[agent], self.robot_yaw(agent)), -3.0, 3.0))
            self.set_controls(agent, velocity[0], velocity[1], yaw_rate)

    def at_targets(self, state):
        for agent, player in enumerate(state.players):
            position_error = np.linalg.norm(self.world_position(player.position) - self.robot_position(agent))
            dof = self.model.jnt_dofadr[self.joints[agent]]
            if position_error >= 0.055 or abs(angle_error(self.yaw_reference[agent], self.robot_yaw(agent))) >= 0.06:
                return False
            if np.linalg.norm(self.data.qvel[dof : dof + 2]) >= 0.12 or abs(self.data.qvel[dof + 5]) >= 0.20:
                return False
        return True

    def tracking_errors(self, state):
        return [
            np.linalg.norm(self.world_position(player.position) - self.robot_position(agent))
            for agent, player in enumerate(state.players)
        ]

    def set_controls(self, agent, vx, vy, yaw_rate):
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
        self.data.ctrl[self.actuators[f"{robot}_fx"]] = np.clip(30.0 * (vx - world_vx), -60, 60)
        self.data.ctrl[self.actuators[f"{robot}_fy"]] = np.clip(30.0 * (vy - world_vy), -60, 60)
        yaw_error = angle_error(self.yaw_reference[agent], yaw)
        self.data.ctrl[self.actuators[f"{robot}_yaw"]] = np.clip(
            2.0 * (yaw_rate - self.data.qvel[dof + 5]) + yaw_error, -10, 10
        )

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def render(self, camera="overview"):
        if self.renderer is None:
            raise RuntimeError("Rendering was not enabled")
        self.renderer.update_scene(self.data, camera=camera)
        return np.array(self.renderer.render(), copy=True)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
