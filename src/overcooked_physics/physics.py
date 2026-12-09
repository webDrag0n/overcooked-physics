import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco


class Transport3DEnv:
    def __init__(self, scene_file, seed=0, randomize=False, render=False, drive_model="kinematic",
                 render_width=800, render_height=600, custom_cameras=False):
        self.drive_model = drive_model
        self.custom_cameras = custom_cameras
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene_file).resolve()))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self._initial_qpos = np.array(self.data.qpos, copy=True)
        self.renderer = None
        if render:
            self.renderer = mujoco.Renderer(self.model, height=render_height, width=render_width)
        if drive_model == "mecanum":
            self.actuators = {
                f"{robot}_{corner}_motor": mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{robot}_{corner}_motor")
                for robot in ("robot_A", "robot_B") for corner in ("fl", "fr", "rl", "rr")
            }
            self.force_actuators = {
                f"{robot}_{channel}": mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{robot}_{channel}")
                for robot in ("robot_A", "robot_B") for channel in ("fx", "fy", "yaw")
            }
        else:
            self.actuators = {
                name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in ("A_vx", "A_vy", "A_w", "B_vx", "B_vy", "B_w")
            }
        self.joint_addresses = {
            name: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in ("A_x", "A_y", "A_yaw", "B_x", "B_y", "B_yaw",
                         "payload_free", "lettuce_free", "bread_free", "plate_free", "trash_free", "burger_free")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        }
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        if self.randomize:
            for joint in ("payload_free", "trash_free"):
                address = self.joint_addresses[joint]
                self.data.qpos[address:address + 2] += self.rng.uniform(-0.08, 0.08, size=2)
        mujoco.mj_forward(self.model, self.data)
        if self.drive_model == "mecanum":
            self.yaw_reference = {0: self.robot_yaw(0), 1: self.robot_yaw(1)}

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def joint_address(self, name):
        return self.joint_addresses[name]

    def robot_position(self, agent_idx):
        body_name = "robot_A" if agent_idx == 0 else "robot_B"
        return np.array(self.data.body(body_name).xpos[:2], dtype=float)

    def robot_yaw(self, agent_idx):
        if self.drive_model == "mecanum":
            body_name = "robot_A" if agent_idx == 0 else "robot_B"
            w, x, y, z = self.data.body(body_name).xquat
            return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        prefix = "A" if agent_idx == 0 else "B"
        return float(self.data.qpos[self.joint_addresses[f"{prefix}_yaw"]])

    def object_position(self, object_name):
        address = self.joint_addresses[f"{object_name}_free"]
        return np.array(self.data.qpos[address:address + 3], dtype=float)

    def set_object_pose(self, object_name, position, yaw=0.0):
        address = self.joint_addresses[f"{object_name}_free"]
        self.data.qpos[address:address + 3] = np.asarray(position, dtype=float)
        self.data.qpos[address + 3:address + 7] = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        dof = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{object_name}_free")]
        self.data.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_controls(self, agent_idx, vx, vy, yaw_rate):
        if self.drive_model == "mecanum":
            robot = "robot_A" if agent_idx == 0 else "robot_B"
            radius = 0.075
            arm_x, arm_y = 0.22, 0.18
            speeds = {
                "fl": (vx - vy - yaw_rate * (arm_x + arm_y)) / radius,
                "fr": (vx + vy + yaw_rate * (arm_x + arm_y)) / radius,
                "rl": (vx + vy - yaw_rate * (arm_x + arm_y)) / radius,
                "rr": (vx - vy + yaw_rate * (arm_x + arm_y)) / radius,
            }
            for corner, speed in {"fl": speeds["rr"], "fr": speeds["fr"],
                                  "rl": speeds["rl"], "rr": speeds["fl"]}.items():
                self.data.ctrl[self.actuators[f"{robot}_{corner}_motor"]] = np.clip(speed, -20, 20)
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{robot}_chassis")
            dof = self.model.jnt_dofadr[joint_id]
            current_vx, current_vy = self.data.qvel[dof], self.data.qvel[dof + 1]
            current_yaw_rate = self.data.qvel[dof + 5]
            yaw = self.robot_yaw(agent_idx)
            local_vx = np.cos(yaw) * vx + np.sin(yaw) * vy
            local_vy = -np.sin(yaw) * vx + np.cos(yaw) * vy
            yaw_error = (self.yaw_reference[agent_idx] - yaw + np.pi) % (2 * np.pi) - np.pi
            self.data.ctrl[self.force_actuators[f"{robot}_fx"]] = np.clip(30.0 * (local_vx - current_vx), -60, 60)
            self.data.ctrl[self.force_actuators[f"{robot}_fy"]] = np.clip(30.0 * (local_vy - current_vy), -60, 60)
            self.data.ctrl[self.force_actuators[f"{robot}_yaw"]] = np.clip(
                2.0 * (yaw_rate - current_yaw_rate) + 1.0 * yaw_error, -10, 10)
            return
        prefix = "A" if agent_idx == 0 else "B"
        for suffix in ("vx", "vy", "w"):
            self.data.ctrl[self.actuators[f"{prefix}_{suffix}"]] = 0.0
        dt = self.model.opt.timestep
        updates = (("x", vx), ("y", vy), ("yaw", yaw_rate))
        for suffix, velocity in updates:
            qpos_address = self.joint_addresses[f"{prefix}_{suffix}"]
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{suffix}")
            dof_address = self.model.jnt_dofadr[joint_id]
            self.data.qpos[qpos_address] += np.clip(velocity, -1.5, 1.5) * dt
            self.data.qvel[dof_address] = 0.0

    def render(self, camera="side"):
        if self.renderer is None:
            raise RuntimeError("Rendering was not enabled for this environment")
        self.renderer.update_scene(self.data, camera=camera)
        if camera == "side" and not self.custom_cameras:
            view = self.renderer.scene.camera[0]
            view.forward = np.array([0.0, 0.857142857, -0.514285714])
            view.up = np.array([0.0, 0.514285714, 0.857142857])
        return np.array(self.renderer.render(), copy=True)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
