import math

import mujoco
import numpy as np


OPERATION_EXPRESSIONS = {
    "pickup": "curious",
    "place": "careful",
    "fill": "focused",
    "cook": "content",
}


def _eye(y, z, width, height, tilt=0.0, arch=0.0):
    return [
        [y - width / 2, z - height / 2 - tilt / 2],
        [y, z + arch],
        [y + width / 2, z + height / 2 + tilt / 2],
    ]


def _mouth(width, bend, z=-0.020):
    return [[x * width, z + curve * bend] for x, curve in ((-0.5, 0), (-1 / 6, 1), (1 / 6, 1), (0.5, 0))]


def expression_points(name):
    if name == "curious":
        eyes = _eye(0.031, 0.006, 0.001, 0.023) + _eye(-0.031, 0.009, 0.001, 0.016)
        mouth = _mouth(0.016, 0.001)
    elif name in ("careful", "focused"):
        tilt = 0.004 if name == "focused" else 0.002
        eyes = _eye(0.031, 0.006, 0.019, 0.003, tilt=tilt) + _eye(
            -0.031, 0.006, 0.019, 0.003, tilt=-tilt
        )
        mouth = _mouth(0.026, 0)
    elif name == "content":
        eyes = _eye(0.031, 0.006, 0.015, 0.007, arch=0.002) + _eye(
            -0.031, 0.006, 0.015, 0.007, arch=0.002
        )
        mouth = _mouth(0.032, -0.0035)
    elif name == "happy":
        eyes = _eye(0.031, 0.006, 0.020, 0.001, arch=0.007) + _eye(
            -0.031, 0.006, 0.020, 0.001, arch=0.007
        )
        mouth = _mouth(0.036, -0.006)
    elif name == "sad":
        eyes = _eye(0.031, 0.006, 0.016, 0.007, tilt=-0.003, arch=-0.003) + _eye(
            -0.031, 0.006, 0.016, 0.007, tilt=0.003, arch=-0.003
        )
        mouth = _mouth(0.030, 0.005)
    else:
        eyes = _eye(0.031, 0.006, 0.001, 0.021) + _eye(-0.031, 0.006, 0.001, 0.021)
        mouth = _mouth(0.028, -0.002)
    return np.asarray(eyes + mouth, dtype=float)


class RobotExpressions:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.time = 0.0
        self.robots = {}
        for agent, label in enumerate(("A", "B")):
            names = [f"robot_{label}_face_{eye}_{segment}" for eye in ("left", "right") for segment in range(2)]
            names += [f"robot_{label}_face_mouth_{segment}" for segment in range(3)]
            geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names]
            if all(geom < 0 for geom in geoms):
                continue
            if any(geom < 0 for geom in geoms):
                raise ValueError(f"Incomplete expression geometry for robot_{label}")
            self.robots[agent] = {
                "geoms": geoms,
                "head": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"robot_{label}_head"),
                "points": expression_points("neutral"),
                "expression": "neutral",
                "feedback": "neutral",
                "feedback_time": 0.0,
                "last_result": None,
            }
        self._apply()

    def reset(self):
        self.time = 0.0
        for robot in self.robots.values():
            robot.update(
                points=expression_points("neutral"),
                expression="neutral",
                feedback="neutral",
                feedback_time=0.0,
                last_result=None,
            )
        self._apply()

    def _set_segment(self, geom, start, end):
        direction = np.array([0.0, *(end - start)])
        length = float(np.linalg.norm(direction))
        if length < 1e-7:
            self.model.geom_rgba[geom, 3] = 0
            return
        self.model.geom_rgba[geom, 3] = 1
        self.model.geom_pos[geom] = [0.1145, *(0.5 * (start + end))]
        self.model.geom_size[geom, 1] = length / 2
        z_axis = direction / length
        x_axis = np.array([1.0, 0.0, 0.0])
        y_axis = np.cross(z_axis, x_axis)
        rotation = np.column_stack((x_axis, y_axis, z_axis))
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
        self.model.geom_quat[geom] = quaternion

    def _apply(self):
        pairs = ((0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (8, 9))
        for robot in self.robots.values():
            points = robot["points"]
            head_position = self.data.xpos[robot["head"]]
            head_rotation = self.data.xmat[robot["head"]].reshape(3, 3)
            for geom, (start, end) in zip(robot["geoms"], pairs):
                self._set_segment(geom, points[start], points[end])
                self.data.geom_xpos[geom] = head_position + head_rotation @ self.model.geom_pos[geom]
                local_rotation = np.empty(9)
                mujoco.mju_quat2Mat(local_rotation, self.model.geom_quat[geom])
                self.data.geom_xmat[geom] = (head_rotation @ local_rotation.reshape(3, 3)).reshape(-1)

    def _blink(self, agent, points):
        period = 3.8 + 0.37 * agent
        phase = (self.time + 1.17 * agent) % period
        if phase >= 0.18:
            return points
        amount = math.sin(math.pi * phase / 0.18)
        points = points.copy()
        for start, centre_y in ((0, 0.031), (3, -0.031)):
            eye = points[start : start + 3]
            eye[:, 0] = centre_y + (eye[:, 0] - centre_y) * (1 - amount) + np.array([-0.009, 0, 0.009]) * amount
            eye[:, 1] = 0.006 + (eye[:, 1] - 0.006) * (1 - amount)
        return points

    def _expression(self, agent, robot, velocity, dt):
        state = self.robots[agent]
        result = robot["last_result"]
        if result is not state["last_result"]:
            state["last_result"] = result
            if result is not None:
                state["feedback"] = "happy" if result["success"] else "sad"
                state["feedback_time"] = 1.6
        task = robot["active"]
        if task is not None:
            state["feedback_time"] = 0.0
            if task.get("serve") and task.get("phase") == "handoff":
                return "happy"
            if task.get("serve"):
                return "content"
            return OPERATION_EXPRESSIONS.get(task["operation"], "focused")
        state["feedback_time"] = max(0.0, state["feedback_time"] - dt)
        if state["feedback_time"] > 0:
            return state["feedback"]
        if np.linalg.norm(velocity[:2]) > 0.035 or abs(velocity[2]) > 0.12:
            return "focused"
        if robot["grasped"]:
            return "content"
        return "neutral"

    def update(self, robots, velocities, dt):
        self.time += dt
        for agent, state in self.robots.items():
            name = self._expression(agent, robots[agent], velocities[agent], dt)
            state["expression"] = name
            target = self._blink(agent, expression_points(name))
            blend = 1.0 - math.exp(-dt / 0.055)
            state["points"] += (target - state["points"]) * blend
        self._apply()

    def expression(self, agent):
        return self.robots[agent]["expression"]
