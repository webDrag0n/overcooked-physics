"""Left-hand ladle choreography, driven by the actual pot, hand and dish poses."""

from math import atan2, cos, sin

import numpy as np

from overcooked_physics.soup import GRIP, LIP


def _rotation(yaw, pitch=0.0, roll=0.0):
    c, s = cos(yaw), sin(yaw)
    a, b = cos(pitch), sin(pitch)
    e, f = cos(roll), sin(roll)
    return np.array(
        [
            [c * a, c * b * f - s * e, c * b * e + s * f],
            [s * a, s * b * f + c * e, s * b * e - c * f],
            [-b, a * f, a * e],
        ]
    )


def _ease(value):
    t = min(1.0, max(0.0, value))
    return t**3 * (10 - 15 * t + 6 * t * t)


# The handle clips into the bracket on the left hip. The cup hangs straight down.
DOCK = np.array([0.165, 0.290, 0.490])
PARK_ANGLE = atan2(-GRIP[0], GRIP[2])
YAW = -1.14
TILT = -1.05


class LadleMotion:
    def __init__(self, controller):
        self.control = controller

    def _base(self, agent):
        body = self.control.data.body(self.control.robots[agent]["body"])
        return body.xpos, body.xmat.reshape(3, 3)

    def park(self, agent):
        position, axes = self._base(agent)
        rotation = axes @ _rotation(YAW, PARK_ANGLE)
        self.control.soup.set_ladle(agent, position + axes @ DOCK - rotation @ GRIP, rotation)

    def update(self, agent, task):
        c = self.control
        left = c.robots[agent]["arms"]["left"]
        pos, axes = self._base(agent)
        key = ("held", agent)
        bowl = c.object_position(key)
        if bowl is None or ("pot_soup", task["target_grid"]) not in c.items.assignments:
            c._fail(agent, task, "missing_bowl_or_soup")
            return
        task["phase_tick"] += 1
        phase = task["phase"]
        elapsed = task["phase_tick"] * c.dt
        dock = pos + axes @ DOCK
        grip = c._point(left, "handle")
        pot = np.array(task["world_position"]) - 0.04 * axes[:, 0]
        level = axes @ _rotation(YAW)
        aimed = bowl - 0.046 * level[:, 1] + [0, 0, 0.19]
        pitch, roll = 0.0, 0.0
        if phase in ("stage", "grip_ladle", "unclip", "clear_rim", "clip", "release_ladle"):
            aim = dock.copy()
            tilt, heading = -0.14, -0.63
            pitch = PARK_ANGLE
            if phase in ("unclip", "clear_rim"):
                # Lift clear of the counter on the robot side of the rim,
                # then traverse at height. Reverse this path after pouring.
                aim += axes @ [0.19, 0.045, 0.55]
                tilt, heading = -0.4, -0.72
                pitch = 0.0
        elif phase in ("over_pot", "scoop", "raise"):
            aim = pot + level @ GRIP
            if phase != "scoop":
                aim[2] += 0.205
            tilt, heading = -0.13, -0.46
        else:
            aim = aimed + level @ GRIP
            tilt, heading = -0.32, -0.84
            if phase == "pour":
                roll = TILT * _ease(elapsed / 0.52)
            elif phase == "level":
                roll = TILT * (1 - _ease(elapsed / 0.35))
            if phase in ("pour", "level"):
                aim = aimed + axes @ _rotation(YAW, roll=roll) @ GRIP
        # Keep the point inside the palm fixed as the wrist rolls the tool.
        # Share the tilt between forearm pronation and the fingers.
        empty = phase in ("unclip", "clip", "clear_rim")
        settled = c._command_target(
            agent,
            "left",
            aim,
            anchor="handle",
            wrist_offset=tilt,
            key=phase,
            heading=heading,
            roll=roll * 0.67,
            speed=1.32 if empty else 1.08,
            joint_speed=3.7 if empty else 3.2,
        )
        path = left["motion"].path
        progress = _ease(path.elapsed / max(path.seconds, c.dt))
        if phase == "unclip":
            pitch = PARK_ANGLE * (1 - progress**2)
        if phase == "clip":
            pitch = PARK_ANGLE * (1 - (1 - progress) ** 2)
        shaped = c._gesture(left, "handle_open" if phase in ("stage", "release_ladle") else "handle")
        # Swing the cup back on the way up and down to clear the worktop.
        swing = 0.66 * sin(np.pi * progress) ** 2 if phase in ("clip", "unclip") else 0.0
        rotation = axes @ _rotation(0, swing) @ _rotation(YAW, pitch, roll)
        # Share support with the clip as the fingers open or close so a
        # tracking error of a few millimetres never snaps the ladle to the hip.
        if phase in ("stage", "grip_ladle"):
            anchor = dock
        elif phase == "unclip":
            anchor = dock + _ease(elapsed / 0.14) * (grip - dock)
        elif phase == "release_ladle":
            anchor = grip + _ease(elapsed / 0.18) * (dock - grip)
        else:
            anchor = grip
        centre = anchor - rotation @ GRIP
        c.soup.set_ladle(agent, centre, rotation)

        # Phase gates use measured tool poses. A remote or interrupted pour
        # must not turn an empty dish into an official soup.
        ready = settled and shaped and np.linalg.norm(grip - aim) < 0.04
        if phase == "stage":
            if task["started"] and ready:
                c._phase(task, "grip_ladle")
        elif phase == "grip_ladle" and ready:
            c._phase(task, "unclip")
        elif phase == "unclip" and ready:
            c._phase(task, "over_pot")
        elif phase == "over_pot" and ready:
            c._phase(task, "scoop")
        elif phase == "scoop":
            if np.linalg.norm(centre[:2] - pot[:2]) < 0.10 and centre[2] < 0.892:
                task["scoop"] = min(1.0, task.get("scoop", 0) + c.dt / 0.22)
            if ready and task.get("scoop") == 1.0:
                c._phase(task, "raise")
        elif phase == "raise" and ready and centre[2] > 1.025:
            c._phase(task, "over_bowl")
        elif phase == "over_bowl" and ready:
            c._phase(task, "pour")
        elif phase == "pour":
            lip = centre + rotation @ LIP
            if roll < -0.2 and np.linalg.norm(lip[:2] - bowl[:2]) < 0.084 and lip[2] > bowl[2] + 0.05:
                task["pour"] = min(1.0, task.get("pour", 0) + c.dt / 0.57)
            if task.get("pour") == 1.0:
                c._phase(task, "level")
        elif phase == "level" and elapsed > 0.38 and ready:
            c._phase(task, "clear_rim")
        elif phase == "clear_rim" and ready:
            c._phase(task, "clip")
        elif phase == "clip" and ready:
            c._phase(task, "release_ladle")
        elif phase == "release_ladle" and ready:
            c._succeed(agent, task)
        if task["started"] and elapsed > 2.4 and phase == task["phase"]:
            c._fail(agent, task, f"ladle_{phase}_unreachable")
        slot = c.items.slots[c.items.assignments[key]]
        c.soup.update(agent, task["target_grid"], task.get("scoop", 0), task.get("pour", 0), bowl, slot)
