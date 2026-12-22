"""Seven-axis arms with a continuous elbow-down solution in the chassis frame."""

import math
from math import atan2, cos, sin

import numpy as np

from overcooked_physics.models.mecanum_model import ARM_AXES, ARM_LINK_1, ARM_LINK_2, HAND_OFFSET

# Keep a four-degree reserve for tracking error at either mechanical stop.
_ELBOW_MIN, _ELBOW_MAX = ARM_AXES["elbow"][1]
_COS_EXTENDED = cos(math.radians(_ELBOW_MIN + 4))
_COS_FLEXED = cos(math.radians(_ELBOW_MAX - 4))


def _rx(a):
    return np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])


def _ry(a):
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


def _rz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def hand_frame(tilt, heading, roll):
    return _rz(heading) @ _ry(tilt) @ _rx(roll)


def tool_pose(joints):
    """Grip XYZ relative to the shoulder, followed by pitch, heading and roll."""
    p, y, t, flex, pronation, deviation, bend = joints
    shoulder = _ry(p) @ _rz(y) @ _rx(t)
    forearm = shoulder @ _ry(-flex)
    hand = forearm @ _rx(pronation) @ _rz(deviation) @ _ry(bend)
    pos = shoulder[:, 0] * ARM_LINK_1 + forearm[:, 0] * ARM_LINK_2 + hand[:, 0] * HAND_OFFSET
    return np.array(
        [
            *pos,
            atan2(-hand[2, 0], math.hypot(*hand[:2, 0])),
            atan2(hand[1, 0], hand[0, 0]),
            atan2(hand[2, 1], hand[2, 2]),
        ]
    )


def grasp_pose(target, offset, tilt, heading, roll=0.0):
    """Shift a target on a fingertip or held utensil to the standard grip site."""
    correction = hand_frame(tilt, heading, roll) @ (np.array([HAND_OFFSET, 0, 0]) - offset)
    return np.array([*(target + correction), tilt, heading, roll])


def arm_angles(pose, side="right"):
    """Place the elbow on the reach circle, then solve the two spherical joints.

    Prefer a hanging upper arm with a slight outward swivel. For low targets
    pull the elbow back alongside the ribs instead of pointing it at the floor.
    """
    hand = hand_frame(*pose[3:])
    reach = pose[:3] - hand[:, 0] * HAND_OFFSET
    d = math.sqrt(reach @ reach)
    direction = reach / d if d > 1e-8 else np.array([1.0, 0.0, 0.0])
    a, b = ARM_LINK_1, ARM_LINK_2
    cosine = (d * d - a * a - b * b) / (2 * a * b)
    flex = math.acos(min(_COS_EXTENDED, max(_COS_FLEXED, cosine)))
    distance = math.sqrt(a * a + b * b + 2 * a * b * cos(flex))
    along = (a + b * cos(flex)) / distance
    height = b * sin(flex) / distance
    out = 1 if side == "left" else -1
    # Move the elbow out as the hand crosses the chest. Project the preferred
    # direction onto the plane perpendicular to the shoulder-to-wrist line.
    adduction = max(0.0, -out * direction[1] - 0.16)
    pole = np.array([-0.44, out * (0.40 + 4.2 * adduction**2), -1.0])
    pole -= direction * (direction @ pole)
    if pole @ pole < 1e-16:
        # A reach directly along the preferred direction has no unique swivel.
        pole = np.array([1.0, 0.0, 0.0]) - direction * direction[0]
    pole /= math.sqrt(pole @ pole)
    upper = direction * along + pole * height
    normal = direction * height - pole * along
    pitch = atan2(-upper[2], upper[0])
    yaw = math.asin(max(-1, min(1, upper[1])))
    twist = atan2(-normal[1] / max(cos(yaw), 1e-8), sin(pitch) * normal[0] + cos(pitch) * normal[2])
    forearm = _ry(pitch) @ _rz(yaw) @ _rx(twist) @ _ry(-flex)
    local = forearm.T @ hand
    roll = atan2(local[2, 1], local[1, 1])
    deviation = math.asin(max(-1, min(1, -local[0, 1])))
    bend = atan2(local[0, 2], local[0, 0])
    return np.array([pitch, yaw, twist, flex, roll, deviation, bend])


def quintic_duration(distance, speed, acceleration):
    """Seconds needed to respect peak speed and acceleration of a rest-to-rest quintic."""
    return max(1.875 * distance / speed, math.sqrt((10 / math.sqrt(3)) * distance / acceleration))


class QuinticPath:
    """One common clock for all axes, with zero velocity and acceleration at both ends."""

    def __init__(self, start, goal, seconds):
        self.start = start
        self.goal = goal
        self.seconds = seconds
        self.elapsed = 0.0

    @property
    def finished(self):
        return self.elapsed >= self.seconds

    def advance(self, dt):
        self.elapsed += dt
        if self.finished:
            return self.goal
        t = self.elapsed / self.seconds
        return self.start + t**3 * (10 + t * (-15 + 6 * t)) * (self.goal - self.start)


class ArmPath:
    """Plan free swings in joint space and final approaches along a straight tool path."""

    def __init__(self, home, limits, side="right"):
        self.side = side
        self.limits = limits
        self.joints = home
        self.key = None
        self.path = None

    @property
    def finished(self):
        return self.path is None or self.path.finished

    def move(self, key, target, dt, *, cartesian=False, speed=1.0, joint_speed=3.2):
        if self.key != key:
            self.key = key
            start = tool_pose(self.joints) if cartesian else self.joints
            angles = arm_angles(target, self.side) if cartesian else target
            seconds = quintic_duration(max(abs(angles - self.joints)), joint_speed, 16.0)
            if cartesian:
                seconds = max(seconds, quintic_duration(np.linalg.norm(target[:3] - start[:3]), speed, 5.0))
            self.path = QuinticPath(start, target.copy(), seconds)
        elif cartesian:
            # Track slow motion of the base or ingredient without restarting the clock.
            self.path.goal += dt / (0.035 + dt) * (target - self.path.goal)
        elif self.path.finished:
            return self.joints

        point = self.path.advance(dt)
        angles = arm_angles(point, self.side) if cartesian else point
        self.joints = np.clip(angles, self.limits[:, 0], self.limits[:, 1])
        return self.joints
