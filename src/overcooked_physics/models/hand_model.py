"""Articulated hands. The wrist frame points forward (+X) and palm-down (-Z)."""

import xml.etree.ElementTree as ET

import numpy as np

# Knuckle centre and three link lengths (mm), then the half-width of a link.
# The thumb has two intersecting axes at its carpometacarpal joint.
DIGITS = {
    "index": ((107, 41, 3), (54, 39, 30), 11),
    "middle": ((110, 14, 6), (59, 42, 32), 11),
    "ring": ((104, -14, 4), (54, 39, 30), 10.5),
    "little": ((92, -39, 0), (45, 32, 25), 9.5),
    "thumb": ((52, 42, -8), (64, 48, 38), 14),
}


def digit_links(digit):
    return ("cmc", "mcp", "ip") if digit == "thumb" else ("mcp", "pip", "dip")


HAND_JOINTS = tuple(
    f"{digit}_{joint}"
    for digit in DIGITS
    for joint in (("opposition",) + digit_links(digit) if digit == "thumb" else digit_links(digit))
)

# Target centres in metres, expressed in the wrist frame. Press uses the
# right index finger and the ladle crosses the left palm.
GRASP_OFFSETS = {
    "sphere": (0.20, 0.0, -0.020),
    "dish": (0.282, 0.0, -0.020),
    "press": (0.230, 0.041, 0.003),
    "handle": (0.14, 0.0, -0.035),
}

# Degrees, in HAND_JOINTS order: four sets of MCP, PIP, DIP flexion, then
# thumb opposition, spread, MCP and IP. The relaxed cascade starts at the pinky.
_POSES = {
    "open": ((-42, 19, 12), (-51, 24, 14), (-48, 22, 12), (-32, 16, 8), (42, 34, 14, 11)),
    "stow": ((18, 33, 14), (22, 40, 18), (26, 48, 22), (31, 51, 24), (62, 35, 23, 19)),
    "sphere": ((-38, 20, 21), (-48, 35, 21), (-46, 26, 19), (-30, 7, 6), (122, 54, 19, 33)),
    "dish": ((-9, 19, 10), (-3, 12, 8), (-7, 17, 10), (-4, 8, 10), (116, 40, 40, 18)),
    "rim_open": ((-16, 4, 7), (-15, 5, 6), (-12, 5, 5), (-8, 7, 6), (15, 32, 28, 23)),
    "handle_open": ((5, 17, 25), (0, 31, 34), (-10, 43, 30), (-31, 52, 32), (91, 55, 23, 50)),
    "handle": ((29, 20, 50), (21, 59, 65), (6, 80, 58), (-25, 92, 58), (132, 77, 46, 91)),
    "press": ((0, 0, 0), (62, 84, 53), (64, 89, 54), (68, 86, 50), (88, 50, 11, 59)),
}


def hand_pose(gesture, side):
    """Return independent actuator targets in radians for a named gesture."""
    if side not in ("left", "right"):
        raise ValueError(f"Unknown hand side: {side}")
    # Left/right reflection is encoded in the knuckle positions and joint axes.
    return np.deg2rad(np.concatenate(_POSES[gesture]))


def _limits(joint):
    if joint == "thumb_opposition":
        return "0 2.65"
    if joint == "thumb_ip" or joint == "thumb_mcp":
        return "-0.48 1.65"
    if joint.endswith("_mcp"):
        return "-1.14 1.68"
    return "-0.15 1.95"


def fingers_xml(prefix, side):
    sign = 1 if side == "right" else -1
    root = ET.Element("hand")
    for digit, ((x, y, z), lengths, width) in DIGITS.items():
        thumb = digit == "thumb"
        parent = root
        for i, link in enumerate(digit_links(digit)):
            suffix = f"{digit}_{link}"
            name = f"{prefix}_{suffix}"
            pos = (x, sign * y, z) if i == 0 else (lengths[i - 1], 0, 0)
            body = ET.SubElement(parent, "body", name=name, pos=" ".join(f"{v / 1000:g}" for v in pos))
            axes = {suffix: "0 1 0"}
            if thumb:
                axes = (
                    {"thumb_opposition": f"{-sign} 0 0", suffix: f"0 0 {sign}"}
                    if i == 0
                    else {suffix: f"0 0 {-sign}"}
                )
            for joint, axis in axes.items():
                ET.SubElement(
                    body,
                    "joint",
                    name=f"{prefix}_{joint}_joint",
                    type="hinge",
                    axis=axis,
                    range=_limits(joint),
                    armature="0.00016",
                    damping="0.07",
                )
            length = lengths[i] / 1000
            radius = width * (1 - i * 0.09) / 1000
            mass = (0.012, 0.009, 0.007)[i] if thumb else (0.009, 0.006, 0.004)[i]
            # Mass distribution only. Object attachment is handled by the
            # manipulation controller, independent of cosmetic finger surfaces.
            ET.SubElement(
                body,
                "geom",
                name=f"{name}_geom",
                type="capsule",
                size=f"{radius:.6f}",
                fromto=f"{radius} 0 0 {length - radius} 0 0",
                mass=str(mass),
                rgba="0.75 0.77 0.80 1",
                contype="0",
                conaffinity="0",
            )
            if i == 2:
                ET.SubElement(
                    body,
                    "site",
                    name=f"{prefix}_{digit}_tip",
                    pos=f"{length} 0 0",
                    size="0.003",
                    rgba="0 0 0 0",
                )
            parent = body
    return "\n".join(ET.tostring(body, encoding="unicode") for body in root)


def hand_actuators(prefix):
    return [
        f'<position name="{prefix}_{joint}" joint="{prefix}_{joint}_joint" kp="6.5" '
        f'forcerange="-1.2 1.2" ctrlrange="{_limits(joint)}"/>'
        for joint in HAND_JOINTS
    ]
