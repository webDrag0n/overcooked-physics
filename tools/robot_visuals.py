"""Visual shells for the official robots. All part drawings use millimetres.

The existing bodies continue to own the masses, contact shapes, sites and joints.
The two robots share the same OBJ files, including the left and right arm parts.
"""

from math import cos, pi, sin
from pathlib import Path
import xml.etree.ElementTree as ET

from overcooked_physics.models.hand_model import DIGITS, digit_links
from overcooked_physics.models.mecanum_model import ARM_LINK_1, ARM_LINK_2

OUTPUT = Path(__file__).resolve().parents[1] / "src/overcooked_physics/scenes/assets/robot"

# Cross sections (distance along the part, half-width, half-height, corner radius).
# The last few rings of each profile roll the surface into a flat end panel.
PROFILES = {
    "bumper": [(-53, 241, 170, 76), (-48, 260, 189, 81), (-37, 267, 196, 84), (-31, 267, 196, 84)],
    "stripe": [(-31, 267, 196, 84), (-24, 269, 198, 86)],
    "deck": [
        (-25, 268, 197, 85),
        (-16, 275, 204, 93),
        (6, 277, 206, 95),
        (28, 271, 201, 92),
        (54, 253, 185, 83),
        (76, 223, 164, 76),
        (88, 179, 143, 68),
        (91, 151, 138, 64),
    ],
    "battery": [
        (0, 109, 99, 41),
        (18, 113, 100, 43),
        (60, 104, 92, 39),
        (191, 96, 83, 35),
        (199, 91, 78, 33),
    ],
    "abdomen": [(0, 89, 79, 34), (5, 97, 85, 38), (105, 102, 92, 45), (119, 98, 89, 43)],
    "belt": [(0, 90, 81, 45), (9, 103, 95, 54), (27, 115, 109, 64), (54, 121, 117, 72), (81, 123, 120, 74)],
    "chest": [
        (0, 123, 120, 74),
        (48, 126, 124, 76),
        (96, 128, 128, 79),
        (190, 128, 128, 79),
        (222, 128, 133, 81),
        (246, 125, 141, 84),
        (264, 121, 143, 85),
        (297, 111, 139, 84),
        (318, 96, 129, 79),
        (333, 75, 107, 65),
        (338, 61, 91, 53),
    ],
    "helmet": [
        (-89, 52, 74, 48),
        (-84, 68, 88, 56),
        (-74, 83, 103, 67),
        (-58, 96, 115, 76),
        (-37, 103, 122, 81),
        (-22, 106, 126, 83),
        (20, 106, 126, 83),
        (33, 106, 126, 82),
        (38, 108, 128, 84),
        (52, 105, 125, 82),
        (68, 96, 116, 77),
        (83, 81, 100, 66),
        (93, 63, 82, 54),
        (96, 54, 72, 48),
    ],
    "screen": [(0, 86, 39, 19), (2, 89, 42, 21), (8, 89, 42, 21), (10, 86, 39, 19)],
    "upper": [
        (0, 32, 33, 29),
        (5, 37, 38, 33),
        (18, 39, 40, 35),
        (56, 39, 40, 35),
        (141, 34, 35, 31),
        (157, 31, 32, 28),
        (162, 28, 29, 25),
    ],
    # Each fork tine sits beside the narrower tongue of the forearm.
    "fork": [(-108, 6, 16, 5), (-81, 7, 18, 6), (-42, 7, 21, 6), (-12, 7, 30, 6), (-2, 7, 31, 6)],
    "tongue": [(14, 17, 24, 9), (49, 17, 20, 10), (75, 17, 21, 11), (92, 25, 26, 18), (103, 27, 27, 22)],
    "fore": [
        (0, 28, 29, 24),
        (7, 35, 36, 30),
        (21, 37, 38, 32),
        (61, 36, 37, 31),
        (124, 31, 32, 27),
        (132, 27, 28, 24),
        (135, 24, 25, 21),
    ],
    "palm": [
        (4, 32, 18, 14),
        (29, 44, 22, 17),
        (61, 55, 21, 17),
        (87, 55, 18, 14),
        (100, 49, 15, 12),
        (107, 35, 11, 8),
    ],
    "dorsal": [(20, 24, 5, 4), (33, 37, 9, 8), (61, 48, 9, 8), (83, 47, 7, 6), (92, 39, 4, 3)],
    "cuff": [(17, 39, 21, 15), (23, 43, 23, 17), (31, 46, 24, 17), (35, 46, 22, 17)],
}


def _digit_shape(length, width, i):
    r = width * (1 - 0.09 * i)
    end = length if i == 2 else length - 3
    return [
        (3, 0.78 * r, 0.65 * r, 0.48 * r),
        (8, r, 0.87 * r, 0.56 * r),
        (end - 6, 0.93 * r, 0.86 * r, 0.61 * r),
        (end - 2, 0.82 * r, 0.74 * r, 0.57 * r),
        (end, 0.58 * r, 0.50 * r, 0.42 * r),
    ]


for digit, (_, lengths, width) in DIGITS.items():
    for i, length in enumerate(lengths):
        PROFILES[f"{digit}_{i}"] = _digit_shape(length, width, i)

# In local coordinates the extrusion axis is Z.
AXES = {"x": "0 1 0 0 0 1", "-x": "0 -1 0 0 0 1", "y": "0 0 1 1 0 0", "top": "0 -1 0 1 0 0"}


def _metres(dimensions):
    return " ".join(f"{value / 1000:.7g}" for value in dimensions)


def _write_loft(path, sections):
    """Join rings of quarter circles, winding the faces outwards."""
    lines = []
    steps = 6
    ring = 4 * (steps + 1)
    for z, w, h, r in sections:
        for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for i in range(steps + 1):
                a = (corner + i / steps) * pi / 2
                vertex = (sx * (w - r) + r * cos(a), sy * (h - r) + r * sin(a), z)
                lines.append("v " + _metres(vertex))
    end = len(lines)
    for section in (sections[0], sections[-1]):
        lines.append("v " + _metres((0, 0, section[0])))
    for i in range(1, ring + 1):
        j = i % ring + 1
        lines.append(f"f {end + 1} {j} {i}")
        for offset in range(0, end - ring, ring):
            a, b = i + offset, j + offset
            lines.extend((f"f {a} {b} {b + ring}", f"f {a} {b + ring} {a + ring}"))
        lines.append(f"f {end + 2} {i + end - ring} {j + end - ring}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def robot_assets():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assets = []
    for name, sections in PROFILES.items():
        filename = f"bot_{name}.obj"
        _write_loft(OUTPUT / filename, sections)
        assets.append(ET.Element("mesh", name=f"bot_{name}", file=f"assets/robot/{filename}"))
    for name, color, gloss, emission in (
        ("A", "0.115 0.422 0.745", "0.20", "0"),
        ("B", "0.90 0.355 0.135", "0.20", "0"),
        ("shell", "0.934 0.913 0.858", "0.19", "0"),
        ("trim", "0.725 0.707 0.657", "0.22", "0"),
        ("frame", "0.18 0.183 0.196", "0.25", "0"),
        ("glass", "0.026 0.058 0.09", "0.64", "0"),
        ("lens", "0.03 0.21 0.32", "0.75", "0.14"),
        ("light", "0.29 0.93 1", "0.20", "0.65"),
        ("screen", "0.012 0.026 0.040", "0.48", "0.08"),
        ("face", "0.35 0.93 1", "0.15", "0.85"),
    ):
        assets.append(
            ET.Element(
                "material",
                name=f"bot_{name}",
                rgba=color + " 1",
                specular=gloss,
                shininess="0.52",
                emission=emission,
            )
        )
    return assets


def _part(body, shape, material, pos, size=(), axis=None, **attributes):
    if shape in PROFILES:
        attributes["mesh"] = f"bot_{shape}"
        shape = "mesh"
    if size:
        attributes["size"] = _metres(size)
    if axis:
        attributes["xyaxes"] = AXES[axis]
    ET.SubElement(
        body,
        "geom",
        type=shape,
        pos=_metres(pos),
        material=material,
        mass="0",
        contype="0",
        conaffinity="0",
        **attributes,
    )


def _base(root, paint):
    _part(root, "bumper", "rubber_black", (0, 0, 0))
    _part(root, "stripe", paint, (0, 0, 0))
    _part(root, "deck", "bot_shell", (0, 0, 1))
    _part(root, "cylinder", "bot_trim", (0, 0, 92), (128, 4))
    _part(root, "cylinder", "bot_frame", (0, 0, 99), (116, 4))
    # Navigation scanner and two running lights.
    for z, radius, depth, material in (
        (78, 44, 11, "bot_trim"),
        (100, 36, 11, "bot_glass"),
        (116, 42, 5, "bot_shell"),
    ):
        _part(root, "cylinder", material, (191, 0, z), (radius, depth))
    for s in (-1, 1):
        _part(root, "capsule", "bot_glass", (275, 80 * s, 7), (5, 23), "y")
        _part(root, "capsule", "bot_light", (279, 80 * s, 7), (2, 19), "y")
    for wheel in root.findall("body"):
        if not wheel.get("name").endswith(("_fl", "_fr", "_rl", "_rr")):
            continue
        x, y, _ = map(float, wheel.get("pos").split())
        s = 1 if y > 0 else -1
        handed = 1 if x * y > 0 else -1
        # The collision spheres set the ride height. Seat the visible rollers
        # on the rim at that same outer radius (65 mm).
        _part(wheel, "cylinder", "bot_frame", (0, 0, 0), (49, 24), "y")
        _part(wheel, "cylinder", "bot_trim", (0, 25 * s, 0), (40, 2), "y")
        _part(wheel, "ellipsoid", "bot_shell", (0, 28 * s, 0), (37, 7, 37))

        for i in range(8):
            a = i * pi / 4
            axis = f"{-sin(a):.6f} {handed} {cos(a):.6f}"
            _part(wheel, "ellipsoid", "rubber_black", (53 * cos(a), 0, 53 * sin(a)), (12, 12, 32), zaxis=axis)


def _body(torso, paint, badge):
    _part(torso, "battery", "bot_trim", (0, 0, -18))
    _part(torso, "cylinder", "bot_frame", (0, 0, 185), (81, 7))
    _part(torso, "abdomen", "bot_shell", (0, 0, 188))
    _part(torso, "cylinder", "bot_trim", (0, 0, 310), (90, 6))
    _part(torso, "cylinder", "bot_frame", (0, 0, 325), (78, 10))
    _part(torso, "cylinder", "bot_trim", (0, 0, 337), (89, 6))
    _part(torso, "belt", paint, (0, 0, 341))
    _part(torso, "chest", "bot_shell", (0, 0, 422))
    # The shoulder sockets are fixed to the flared sides of the chest.
    _part(torso, "cylinder", "bot_trim", (10, 0, 769), (63, 11))
    _part(torso, "cylinder", paint, (10, 0, 788), (54, 11))
    for s, axis in ((1, "x"), (-1, "-x")):
        _part(torso, "cylinder", "bot_shell", (20, s * 119, 727), (73, 26), "y")
        _part(torso, "cylinder", paint, (20, s * 146, 727), (69, 3), "y")
        _part(torso, "cylinder", "bot_frame", (20, s * 151, 727), (63, 4), "y")
        _part(torso, "box", badge, (129 * s, 0, 565), (36, 36, 1), axis)
    _part(torso, "capsule", "bot_glass", (111, 0, 35), (10, 32), "y")
    for y in (-25, 25):
        _part(torso, "cylinder", "bot_lens", (121, y, 35), (6, 1), "x")
    _part(torso, "capsule", "bot_light", (121, 0, 35), (1.5, 9), "y")
    # Cantilevered ladle clip. The 26 mm throat opens toward +X and its
    # centre is (165, 290, 390) mm in the chassis frame.
    _part(torso, "capsule", "bot_trim", (77, 157, 270), (14, 133), "y")
    _part(torso, "capsule", "bot_frame", (77, 179, 225), (10, 110), zaxis="0 2.3 1")
    _part(torso, "capsule", "bot_frame", (106, 290, 270), (17, 35), "x")
    _part(torso, "capsule", paint, (138, 290, 270), (10, 26), "y")
    for s in (-1, 1):
        _part(torso, "capsule", paint, (156, 290 + s * 26, 270), (9, 18), "x")
        _part(torso, "capsule", "rubber_black", (161, 290 + s * 19, 270), (6, 13), "x")


def _head(head):
    _part(head, "helmet", "bot_shell", (0, 0, 0))
    _part(head, "screen", "bot_screen", (102, 0, -3), axis="x")
    robot = head.get("name").removesuffix("_head")
    for eye, y in (("left", 31), ("right", -31)):
        for segment in range(2):
            _part(
                head,
                "capsule",
                "bot_face",
                (114, y, 6),
                (3.4, 5),
                name=f"{robot}_face_{eye}_{segment}",
            )
    for segment, y in enumerate((-10, 0, 10)):
        _part(
            head,
            "capsule",
            "bot_face",
            (114, y, -20),
            (2.8, 5),
            "y",
            name=f"{robot}_face_mouth_{segment}",
        )
    _part(head, "capsule", "bot_trim", (-106, 0, 0), (4, 25), "y")


def _elbow(upper, fore, elbow):
    # The fixed fork occupies |Y| = 20..34 mm. The moving tongue stays
    # inside |Y| <= 17 mm until it is 75 mm away from the hinge. The wide
    # parts of both sleeves are set back 100 mm for a 130 degree elbow bend.
    _part(upper, "cylinder", "bot_trim", (elbow - 104, 0, 0), (32, 5), "x")
    _part(fore, "cylinder", "steel_brushed", (0, 0, 0), (29, 19), "y")
    _part(fore, "cylinder", "bot_frame", (0, 0, 0), (23, 19.65), "y")
    _part(fore, "tongue", "bot_trim", (0, 0, 0), axis="x")
    _part(fore, "cylinder", "bot_trim", (104, 0, 0), (29, 4), "x")
    for side in (-1, 1):
        _part(upper, "fork", "bot_shell", (elbow, 27 * side, 0), axis="x")
        _part(upper, "cylinder", "bot_trim", (elbow, 27 * side, 0), (33, 7), "y")
        _part(upper, "ellipsoid", "bot_shell", (elbow, 34 * side, 0), (30, 7, 30))
        _part(upper, "cylinder", "bot_trim", (elbow, 41 * side, 0), (9, 1), "y")
        for offset in (-1, 1):
            pos = (elbow + 5 * offset, side * 42, 0)
            _part(upper, "cylinder", "bot_frame", pos, (1.4, 0.4), "y")


def _arm(shoulder, paint, s):
    upper = shoulder.find("body")
    fore = upper.find("body")
    hand = fore.find("body")
    elbow = ARM_LINK_1 * 1000
    wrist = ARM_LINK_2 * 1000

    _part(shoulder, "sphere", "bot_frame", (0, 0, 0), (58,))
    # A rounded moving shoulder sleeve leaves a dark band at the socket.
    _part(upper, "ellipsoid", "bot_shell", (28, 0, 0), (44, 55, 55))
    _part(shoulder, "cylinder", "bot_trim", (48, 0, 0), (34, 9), "x")
    _part(upper, "cylinder", "bot_trim", (61, 0, 0), (37, 4), "x")
    _part(upper, "cylinder", "bot_shell", (70, 0, 0), (38, 6), "x")
    _part(upper, "cylinder", "bot_frame", (77, 0, 0), (33, 2), "x")
    _part(upper, "upper", "bot_shell", (elbow - 270, 0, 0), axis="x")
    _elbow(upper, fore, elbow)
    _part(fore, "fore", "bot_shell", (108, 0, 0), axis="x")

    # A short, tapered stack exposes the spherical wrist under the palm.
    for inset, radius, depth, material in (
        (71, 27, 5, "bot_trim"),
        (63, 25, 3, "bot_frame"),
        (54, 21, 6, "bot_shell"),
        (39, 18, 9, "bot_trim"),
    ):
        _part(fore, "cylinder", material, (wrist - inset, 0, 0), (radius, depth), "x")
    _part(hand, "sphere", "bot_trim", (0, 0, 0), (36,))
    for side in (-1, 1):
        _part(hand, "cylinder", "bot_frame", (0, side * 33, 0), (15, 2), "y")
        _part(hand, "cylinder", "bot_shell", (0, side * 35, 0), (11, 2), "y")
    _hand(hand, paint, -s)


def _hand(hand, paint, thumb_side):
    _part(hand, "palm", "bot_trim", (0, 0, 0), axis="x")
    _part(hand, "cuff", paint, (0, 0, 0), axis="x")
    _part(hand, "dorsal", "bot_shell", (0, 0, 15), axis="x")
    _part(hand, "capsule", "bot_glass", (57, 0, 24), (3.5, 15), "y")
    _part(hand, "capsule", "bot_light", (57, 0, 27), (1.4, 11), "y")
    for side in (-1, 1):
        _part(hand, "ellipsoid", "rubber_black", (69, side * 24, -17), (28, 21, 9))
        _part(hand, "cylinder", "steel_brushed", (69, side * 36, 23), (2.6, 1.2))
    # Draw the phalanges in the local frame of each actuated link. The
    # opposing thumb rotates its pads about Z; other fingers flex about Y.
    prefix = hand.get("name").removesuffix("_hand")
    for digit, (_, lengths, width) in DIGITS.items():
        thumb = digit == "thumb"
        body = hand
        for i, (link, length) in enumerate(zip(digit_links(digit), lengths)):
            body = body.find(f"body[@name='{prefix}_{digit}_{link}']")
            r = width * (1 - 0.09 * i)
            axis = None if thumb else "y"
            _part(body, "cylinder", "bot_frame", (0, 0, 0), (0.93 * r, 0.94 * r), axis)
            _part(body, "cylinder", "steel_brushed", (0, 0, 0), (0.52 * r, 1.02 * r), axis)
            _part(body, f"{digit}_{i}", "bot_shell", (0, 0, 0), axis="x")
            pad = (0.58 * length, -thumb_side * 0.77 * r, 0) if thumb else (0.58 * length, 0, -0.77 * r)
            size = (0.40 * length, 0.4 * r, 0.76 * r) if thumb else (0.40 * length, 0.76 * r, 0.4 * r)
            _part(body, "ellipsoid", "rubber_black", pad, size)


def style_robot(body_root, robot):
    root = body_root.find("body")
    # Keep every original geom, including its mass and collision masks. Hide
    # those shapes before appending the render-only parts to their link frames.
    for geom in root.iter("geom"):
        geom.set("rgba", "0.1 0.1 0.1 0")
    for site in root.iter("site"):
        site.set("rgba", "0.2 1 0.2 0")
    paint = f"bot_{robot[-1]}"
    badge = f"oc_{robot}"
    _base(root, paint)
    _body(root.find(f"body[@name='{robot}_torso']"), paint, badge)
    _head(root.find(f".//body[@name='{robot}_head']"))
    for side, sign in (("left", 1), ("right", -1)):
        _arm(root.find(f"body[@name='{robot}_{side}_shoulder']"), paint, sign)
