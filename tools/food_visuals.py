"""Shared textured produce, porcelain and soup for the official MuJoCo scenes."""

from pathlib import Path
import xml.etree.ElementTree as ET

from station_visuals import Mesh


def _serving_bowl():
    # A flared porcelain rim and a foot matching the loaded cylinder. Map
    # the same blue glaze as the empty plate around the wider lip.
    bowl = Mesh()
    bowl.loft(
        [
            (0.053, -0.013),
            (0.055, -0.017),
            (0.059, -0.018),
            (0.065, -0.018),
            (0.067, -0.015),
            (0.076, -0.015),
            (0.096, -0.015),
            (0.103, -0.014),
            (0.110, -0.007),
            (0.114, 0.008),
            (0.119, 0.018),
            (0.120, 0.023),
            (0.118, 0.025),
            (0.115, 0.025),
            (0.112, 0.022),
            (0.105, 0.015),
            (0.099, 0.008),
            (0.089, 0.001),
            (0.077, -0.004),
            (0.065, -0.007),
            (0.049, -0.008),
        ]
    )
    path = Path(__file__).resolve().parents[1] / "src/overcooked_physics/scenes/assets/food/food_bowl.obj"
    with path.open("w", encoding="ascii") as stream:
        for x, y, z in bowl.vertices:
            stream.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for x, y, _ in bowl.vertices:
            stream.write(f"vt {.5 + x / .248:.6f} {.5 + y / .248:.6f}\n")
        for a, b, c in bowl.faces:
            stream.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return ET.Element("mesh", name="food_bowl", file="assets/food/food_bowl.obj")


def food_assets():
    assets = []
    for name, specular, shininess in (
        ("onion", "0.17", "0.41"),
        ("tomato", "0.43", "0.58"),
        ("dish", "0.33", "0.62"),
        ("broth", "0.29", "0.50"),
    ):
        key = f"food_{name}"
        assets.extend(
            [
                ET.Element("texture", type="2d", name=key, file=f"assets/food/{key}.png"),
                ET.Element("material", name=key, texture=key, specular=specular, shininess=shininess),
                ET.Element("mesh", name=key, file=f"assets/food/{name}.obj"),
            ]
        )
    # The soup collider is 12 cm in radius, the empty dish is 11 cm.
    assets.extend(
        [
            _serving_bowl(),
            ET.Element("mesh", name="food_pot_broth", file="assets/food/broth.obj", scale="2.08 2.08 1.6"),
        ]
    )
    return assets


def _visual(kind, material, **attributes):
    return ET.Element(
        "geom", type=kind, material=material, contype="0", conaffinity="0", mass="0", **attributes
    )


def _mesh(part, **attributes):
    material = "food_dish" if part == "bowl" else f"food_{part}"
    return _visual("mesh", material, mesh=f"food_{part}", **attributes)


def dispenser_inertia(name):
    # These original, non-contact shapes contribute to the station's inferred
    # inertial frame. Preserve it when replacing the stock with massless meshes.
    hidden = dict(contype="0", conaffinity="0", rgba="0 0 0 0")
    if name == "dish":
        return [
            ET.Element("geom", type="cylinder", pos=f"0 0 {z}", size=".18 .012", **hidden)
            for z in (0.63, 0.655, 0.68)
        ]
    return [ET.Element("geom", type="sphere", pos="0 0 .72", size=".13", **hidden)]


def display_items(name):
    # Keep the pickup point (0, 0) clear. The controller spawns the real free
    # body there only when a robot reaches for a dispenser.
    if name == "dish":
        return [
            _mesh("dish", pos=f"{x} 0.157 {0.612 + i * 0.011:.3f}")
            for x, count in ((-0.168, 5), (0.168, 3))
            for i in range(count)
        ]
    if name not in ("onion", "tomato"):
        raise ValueError(f"Unknown dispenser item {name!r}")

    # The thumb sweeps down to the worktop as it opposes the fingers.
    # Leave the front open and recess the central slat under the pickup.
    crate = [
        _visual("box", "oak", pos="0 0.027 0.600", size="0.094 0.248 0.001"),
        _visual("box", "oak", pos="0 0.284 0.629", size="0.261 0.009 0.029"),
    ]
    for sign in (-1, 1):
        crate.extend(
            [
                _visual("box", "oak", pos=f"{sign * .27} 0.095 0.634", size="0.009 0.197 0.034"),
                _visual("box", "oak", pos=f"{sign * .179} 0.121 0.606", size="0.082 0.154 0.006"),
            ]
        )
    produce = [
        (-0.183, 0.015, -0.23, 0.31, 1.07),
        (-0.184, 0.181, 0.42, -0.24, 3.73),
        (-0.005, 0.182, 0.20, 0.15, 2.80),
        (0.174, 0.189, -0.38, 0.06, 4.22),
        (0.182, 0.015, 0.14, -0.34, 1.70),
    ]
    # Seat each tilted mesh on its slat using its lowest vertex at this pose.
    heights = {
        "onion": (0.6864, 0.6887, 0.6711, 0.6845, 0.6842),
        "tomato": (0.6871, 0.6862, 0.6731, 0.6834, 0.6857),
    }
    for (x, y, rx, ry, rz), height in zip(produce, heights[name]):
        crate.append(_mesh(name, pos=f"{x} {y} {height}", euler=f"{rx} {ry} {rz}"))
    return crate


def physical_visuals(index):
    # Precompile meshes with their own MuJoCo centring transforms. ItemPhysics
    # switches visibility without changing mesh IDs or the collision geom.
    return [
        _mesh(
            part,
            name=f"item_{index}_{'visual' if part == 'onion' else part}",
            pos="0 0 0.010" if part == "broth" else "0 0 0",
            rgba="0 0 0 0",
        )
        for part in ("onion", "tomato", "dish", "bowl", "broth")
    ]
