from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from overcooked_physics.geometry import CELL_SIZE, grid_to_world

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "src" / "overcooked_physics" / "scenes"
OBJECTS = SCENES / "objects" / "official"
LAYOUTS = ("cramped_room", "asymmetric_advantages", "coordination_ring", "forced_coordination", "counter_circuit")
TILES = {"X": "counter", "O": "onion", "T": "tomato", "P": "pot", "D": "dish", "S": "serve"}


def element(tag, children=None, **attributes):
    node = ET.Element(tag, {key: str(value) for key, value in attributes.items()})
    node.extend(children or [])
    return node


def write(path, root):
    path.parent.mkdir(parents=True, exist_ok=True)
    for geometry in root.iter("geom"):
        if geometry.get("material", "").startswith("mat_") or geometry.get("rgba") == "0 0 0 0":
            geometry.set("contype", "0")
            geometry.set("conaffinity", "0")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="unicode")


def mujoco(children):
    root = element("mujoco")
    root.extend(children)
    return root


def geom(kind, pos, size, rgba, material=None):
    attributes = {"type": kind, "pos": pos, "size": size, "rgba": rgba}
    if material:
        attributes["material"] = material
    return element("geom", **attributes)


def build_assets():
    stations = OBJECTS / "stations"
    items = OBJECTS / "items"
    for name, color in (("onion", "0.85 0.58 0.16 1"), ("tomato", "0.85 0.12 0.08 1")):
        write(items / f"{name}.xml", mujoco([geom("sphere", "0 0 0.72", "0.13 0.13 0.13", color)]))
    write(
        items / "dish.xml",
        mujoco(
            [
                geom("cylinder", f"0 0 {0.63 + index * 0.025}", "0.18 0.18 0.012", "0.94 0.94 0.90 1")
                for index in range(3)
            ]
        ),
    )
    write(items / "soup.xml", mujoco([geom("cylinder", "0 0 0.77", "0.19 0.008", "0 0 0 0")]))
    counter = [
        geom("box", "0 0 0.30", f"{CELL_SIZE / 2} {CELL_SIZE / 2} 0.30", "0.48 0.32 0.19 1"),
        geom("plane", "0 0 0.606", "0.25 0.08 0.001", "1 1 1 1", "mat_counter"),
    ]
    write(stations / "counter.xml", mujoco(counter))
    for name in ("onion", "tomato"):
        write(
            stations / f"{name}.xml",
            mujoco(
                [
                    geom("box", "0 0 0.30", f"{CELL_SIZE / 2} {CELL_SIZE / 2} 0.30", "0.48 0.32 0.19 1"),
                    element("include", file=f"../items/{name}.xml"),
                    geom("plane", "0 -0.22 0.608", "0.27 0.08 0.001", "1 1 1 1", f"mat_{name}"),
                ]
            ),
        )
    write(
        stations / "dish.xml",
        mujoco(
            [
                geom("box", "0 0 0.30", f"{CELL_SIZE / 2} {CELL_SIZE / 2} 0.30", "0.48 0.32 0.19 1"),
                element("include", file="../items/dish.xml"),
                geom("plane", "0 -0.25 0.608", "0.25 0.07 0.001", "1 1 1 1", "mat_dish"),
            ]
        ),
    )
    write(
        stations / "serve.xml",
        mujoco(
            [
                geom("box", "0 0 0.30", f"{CELL_SIZE / 2} {CELL_SIZE / 2} 0.30", "0.12 0.48 0.44 1"),
                geom("box", "0 0 0.63", "0.30 0.30 0.025", "0.06 0.16 0.20 1"),
                geom("plane", "0 0 0.66", "0.27 0.08 0.001", "1 1 1 1", "mat_serve"),
            ]
        ),
    )
    pot = [
        geom("box", "0 0 0.30", f"{CELL_SIZE / 2} {CELL_SIZE / 2} 0.30", "0.32 0.24 0.43 1"),
        geom("cylinder", "0 0 0.69", "0.23 0.08", "0.12 0.14 0.18 1"),
        geom("box", "-0.27 0 0.71", "0.06 0.04 0.025", "0.10 0.11 0.13 1"),
        geom("box", "0.27 0 0.71", "0.06 0.04 0.025", "0.10 0.11 0.13 1"),
        geom("box", "0 0.31 0.70", "0.20 0.025 0.012", "0.10 0.12 0.15 1"),
        geom("box", "-0.20 0.31 0.72", "0.001 0.018 0.012", "0.95 0.55 0.10 1"),
        geom("plane", "0 -0.34 0.608", "0.22 0.055 0.001", "1 1 1 1", "mat_pot"),
    ]
    for index in range(12):
        angle = 2 * np.pi * index / 12
        rim = geom(
            "box",
            f"{0.23 * np.cos(angle)} {0.23 * np.sin(angle)} 0.85",
            "0.025 0.065 0.10",
            "0.12 0.14 0.18 1",
        )
        rim.set("quat", f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}")
        pot.append(rim)
    write(stations / "pot.xml", mujoco(pot))
    materials = [
        element(
            "texture",
            name="official_floor_texture",
            type="2d",
            builtin="checker",
            rgb1="0.91 0.89 0.82",
            rgb2="0.72 0.78 0.77",
            width="256",
            height="256",
        ),
        element("material", name="official_floor", texture="official_floor_texture", texrepeat="5 5"),
    ]
    for name in ("onion", "tomato", "pot", "dish", "serve", "counter", "legend", "robot_A", "robot_B"):
        texture_name = f"official_{name}_texture"
        materials.extend(
            [
                element("texture", name=texture_name, type="2d", file=f"assets/labels/{name}.png"),
                element("material", name=f"mat_{name}", texture=texture_name, emission="0.3"),
            ]
        )
    materials.extend(
        [
            element("material", name="oc_robot_A", texture="official_robot_A_texture", emission="0.3"),
            element("material", name="oc_robot_B", texture="official_robot_B_texture", emission="0.3"),
        ]
    )
    write(OBJECTS / "environment" / "assets.xml", mujoco([element("asset", children=materials)]))


def build_robots():
    source = SCENES / "objects" / "overcooked" / "robots"
    for label in ("A", "B"):
        tree = ET.parse(source / f"robot_{label}" / "body.xml")
        body = tree.getroot().find("body")
        body.set("pos", "0 0 0.145")
        color = "0.10 0.35 0.85 1" if label == "A" else "0.95 0.55 0.12 1"
        bed = geom("box", "0 0 0.115", "0.24 0.17 0.015", "0.10 0.14 0.18 1")
        bed.set("solref", "0.005 1")
        bed.set("solimp", "0.95 0.99 0.001")
        body.append(bed)
        for x, y, size in (
            (-0.25, 0, "0.015 0.18 0.08"),
            (0.25, 0, "0.015 0.18 0.08"),
            (0, -0.17, "0.24 0.015 0.08"),
            (0, 0.17, "0.24 0.015 0.08"),
        ):
            body.append(geom("box", f"{x} {y} 0.21", size, color))
        label_geom = body.find("geom[@name='robot_" + label + "_label']")
        label_geom.set("pos", "0 -0.188 0.21")
        label_geom.set("quat", "0.707106781 0 0 0.707106781")
        label_geom.set("size", "0.10 0.06 0.001")
        write(OBJECTS / "robots" / f"robot_{label}_body.xml", tree.getroot())
        destination = OBJECTS / "robots" / f"robot_{label}_actuators.xml"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / f"robot_{label}" / "actuators.xml", destination)
        contacts = ET.parse(source / f"robot_{label}" / "contacts.xml")
        for pair in contacts.getroot().iter("pair"):
            pair.set("condim", "3")
            pair.set("friction", "0.1 0.1 0.005 0.0001 0.0001")
        write(OBJECTS / "robots" / f"robot_{label}_contacts.xml", contacts.getroot())


def build_physical_items(count, world):
    for index in range(count):
        body = element("body", name=f"item_{index}", pos=f"0 0 {-2 - index * 0.25}", gravcomp="1")
        body.append(element("joint", name=f"item_{index}_free", type="free"))
        body.append(
            element(
                "geom",
                name=f"item_{index}_geom",
                type="sphere",
                size="0.07 0.07 0.07",
                rgba="0.1 0.1 0.1 0",
                mass="0.2",
                condim="4",
                friction="0.8 0.8 0.005",
            )
        )
        body.append(
            element(
                "geom",
                name=f"item_{index}_broth",
                type="cylinder",
                pos="0 0 0.025",
                size="0.10 0.10 0.008",
                rgba="0 0 0 0",
                mass="0",
                contype="0",
                conaffinity="0",
            )
        )
        write(OBJECTS / "items" / "physical" / f"item_{index}.xml", mujoco([body]))
        world.append(element("include", file=f"objects/official/items/physical/item_{index}.xml"))


def camera_xyaxes(position, target=(0, 0, 0)):
    forward = np.array(target, dtype=float) - np.array(position, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return " ".join(f"{value:.6f}" for value in [*right, *up])


def build_layout(layout_name):
    mdp = OvercookedGridworld.from_layout_name(layout_name)
    width, height = mdp.shape
    root = element("mujoco", model=f"official_{layout_name}")
    root.extend(
        [
            element("option", timestep="0.002", gravity="0 0 -9.81", integrator="Euler"),
            element(
                "visual",
                children=[
                    element("global", offwidth="960", offheight="720"),
                    element("headlight", ambient="0.55 0.55 0.55", diffuse="0.75 0.75 0.75"),
                ],
            ),
        ]
    )
    root.append(element("include", file="objects/official/environment/assets.xml"))
    world = element("worldbody")
    floor = geom(
        "plane",
        "0 0 0",
        f"{width * CELL_SIZE / 2 + 0.6} {height * CELL_SIZE / 2 + 1.0} 0.1",
        "0.9 0.88 0.84 1",
        "official_floor",
    )
    floor.set("name", "floor")
    world.extend(
        [
            element("light", directional="true", pos="0 0 5", dir="0 0 -1", diffuse="0.65 0.65 0.65"),
            floor,
            geom("plane", "0 0 -0.03", "30 30 0.1", "0.12 0.18 0.22 1"),
        ]
    )
    for x, y, size in (
        (0, height * CELL_SIZE / 2 + 0.05, (width * CELL_SIZE / 2 + 0.12, 0.05)),
        (0, -height * CELL_SIZE / 2 - 0.05, (width * CELL_SIZE / 2 + 0.12, 0.05)),
        (width * CELL_SIZE / 2 + 0.05, 0, (0.05, height * CELL_SIZE / 2 + 0.12)),
        (-width * CELL_SIZE / 2 - 0.05, 0, (0.05, height * CELL_SIZE / 2 + 0.12)),
    ):
        world.append(geom("box", f"{x} {y} 0.55", f"{size[0]} {size[1]} 0.55", "0.20 0.42 0.47 1"))
    for y, row in enumerate(mdp.terrain_mtx):
        for x, tile in enumerate(row):
            if tile == " ":
                continue
            body = element("body", name=f"{'pot' if tile == 'P' else 'tile'}_{x}_{y}")
            wx, wy = grid_to_world((x, y), mdp.shape)
            body.set("pos", f"{wx} {wy} 0")
            body.append(element("include", file=f"objects/official/stations/{TILES[tile]}.xml"))
            world.append(body)
    world.append(geom("plane", f"0 {-height * CELL_SIZE / 2 - 0.72} 0.012", "1.50 0.40 0.001", "1 1 1 1", "mat_legend"))
    item_count = 2 + 3 * len(mdp.get_pot_locations()) + len(mdp.get_counter_locations())
    build_physical_items(item_count, world)
    world.extend(
        [
            element("camera", name="overview", pos=f"0 -0.35 {height * CELL_SIZE * 1.45 + 1.6}", quat="1 0 0 0"),
            element(
                "camera",
                name="side",
                pos=f"{width * CELL_SIZE * 1.2} {-height * CELL_SIZE * 1.3} {height * CELL_SIZE * 1.25}",
                xyaxes=camera_xyaxes((width * CELL_SIZE * 1.2, -height * CELL_SIZE * 1.3, height * CELL_SIZE * 1.25)),
            ),
            element("include", file="objects/official/robots/robot_A_body.xml"),
            element("include", file="objects/official/robots/robot_B_body.xml"),
        ]
    )
    root.append(world)
    for label in ("A", "B"):
        root.append(
            element(
                "contact", children=[element("include", file=f"objects/official/robots/robot_{label}_contacts.xml")]
            )
        )
    for label in ("A", "B"):
        root.append(
            element(
                "actuator", children=[element("include", file=f"objects/official/robots/robot_{label}_actuators.xml")]
            )
        )
    destination = SCENES / f"official_{layout_name}.xml"
    write(destination, root)
    return destination


def main():
    build_assets()
    build_robots()
    for layout in LAYOUTS:
        print(build_layout(layout))


if __name__ == "__main__":
    main()
