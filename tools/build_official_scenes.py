from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from overcooked_physics.geometry import CELL_SIZE, grid_to_world
from overcooked_physics.models.mecanum_model import actuator_xml, robot_xml

from food_visuals import dispenser_inertia, display_items, food_assets, physical_visuals
from kitchen_visuals import build_room, kitchen_assets, numbers, visual
from ladle_visuals import ladle_assets, ladle_bodies, pot_garnish
from robot_visuals import robot_assets, style_robot
from station_visuals import cabinet_faces, station_assets, station_geoms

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
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="unicode")


def mujoco(children):
    root = element("mujoco")
    root.extend(children)
    return root


def build_assets():
    stations = OBJECTS / "stations"
    items = OBJECTS / "items"
    for name in ("onion", "tomato", "dish"):
        write(items / f"{name}.xml", mujoco(dispenser_inertia(name) + display_items(name)))
    for name in TILES.values():
        parts = station_geoms(name)
        if name == "pot":
            parts.extend(pot_garnish())
        if name not in ("counter", "serve"):
            # The pass label follows the orientation of the hatch in cabinet_faces.
            y, z = {"pot": (-0.30, 0.629), "dish": (-0.206, 0.602)}.get(name, (0.344, 0.602))
            parts.append(visual("plane", f"mat_{name}", (0, y, z), (0.176, 0.038, 0.001), group="3"))
        write(stations / f"{name}.xml", mujoco(parts))

    materials = kitchen_assets() + station_assets() + robot_assets() + food_assets() + ladle_assets()
    for name in ("onion", "tomato", "pot", "dish", "serve", "robot_A", "robot_B"):
        texture = f"official_{name}_texture"
        material = ("oc_" if name.startswith("robot") else "mat_") + name
        materials.extend(
            [
                element("texture", name=texture, type="2d", file=f"assets/labels/{name}.png"),
                element("material", name=material, texture=texture, emission=".18", specular=".06"),
            ]
        )
    write(OBJECTS / "environment" / "assets.xml", mujoco([element("asset", children=materials)]))


def build_robots():
    source = SCENES / "objects" / "overcooked" / "robots"
    for label in ("A", "B"):
        robot = f"robot_{label}"
        color = "0.10 0.35 0.85 1" if label == "A" else "0.95 0.55 0.12 1"
        body_root = ET.fromstring(f"<mujoco>{robot_xml(robot, (0, 0, 0.145), color)}</mujoco>")
        style_robot(body_root, robot)
        write(OBJECTS / "robots" / f"{robot}_body.xml", body_root)
        actuator_root = ET.fromstring(f"<mujoco><actuator>{actuator_xml(robot)}</actuator></mujoco>")
        write(OBJECTS / "robots" / f"{robot}_actuators.xml", actuator_root.find("actuator"))
        contacts = ET.parse(source / f"robot_{label}" / "contacts.xml")
        for pair in contacts.getroot().iter("pair"):
            pair.set("condim", "3")
            pair.set("friction", "0.1 0.1 0.005 0.0001 0.0001")
        write(OBJECTS / "robots" / f"{robot}_contacts.xml", contacts.getroot())


def build_physical_items(count, world):
    for index in range(count):
        body = element("body", name=f"item_{index}", pos=f"0 0 {-2 - index * 0.25}", gravcomp="1")
        body.append(element("joint", name=f"item_{index}_free", type="free", damping="0.5"))
        body.append(
            element(
                "geom",
                name=f"item_{index}_geom",
                type="sphere",
                size="0.07 0.07 0.07",
                rgba="0.1 0.1 0.1 0",
                mass="0.2",
                condim="4",
                friction="1.0 1.0 0.02",
            )
        )
        body.extend(physical_visuals(index))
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
            element("compiler", angle="radian"),
            element("option", timestep="0.002", gravity="0 0 -9.81", integrator="Euler"),
            element(
                "visual",
                children=[
                    element("global", offwidth="1920", offheight="1440"),
                    element("quality", shadowsize="2048", offsamples="4"),
                    element("map", shadowclip="1", shadowscale="1"),
                    element("headlight", ambient=".52 .53 .55", diffuse=".18 .17 .16", specular=".14 .14 .14"),
                ],
            ),
        ]
    )
    root.append(element("statistic", center="0 0 .65", extent=max(width, height) * CELL_SIZE))
    root.append(element("include", file="objects/official/environment/assets.xml"))
    world = element("worldbody")
    build_room(world, mdp)
    aisle = set(mdp.get_valid_player_positions())
    for y, row in enumerate(mdp.terrain_mtx):
        for x, tile in enumerate(row):
            if tile == " ":
                continue
            body = element("body", name=f"{'pot' if tile == 'P' else 'tile'}_{x}_{y}")
            wx, wy = grid_to_world((x, y), mdp.shape)
            body.set("pos", f"{wx} {wy} 0")
            station = element("include", file=f"objects/official/stations/{TILES[tile]}.xml")
            if tile in ("O", "T", "D"):
                # The open side of each dispenser faces local -Y. Keep the
                # stocked side away from the hand entering from the aisle.
                for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
                    if (x + dx, y + dy) in aisle:
                        station = element("frame", [station], euler=f"0 0 {np.arctan2(dx, dy)}")
                        break
            body.append(station)
            body.extend(cabinet_faces(mdp, x, y))
            world.append(body)
    item_count = 2 + 3 * len(mdp.get_pot_locations()) + len(mdp.get_counter_locations())
    build_physical_items(item_count, world)
    world.extend(ladle_bodies())
    span = max(width * 0.75, height) * CELL_SIZE
    side = (-1.48 * span, 1.90 * span, 1.70 * span)
    target = (0, 0, 0.435)
    bench = (-0.64 * span, 1.22 * span, 0.85 * span)
    world.extend(
        [
            element(
                "camera", name="overview", pos=numbers((0.05, -0.18, 3.6 * span + 2.2)), quat="1 0 0 0", fovy="18"
            ),
            element(
                "camera",
                name="side",
                pos=numbers(side),
                xyaxes=camera_xyaxes(side, target),
                fovy="31" if width / height < 1.4 else "27",
            ),
            element(
                "camera", name="workbench", pos=numbers(bench), xyaxes=camera_xyaxes(bench, (0, 0, 0.77)), fovy="36"
            ),
            element("include", file="objects/official/robots/robot_A_body.xml"),
            element("include", file="objects/official/robots/robot_B_body.xml"),
        ]
    )
    root.append(world)
    equality = element("equality")
    for label in ("A", "B"):
        equality.append(
            element(
                "weld",
                name=f"robot_{label}_grasp_weld",
                body1=f"robot_{label}_right_hand",
                body2="item_0",
                anchor="0 0 0",
                relpose="0 0 0 1 0 0 0",
                active="false",
            )
        )
    root.append(equality)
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
