from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from overcooked_physics.models.mecanum_model import actuator_xml, contact_xml, robot_xml

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "src" / "overcooked_physics" / "scenes"
OBJECTS = SCENES / "objects" / "overcooked"


def write_module(relative, elements):
    path = OBJECTS / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("mujoco", {"model": f"overcooked_{path.stem}"})
    root.extend(elements)
    ET.indent(root, space="  ")
    path.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")


def geom(name, kind, pos, size, rgba, extra=None):
    attributes = {
        "name": name,
        "type": kind,
        "pos": pos,
        "size": size,
        "rgba": rgba,
    }
    if extra:
        attributes.update(extra)
    return ET.Element("geom", attributes)


def label_geometry(label, side):
    positions = {
        "south": ("0 -0.25 0.306", None),
        "west": ("-0.25 0 0.306", "0.707106781 0 0 0.707106781"),
        "east": ("0.25 0 0.306", "0.707106781 0 0 -0.707106781"),
        "top": ("0 0 0.306", None),
    }
    position, quat = positions[side]
    attributes = {
        "name": f"{label}_label",
        "type": "plane",
        "pos": position,
        "size": "0.28 0.08 0.001",
        "material": f"oc_label_{label}",
        "contype": "0",
        "conaffinity": "0",
    }
    if quat:
        attributes["quat"] = quat
    return ET.Element("geom", attributes)


def station(name, xy, rgba, label, side, kind):
    body = ET.Element("body", {"name": name, "pos": f"{xy[0]} {xy[1]} 0"})
    base_name = "nav_trash_source_base" if kind == "trash_source" else f"{name}_base"
    body.append(geom(base_name, "box", "0 0 0.15", "0.36 0.36 0.15", rgba))
    if kind == "ingredient":
        body.append(geom(f"{name}_back", "box", "0 0.32 0.36", "0.32 0.035 0.06", rgba,
                         {"contype": "0", "conaffinity": "0"}))
        for x, suffix in ((-0.32, "left"), (0.32, "right")):
            body.append(geom(f"{name}_{suffix}", "box", f"{x} 0 0.36", "0.035 0.32 0.06", rgba,
                             {"contype": "0", "conaffinity": "0"}))
    if kind == "assembly":
        body.append(geom("stove_pot", "cylinder", "0 0 0.37", "0.17 0.07", "0.16 0.18 0.21 1",
                         {"contype": "0", "conaffinity": "0"}))
        body.append(geom("stove_pot_inner", "cylinder", "0 0 0.442", "0.135 0.005", "0.04 0.05 0.06 1",
                         {"contype": "0", "conaffinity": "0"}))
        for x in (-0.22, 0.22):
            body.append(geom(f"pot_handle_{x}", "box", f"{x} 0 0.39", "0.05 0.035 0.025", "0.12 0.13 0.15 1",
                             {"contype": "0", "conaffinity": "0"}))
        body.append(geom("cook_progress_track", "box", "0 -0.27 0.46", "0.20 0.025 0.008", "0.10 0.12 0.15 1",
                         {"contype": "0", "conaffinity": "0"}))
        body.append(geom("cook_progress_fill", "box", "-0.20 -0.27 0.47", "0.001 0.018 0.009", "0.95 0.55 0.10 1",
                         {"contype": "0", "conaffinity": "0"}))
    if kind == "serve":
        body.append(geom("serving_plate", "cylinder", "0 0 0.315", "0.17 0.015", "0.94 0.94 0.90 1",
                         {"contype": "0", "conaffinity": "0"}))
    if kind == "trash_bin":
        body.append(geom("trash_rim", "cylinder", "0 0 0.35", "0.19 0.05", "0.18 0.20 0.22 1",
                         {"contype": "0", "conaffinity": "0"}))
        body.append(geom("trash_opening", "cylinder", "0 0 0.401", "0.15 0.005", "0.03 0.04 0.05 1",
                         {"contype": "0", "conaffinity": "0"}))
    if kind == "trash_source":
        body.append(geom("scraps_area", "cylinder", "0 0 0.307", "0.20 0.006", "0.20 0.23 0.25 1",
                         {"contype": "0", "conaffinity": "0"}))
    body.append(label_geometry(label, side))
    return body


def item(name, position, kind, size, rgba):
    body = ET.Element("body", {"name": name, "pos": " ".join(str(value) for value in position)})
    body.append(ET.Element("joint", {"name": f"{name}_free", "type": "free"}))
    body.append(geom(f"{name}_geom", kind, "0 0 0", size, rgba, {"mass": "0.4"}))
    return body


def handover():
    body = ET.Element("body", {"name": "handover_station", "pos": "0 -0.4 0"})
    body.append(geom("nav_handover_base", "box", "0 0 0.15", "0.55 0.22 0.15", "0.58 0.43 0.18 1"))
    body.append(label_geometry("handover", "top"))
    return body


def cameras():
    position = np.array([6.5, -8.5, 8.5])
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    xyaxes = " ".join(f"{value:.9f}" for value in [*right, *up])
    return [
        ET.Element("camera", {"name": "overview", "pos": "0 0 9.0", "quat": "1 0 0 0"}),
        ET.Element("camera", {"name": "side", "pos": "8 -10 8", "xyaxes": xyaxes}),
    ]


ROOM = """
<geom name="floor" type="plane" pos="0 0 0" size="4.4 4.4 0.1" rgba="0.9 0.88 0.84 1" material="oc_floor" friction="0.8 0.005 0.0001"/>
<geom name="studio_backdrop" type="plane" pos="0 0 -0.03" size="30 30 0.1" rgba="0.12 0.18 0.22 1" contype="0" conaffinity="0"/>
<geom name="nav_wall_north" type="box" pos="0 3.65 0.45" size="3.73 0.08 0.45" rgba="0.20 0.42 0.47 1"/>
<geom name="nav_wall_south" type="box" pos="0 -3.65 0.45" size="3.73 0.08 0.45" rgba="0.20 0.42 0.47 1"/>
<geom name="nav_wall_west" type="box" pos="-3.65 0 0.45" size="0.08 3.73 0.45" rgba="0.20 0.42 0.47 1"/>
<geom name="nav_wall_east" type="box" pos="3.65 0 0.45" size="0.08 3.73 0.45" rgba="0.20 0.42 0.47 1"/>
<geom name="wall_cap_north" type="box" pos="0 3.65 0.92" size="3.76 0.10 0.035" rgba="0.10 0.23 0.28 1" contype="0" conaffinity="0"/>
<geom name="wall_cap_south" type="box" pos="0 -3.65 0.92" size="3.76 0.10 0.035" rgba="0.10 0.23 0.28 1" contype="0" conaffinity="0"/>
<geom name="wall_cap_west" type="box" pos="-3.65 0 0.92" size="0.10 3.76 0.035" rgba="0.10 0.23 0.28 1" contype="0" conaffinity="0"/>
<geom name="wall_cap_east" type="box" pos="3.65 0 0.92" size="0.10 3.76 0.035" rgba="0.10 0.23 0.28 1" contype="0" conaffinity="0"/>
<geom name="nav_counter_north_0" type="box" pos="-2.93 2.95 0.15" size="0.37 0.36 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_north_1" type="box" pos="-1.10 2.95 0.15" size="0.74 0.36 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_north_2" type="box" pos="1.10 2.95 0.15" size="0.74 0.36 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_north_3" type="box" pos="2.93 2.95 0.15" size="0.37 0.36 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_left_north" type="box" pos="-2.95 1.975 0.15" size="0.36 0.615 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_left_mid" type="box" pos="-2.95 -0.4 0.15" size="0.36 1.04 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_left_south" type="box" pos="-2.95 -2.735 0.15" size="0.36 0.575 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_right_north" type="box" pos="2.95 1.975 0.15" size="0.36 0.615 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_right_mid" type="box" pos="2.95 -0.4 0.15" size="0.36 1.04 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="nav_counter_right_south" type="box" pos="2.95 -2.735 0.15" size="0.36 0.575 0.15" rgba="0.72 0.51 0.30 1"/>
<geom name="backsplash_north" type="box" pos="0 3.42 0.48" size="3.30 0.035 0.24" rgba="0.60 0.77 0.77 1" contype="0" conaffinity="0"/>
<geom name="serve_window" type="box" pos="-3.555 1.0 0.58" size="0.025 0.65 0.32" rgba="0.08 0.17 0.23 1" contype="0" conaffinity="0"/>
<geom name="serve_window_top" type="box" pos="-3.52 1.0 0.94" size="0.05 0.72 0.04" rgba="0.75 0.78 0.78 1" contype="0" conaffinity="0"/>
<geom name="serve_window_left" type="box" pos="-3.52 0.31 0.58" size="0.05 0.04 0.36" rgba="0.75 0.78 0.78 1" contype="0" conaffinity="0"/>
<geom name="serve_window_right" type="box" pos="-3.52 1.69 0.58" size="0.05 0.04 0.36" rgba="0.75 0.78 0.78 1" contype="0" conaffinity="0"/>
<geom name="kitchen_color_legend" type="plane" pos="0 -3.20 0.012" size="1.55 0.413333 0.001" material="oc_legend" contype="0" conaffinity="0"/>
"""


def include(parent, path):
    ET.SubElement(parent, "include", {"file": path})


def build_root():
    root = ET.Element("mujoco", {"model": "overcooked_enclosed_kitchen"})
    root.append(ET.Element("option", {"timestep": "0.002", "gravity": "0 0 -9.81", "integrator": "Euler"}))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1200", "offheight": "900"})
    ET.SubElement(visual, "headlight", {"ambient": "0.55 0.55 0.55", "diffuse": "0.75 0.75 0.75"})
    ET.SubElement(visual, "rgba", {"haze": "0.9 0.95 1.0 1.0"})
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", {
        "name": "oc_floor_texture", "type": "2d", "builtin": "checker",
        "rgb1": "0.91 0.89 0.82", "rgb2": "0.72 0.78 0.77", "width": "256", "height": "256",
    })
    ET.SubElement(asset, "material", {"name": "oc_floor", "texture": "oc_floor_texture", "texrepeat": "8 8"})
    labels = ("beef", "lettuce", "bread", "cook", "serve", "scraps", "trash", "handover", "plate",
              "robot_A", "robot_B", "legend")
    for label in labels:
        ET.SubElement(asset, "texture", {
            "name": f"oc_{label}_texture", "type": "2d", "file": f"assets/labels/{label}.png",
        })
        ET.SubElement(asset, "material", {
            "name": f"oc_label_{label}" if label not in ("robot_A", "robot_B", "legend") else f"oc_{label}",
            "texture": f"oc_{label}_texture", "texuniform": "false", "texrepeat": "1 1", "emission": "0.3",
        })
    world = ET.SubElement(root, "worldbody")
    modules = [
        "objects/overcooked/environment/cameras.xml",
        "objects/kitchen/environment/lights.xml",
        "objects/overcooked/environment/room.xml",
        "objects/overcooked/stations/beef_station.xml",
        "objects/overcooked/stations/lettuce_station.xml",
        "objects/overcooked/stations/bread_station.xml",
        "objects/overcooked/stations/assembly_station.xml",
        "objects/overcooked/stations/serve_station.xml",
        "objects/overcooked/stations/plate_station.xml",
        "objects/overcooked/stations/trash_bin.xml",
        "objects/overcooked/stations/trash_source.xml",
        "objects/overcooked/stations/handover_station.xml",
        "objects/overcooked/items/beef.xml",
        "objects/overcooked/items/lettuce.xml",
        "objects/overcooked/items/bread.xml",
        "objects/overcooked/items/plate.xml",
        "objects/overcooked/items/trash.xml",
        "objects/overcooked/items/burger.xml",
        "objects/overcooked/robots/robot_A/body.xml",
        "objects/overcooked/robots/robot_B/body.xml",
    ]
    for module in modules:
        include(world, module)
    for robot in ("A", "B"):
        section = ET.SubElement(root, "contact")
        include(section, f"objects/overcooked/robots/robot_{robot}/contacts.xml")
    actuator = ET.SubElement(root, "actuator")
    include(actuator, "objects/overcooked/robots/robot_A/actuators.xml")
    include(actuator, "objects/overcooked/robots/robot_B/actuators.xml")
    ET.indent(root, space="  ")
    (SCENES / "overcooked_kitchen.xml").write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")


def main():
    write_module("environment/cameras.xml", cameras())
    room = ET.fromstring(f"<mujoco>{ROOM}</mujoco>")
    write_module("environment/room.xml", list(room))
    definitions = (
        ("beef_station", (-2.2, 2.95), "0.65 0.24 0.22 1", "beef", "south", "ingredient"),
        ("lettuce_station", (0.0, 2.95), "0.25 0.58 0.34 1", "lettuce", "south", "ingredient"),
        ("bread_station", (2.2, 2.95), "0.78 0.57 0.24 1", "bread", "south", "ingredient"),
        ("assembly_station", (2.95, 1.0), "0.40 0.29 0.62 1", "cook", "west", "assembly"),
        ("serve_station", (-2.95, 1.0), "0.20 0.55 0.43 1", "serve", "east", "serve"),
        ("plate_station", (-2.95, -0.35), "0.30 0.55 0.58 1", "plate", "east", "plate"),
        ("trash_bin", (2.95, -1.8), "0.30 0.33 0.36 1", "trash", "west", "trash_bin"),
        ("trash_source", (-2.95, -1.8), "0.38 0.40 0.42 1", "scraps", "east", "trash_source"),
    )
    for definition in definitions:
        write_module(f"stations/{definition[0]}.xml", [station(*definition)])
    write_module("stations/handover_station.xml", [handover()])
    items = (
        ("beef", "payload", (-2.2, 2.95, 0.37), "box", "0.10 0.10 0.06", "0.75 0.16 0.13 1"),
        ("lettuce", "lettuce", (0.0, 2.95, 0.36), "ellipsoid", "0.11 0.11 0.05", "0.20 0.80 0.28 1"),
        ("bread", "bread", (2.2, 2.95, 0.37), "ellipsoid", "0.12 0.08 0.06", "0.90 0.64 0.23 1"),
        ("plate", "plate", (-2.95, -0.35, 0.34), "cylinder", "0.17 0.018", "0.94 0.94 0.90 1"),
        ("trash", "trash", (-2.95, -1.8, 0.39), "box", "0.08 0.08 0.08", "0.24 0.26 0.28 1"),
        ("burger", "burger", (2.95, 1.0, 0.39), "box", "0.13 0.13 0.07", "0.75 0.35 0.08 0.04"),
    )
    for filename, name, position, kind, size, rgba in items:
        write_module(f"items/{filename}.xml", [item(name, position, kind, size, rgba)])
    for robot, position, rgba in (
        ("robot_A", (-2.2, 2.25, 0.17), "0.10 0.35 0.85 1"),
        ("robot_B", (0.8, 1.7, 0.17), "0.95 0.45 0.10 1"),
    ):
        body = ET.fromstring(robot_xml(robot, position, rgba))
        body.append(geom(f"{robot}_label", "box", "0 0 0.102", "0.12 0.12 0.001", "1 1 1 1", {
            "material": f"oc_{robot}", "contype": "0", "conaffinity": "0",
        }))
        write_module(f"robots/{robot}/body.xml", [body])
        write_module(f"robots/{robot}/actuators.xml", list(ET.fromstring(f"<mujoco>{actuator_xml(robot)}</mujoco>")))
        contacts = ET.fromstring(contact_xml(robot))
        write_module(f"robots/{robot}/contacts.xml", list(contacts))
    build_root()
    print(SCENES / "overcooked_kitchen.xml")


if __name__ == "__main__":
    main()
