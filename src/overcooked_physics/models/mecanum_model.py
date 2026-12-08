import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from overcooked_physics.scene_assets import flatten_scene


def axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)])


def quat_multiply(left, right):
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def format_quat(quat):
    return " ".join(f"{value:.9f}" for value in quat)


def wheel_xml(robot, corner, position, handedness):
    rollers = []
    orbit = 0.075
    for index in range(8):
        theta = index * math.pi / 4
        x = orbit * math.cos(theta)
        z = orbit * math.sin(theta)
        quat = quat_multiply(axis_angle([0, 1, 0], theta), axis_angle([1, 0, 0], handedness * math.pi / 4))
        rollers.append(f"""
        <body name="{robot}_{corner}_roller_{index}" pos="{x:.6f} 0 {z:.6f}" quat="{format_quat(quat)}">
          <joint name="{robot}_{corner}_roller_{index}_spin" type="hinge" axis="0 0 1"/>
          <geom type="capsule" size="0.008 0.022" rgba="0.12 0.12 0.12 1" mass="0.025"
                contype="0" conaffinity="0"/>
        </body>""")
    x, y, z = position
    wheel_quat = quat_multiply(axis_angle([0, 0, 1], handedness * math.pi / 4), axis_angle([1, 0, 0], math.pi / 2))
    return f"""
    <body name="{robot}_{corner}" pos="{x} {y} {z}">
      <joint name="{robot}_{corner}_spin" type="hinge" axis="0 1 0"/>
      <geom name="{robot}_{corner}_wheel" type="sphere" size="0.065" quat="{format_quat(wheel_quat)}" rgba="0.08 0.08 0.08 1"
            condim="6" mass="0.35"/>
      {''.join(rollers)}
    </body>"""


def robot_xml(name, initial_position, rgba):
    x, y, z = initial_position
    wheels = "".join([
        wheel_xml(name, "fl", (-0.22, -0.18, -0.08), -1),
        wheel_xml(name, "fr", (0.22, -0.18, -0.08), 1),
        wheel_xml(name, "rl", (-0.22, 0.18, -0.08), 1),
        wheel_xml(name, "rr", (0.22, 0.18, -0.08), -1),
    ])
    return f"""
    <body name="{name}" pos="{x} {y} {z}">
      <joint name="{name}_chassis" type="free"/>
      <geom name="{name}_chassis_geom" type="box" size="0.27 0.20 0.055" rgba="{rgba}" mass="18"/>
      <geom name="{name}_top" type="box" size="0.17 0.12 0.025" pos="0 0 0.075" rgba="0.12 0.16 0.20 1" mass="1"/>
      <geom name="{name}_front" type="box" size="0.06 0.04 0.02" pos="0.22 0 0.09" rgba="0.85 0.85 0.85 1"
            contype="0" conaffinity="0"/>
      {wheels}
    </body>"""


def actuator_xml(robot):
    wheel_motors = "\n".join(
        f'    <velocity name="{robot}_{corner}_motor" joint="{robot}_{corner}_spin" kv="0.8" ctrlrange="-20 20"/>'
        for corner in ("fl", "fr", "rl", "rr")
    )
    return wheel_motors + f'''
    <general name="{robot}_fx" joint="{robot}_chassis" gear="1 0 0 0 0 0" ctrlrange="-100 100"/>
    <general name="{robot}_fy" joint="{robot}_chassis" gear="0 1 0 0 0 0" ctrlrange="-100 100"/>
    <general name="{robot}_yaw" joint="{robot}_chassis" gear="0 0 0 0 0 1" ctrlrange="-20 20"/>'''


def contact_xml(robot):
    pairs = "\n".join(
        f'    <pair name="{robot}_{corner}_contact" geom1="floor" geom2="{robot}_{corner}_wheel" '
        f'condim="6" friction="0.05 0.5 0.005 0.0001 0.0001"/>'
        for corner in ("fl", "fr", "rl", "rr")
    )
    return "  <contact>\n" + pairs + "\n  </contact>\n"


def build_scene(scene_path):
    root = flatten_scene(scene_path)
    root.find("option").set("timestep", "0.002")
    worldbody = root.find("worldbody")
    for body in list(worldbody):
        if body.tag == "body" and body.get("name") in ("robot_A", "robot_B"):
            worldbody.remove(body)
    for section in list(root):
        if section.tag in ("actuator", "contact"):
            root.remove(section)
    robots = robot_xml("robot_A", (-2.55, -2.0, 0.17), "0.10 0.35 0.85 1")
    robots += robot_xml("robot_B", (1.0, 0.4, 0.17), "0.95 0.45 0.10 1")
    worldbody.extend(list(ET.fromstring(f"<mujoco>{robots}</mujoco>")))
    root.append(ET.fromstring(contact_xml("robot_A")))
    root.append(ET.fromstring(contact_xml("robot_B")))
    actuators = "  <actuator>\n" + actuator_xml("robot_A") + "\n" + actuator_xml("robot_B") + "\n  </actuator>\n"
    root.append(ET.fromstring(actuators))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def main():
    scenes = Path(__file__).resolve().parents[1] / "scenes"
    output = scenes / "scene_mecanum.xml"
    output.write_text(build_scene(scenes / "scene.xml"), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
