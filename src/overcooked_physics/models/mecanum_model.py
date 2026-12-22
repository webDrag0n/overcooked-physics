import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from overcooked_physics.models.hand_model import fingers_xml, hand_actuators
from overcooked_physics.scene_assets import flatten_scene


def axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)])


def quat_multiply(left, right):
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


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
    wheel_quat = quat_multiply(
        axis_angle([0, 0, 1], handedness * math.pi / 4), axis_angle([1, 0, 0], math.pi / 2)
    )
    return f"""
    <body name="{robot}_{corner}" pos="{x} {y} {z}">
      <joint name="{robot}_{corner}_spin" type="hinge" axis="0 1 0"/>
      <geom name="{robot}_{corner}_wheel" type="sphere" size="0.065" quat="{format_quat(wheel_quat)}" rgba="0.08 0.08 0.08 1"
            condim="6" mass="0.35"/>
      {''.join(rollers)}
    </body>"""


ARM_LINK_1 = 0.348
ARM_LINK_2 = 0.318
HAND_OFFSET = 0.20
SHOULDER_HEIGHT = 0.847
SHOULDER_HALF_WIDTH = 0.209

# Intrinsic axes in kinematic order. Degrees at the design boundary, radians
# in both MJCF and the controller. Zero pitch points forwards, +90 points down.
# Each row gives axis, hard stops, position gain, torque limit, damping, armature.
ARM_AXES = {
    "shoulder_pitch": ("0 1 0", (-78, 142), 175, 55, 3.8, 0.035),
    "shoulder_yaw": ("0 0 1", (-78, 78), 165, 48, 3.5, 0.03),
    "upper_twist": ("1 0 0", (-112, 112), 108, 32, 2.1, 0.018),
    "elbow": ("0 -1 0", (5, 130), 125, 36, 2.3, 0.018),
    "forearm_roll": ("1 0 0", (-145, 145), 55, 12, 0.7, 0.006),
    "wrist_yaw": ("0 0 1", (-62, 62), 60, 12, 0.8, 0.006),
    "wrist": ("0 1 0", (-78, 80), 60, 12, 0.8, 0.006),
}
HINGES = tuple(ARM_AXES)


def arm_range(name):
    return " ".join(f"{math.radians(value):.10f}" for value in ARM_AXES[name][1])


def arm_xml(robot, side):
    sign = 1 if side == "left" else -1
    prefix = f"{robot}_{side}"

    def hinge(name):
        axis, _, _, _, damping, armature = ARM_AXES[name]
        return (
            f'<joint name="{prefix}_{name}_joint" type="hinge" axis="{axis}" '
            f'range="{arm_range(name)}" damping="{damping}" armature="{armature}" limited="true"/>'
        )

    # Shells stop short of the elbow hub. At the flexion stop their rounded
    # ends must still clear one another. Only the shared axle occupies the pivot.
    return f"""
    <body name="{prefix}_shoulder" pos="0.02 {sign * SHOULDER_HALF_WIDTH} {SHOULDER_HEIGHT}">
      {hinge("shoulder_pitch")}
      {hinge("shoulder_yaw")}
      <geom name="{prefix}_shoulder_geom" type="sphere" size="0.054" mass="0.25" contype="2" conaffinity="7"/>
      <body name="{prefix}_upper_arm">
        {hinge("upper_twist")}
        <geom name="{prefix}_upper_arm_geom" type="capsule" fromto="0.070 0 0 {ARM_LINK_1 - 0.104} 0 0"
              size="0.041" mass="0.35" contype="2" conaffinity="7"/>
        <body name="{prefix}_forearm" pos="{ARM_LINK_1} 0 0">
          {hinge("elbow")}
          <geom name="{prefix}_elbow_geom" type="sphere" size="0.048" mass="0.12" contype="2" conaffinity="7"/>
          <geom name="{prefix}_forearm_geom" type="capsule" fromto="0.104 0 0 {ARM_LINK_2 - 0.054} 0 0"
                size="0.037" mass="0.28" contype="2" conaffinity="7"/>
          <body name="{prefix}_hand" pos="{ARM_LINK_2} 0 0">
            {hinge("forearm_roll")}
            {hinge("wrist_yaw")}
            {hinge("wrist")}
            <geom name="{prefix}_wrist_geom" type="sphere" size="0.034" mass="0.04" contype="2" conaffinity="7"/>
            <geom name="{prefix}_palm_geom" type="box" pos="0.052 0 0" size="0.052 0.054 0.023"
                  mass="0.106" contype="0" conaffinity="0"/>
            <site name="{prefix}_grip" pos="{HAND_OFFSET} 0 0" size="0.018" rgba="0.2 1 0.2 0.5"/>
            {fingers_xml(prefix, side)}
          </body>
        </body>
      </body>
    </body>"""


def robot_xml(name, initial_position, rgba):
    x, y, z = initial_position
    wheels = "".join(
        [
            wheel_xml(name, "fl", (-0.22, -0.18, -0.08), -1),
            wheel_xml(name, "fr", (0.22, -0.18, -0.08), 1),
            wheel_xml(name, "rl", (-0.22, 0.18, -0.08), 1),
            wheel_xml(name, "rr", (0.22, 0.18, -0.08), -1),
        ]
    )
    arms = arm_xml(name, "left") + arm_xml(name, "right")
    return f"""
    <body name="{name}" pos="{x} {y} {z}">
      <joint name="{name}_chassis" type="free"/>
      <geom name="{name}_chassis_geom" type="box" size="0.27 0.20 0.055" rgba="{rgba}" mass="18"/>
      <geom name="{name}_top" type="box" size="0.17 0.12 0.025" pos="0 0 0.075" rgba="0.12 0.16 0.20 1" mass="1"/>
      <geom name="{name}_front" type="box" size="0.06 0.04 0.02" pos="0.22 0 0.09" rgba="0.85 0.85 0.85 1"
            contype="0" conaffinity="0"/>
      <body name="{name}_torso" pos="0 0 0.12">
        <geom name="{name}_waist_geom" type="cylinder" size="0.12 0.07" pos="0 0 0.04" rgba="0.12 0.16 0.20 1" mass="2"
              contype="0" conaffinity="0"/>
        <geom name="{name}_torso_geom" type="box" size="0.123 0.118 0.295" pos="0 0 0.407" rgba="{rgba}" mass="3"
              contype="4" conaffinity="2"/>
        <geom name="{name}_chest_geom" type="box" size="0.018 0.12 0.07" pos="0.135 0 0.59" rgba="0.85 0.85 0.85 1"
              contype="0" conaffinity="0"/>
        <body name="{name}_head" pos="0.015 0 0.88">
          <joint name="{name}_look_yaw_joint" type="hinge" axis="0 0 1" range="-0.75 0.75" damping="0.30" armature="0.004"/>
          <joint name="{name}_look_pitch_joint" type="hinge" axis="0 1 0" range="-0.18 0.48" damping="0.30" armature="0.004"/>
          <geom name="{name}_neck_geom" type="cylinder" size="0.045 0.055" pos="0 0 -0.04" rgba="0.12 0.16 0.20 1" mass="0.2"
                contype="0" conaffinity="0"/>
          <geom name="{name}_head_geom" type="ellipsoid" size="0.119 0.14 0.092" rgba="0.86 0.88 0.90 1" mass="0.65"
                contype="4" conaffinity="2"/>
          <geom name="{name}_eye_left" type="sphere" size="0.022" pos="0.105 0.043 0.025" rgba="0.03 0.08 0.12 1"
                contype="0" conaffinity="0"/>
          <geom name="{name}_eye_right" type="sphere" size="0.022" pos="0.105 -0.043 0.025" rgba="0.03 0.08 0.12 1"
                contype="0" conaffinity="0"/>
        </body>
      </body>
      {arms}
      {wheels}
    </body>"""


def actuator_xml(robot):
    wheel_motors = "\n".join(
        f'    <velocity name="{robot}_{corner}_motor" joint="{robot}_{corner}_spin" kv="0.8" ctrlrange="-20 20"/>'
        for corner in ("fl", "fr", "rl", "rr")
    )
    arm_actuators = []
    for side in ("left", "right"):
        for joint, (_, _, gain, force, _, _) in ARM_AXES.items():
            arm_actuators.append(
                f'    <position name="{robot}_{side}_{joint}" joint="{robot}_{side}_{joint}_joint" '
                f'kp="{gain}" forcerange="-{force} {force}" ctrlrange="{arm_range(joint)}" ctrllimited="true"/>'
            )
        arm_actuators.extend(hand_actuators(f"{robot}_{side}"))
    return (
        wheel_motors
        + "\n"
        + "\n".join(arm_actuators)
        + f"""
    <position name="{robot}_look_yaw" joint="{robot}_look_yaw_joint" kp="12" kv="0.36" ctrlrange="-0.75 0.75" forcerange="-2 2"/>
    <position name="{robot}_look_pitch" joint="{robot}_look_pitch_joint" kp="12" kv="0.36" ctrlrange="-0.18 0.48" forcerange="-2 2"/>
    <general name="{robot}_fx" joint="{robot}_chassis" gear="1 0 0 0 0 0" ctrlrange="-180 180"/>
    <general name="{robot}_fy" joint="{robot}_chassis" gear="0 1 0 0 0 0" ctrlrange="-180 180"/>
    <general name="{robot}_roll" joint="{robot}_chassis" gear="0 0 0 1 0 0" ctrlrange="-60 60"/>
    <general name="{robot}_pitch" joint="{robot}_chassis" gear="0 0 0 0 1 0" ctrlrange="-60 60"/>
    <general name="{robot}_yaw" joint="{robot}_chassis" gear="0 0 0 0 0 1" ctrlrange="-30 30"/>"""
    )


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
    actuators = (
        "  <actuator>\n" + actuator_xml("robot_A") + "\n" + actuator_xml("robot_B") + "\n  </actuator>\n"
    )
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
