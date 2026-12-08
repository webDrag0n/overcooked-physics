from pathlib import Path

from overcooked_physics.models.mecanum_model import actuator_xml, contact_xml, robot_xml


def station_xml(name, position, rgba):
    x, y = position
    return f"""
    <body name="{name}" pos="{x} {y} 0">
      <geom name="{name}_base" type="box" size="0.32 0.32 0.07" pos="0 0 0.07" rgba="{rgba}"/>
      <geom name="{name}_back" type="box" size="0.32 0.035 0.10" pos="0 0.285 0.17" rgba="{rgba}"/>
      <geom name="{name}_left" type="box" size="0.035 0.32 0.10" pos="-0.285 0 0.17" rgba="{rgba}"/>
      <geom name="{name}_right" type="box" size="0.035 0.32 0.10" pos="0.285 0 0.17" rgba="{rgba}"/>
    </body>"""


def free_object(name, position, size, rgba):
    x, y, z = position
    return f"""
    <body name="{name}" pos="{x} {y} {z}">
      <joint name="{name}_free" type="free"/>
      <geom name="{name}_geom" type="box" size="{size}" rgba="{rgba}" mass="0.4"/>
    </body>"""


def build_scene():
    stations = "".join([
        station_xml("beef_station", (-2.5, -1.5), "0.45 0.18 0.18 0.9"),
        station_xml("lettuce_station", (0.0, -2.5), "0.20 0.55 0.25 0.9"),
        station_xml("bread_station", (2.5, -1.5), "0.75 0.55 0.20 0.9"),
        station_xml("assembly_station", (2.0, 1.5), "0.35 0.22 0.65 0.9"),
        station_xml("serve_station", (-2.0, 1.5), "0.20 0.60 0.32 0.9"),
        station_xml("trash_bin", (2.5, 1.5), "0.35 0.35 0.35 0.9"),
    ])
    objects = "".join([
        free_object("payload", (-2.5, -1.5, 0.17), "0.10 0.10 0.06", "0.65 0.12 0.10 1"),
        free_object("lettuce", (0.0, -2.5, 0.17), "0.11 0.11 0.05", "0.15 0.75 0.20 1"),
        free_object("bread", (2.5, -1.5, 0.17), "0.12 0.08 0.06", "0.85 0.60 0.20 1"),
        free_object("trash", (-2.5, 1.0, 0.12), "0.08 0.08 0.08", "0.25 0.25 0.25 1"),
        free_object("burger", (2.0, 1.5, 0.18), "0.13 0.13 0.07", "0.75 0.35 0.08 0.04"),
    ])
    robots = robot_xml("robot_A", (-2.55, -2.0, 0.17), "0.10 0.35 0.85 1")
    robots += robot_xml("robot_B", (0.8, -0.1, 0.17), "0.95 0.45 0.10 1"
    )
    actuators = "  <actuator>\n" + actuator_xml("robot_A") + "\n" + actuator_xml("robot_B") + "\n  </actuator>\n"
    contacts = contact_xml("robot_A") + contact_xml("robot_B")
    return f'''<mujoco model="overcooked3d_kitchen">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <visual>
    <global offwidth="800" offheight="600"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.75 0.75 0.75"/>
    <rgba haze="0.9 0.95 1.0 1.0"/>
  </visual>
  <worldbody>
    <light name="key" pos="0 0 4" dir="0 0 -1" diffuse="0.8 0.8 0.8" ambient="0.35 0.35 0.35"/>
    <light name="fill" pos="2 -3 2" dir="-0.4 0.6 -1" diffuse="0.45 0.45 0.45"/>
    <geom name="floor" type="plane" pos="0 0 0" size="6 6 0.1" rgba="0.90 0.88 0.84 1" friction="0.8 0.005 0.0001"/>
    <camera name="overview" pos="0 0 6.5" quat="1 0 0 0"/>
    <camera name="side" pos="0 -6.5 3.8" xyaxes="1 0 0 0 0.857 0.514"/>
    <body name="handover_station" pos="0 -0.5 0.012">
      <geom type="cylinder" size="0.55 0.012" rgba="0.9 0.7 0.15 0.35" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.48 0.014" rgba="0.9 0.7 0.15 0.20" contype="0" conaffinity="0"/>
    </body>
    <body name="trash_source" pos="-2.5 1.0 0.01">
      <geom type="cylinder" size="0.32 0.01" rgba="0.35 0.35 0.35 0.35" contype="0" conaffinity="0"/>
    </body>
    {stations}
    {objects}
    {robots}
  </worldbody>
{contacts}{actuators}</mujoco>'''


def main():
    scenes = Path(__file__).resolve().parents[1] / "scenes"
    output = scenes / "kitchen_generated.xml"
    output.write_text(build_scene(), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
