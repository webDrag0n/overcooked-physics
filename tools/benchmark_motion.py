"""Compare MuJoCo motion across controllers. Run with the installed package.

Each robot starts in a fresh cramped_room reset. Ten unmeasured joint waits
let the chassis land. A drives one cell north before its pickup. Each pickup
includes the turn toward the dispenser, since rotation can overlap reaching.

The separate eight-action delivery to the pot starts directly from reset.
Sample qvel and ctrl before the action and after every physics step. Velocity
statistics use post-step samples. Acceleration and jerk are successive forward
differences of qvel, without filtering out contact impulses. Arm RMS pools all
seven hinge coordinates and ticks. Base RMS uses the XY vector norm per tick.
Command jumps are the largest absolute single-actuator change in one tick.
"""

import json

import numpy as np

from overcooked_physics import OvercookedPhysicsEnv
from overcooked_physics.models.hand_model import HAND_JOINTS
from overcooked_physics.models.mecanum_model import HINGES


def motion_stats(velocity, dt, unit, planar=False):
    def magnitude(values):
        return np.linalg.norm(values, axis=1) if planar else np.abs(values)

    def rms(values):
        return float(np.sqrt(np.mean(magnitude(values) ** 2)))

    acceleration = np.diff(velocity, axis=0) / dt
    jerk = np.diff(acceleration, axis=0) / dt
    return {
        f"peak_speed_{unit}_s": float(magnitude(velocity[1:]).max()),
        f"rms_speed_{unit}_s": rms(velocity[1:]),
        f"peak_acceleration_{unit}_s2": float(magnitude(acceleration).max()),
        f"rms_acceleration_{unit}_s2": rms(acceleration),
        f"rms_jerk_{unit}_s3": rms(jerk),
    }


def measure(env, agent, actions):
    model = env._physics.model
    dt = model.opt.timestep
    velocities = [env._physics.data.qvel.copy()]
    controls = [env._physics.data.ctrl.copy()]
    steps = []

    def record(tick):
        velocities.append(tick["physics"]["qvel"])
        controls.append(tick["physics"]["ctrl"])

    for action in actions:
        joint = ["stay", "stay"]
        joint[agent] = action
        _, _, done, info = env.step(joint, on_physics_step=record)
        result = info["skill_results"][agent]
        steps.append(
            {
                "action": action,
                "success": result["success"],
                "ticks": info["physics_steps"],
                "held": env._physics.items.held_items()[str(agent)],
            }
        )
        if done or not result["success"]:
            break

    velocity = np.stack(velocities)
    command_change = np.abs(np.diff(controls, axis=0))
    robot = f"robot_{'AB'[agent]}"
    base = model.joint(f"{robot}_chassis").dofadr[0]
    arm = result.get("arm", "right")
    prefix = f"{robot}_{arm}_"
    hinges = HINGES
    dofs = [model.joint(f"{prefix}{name}_joint").dofadr[0] for name in hinges]

    def max_jump(names, prefix=prefix):
        ids = [model.actuator(prefix + name).id for name in names]
        return float(command_change[:, ids].max())

    return {
        "success": bool(result["success"] and not env.physical_failures),
        "failure_reason": "physical_drop" if env.physical_failures else result["failure_reason"],
        "steps": steps,
        "drops": len(env.physical_failures),
        "duration_s": (len(velocities) - 1) * dt,
        "max_wheel_command_jump_rad_s": max_jump(
            ("fl_motor", "fr_motor", "rl_motor", "rr_motor"), robot + "_"
        ),
        "base_xy": motion_stats(velocity[:, base : base + 2], dt, "m", planar=True),
        "base_local_z_rotation": motion_stats(velocity[:, base + 5], dt, "rad"),
        f"{arm}_arm": motion_stats(velocity[:, dofs], dt, "rad"),
        "max_arm_command_jump_rad": max_jump(hinges),
        "max_finger_command_jump_rad": max_jump(HAND_JOINTS),
    }


def benchmark():
    report = {}
    for agent, turn in enumerate(("west", "east")):
        env = OvercookedPhysicsEnv(layout_name="cramped_room")
        try:
            env.reset()
            for _ in range(10):
                env.step(("stay", "stay"))
            report["timestep_s"] = env._physics.model.opt.timestep
            report["settling_s"] = env.physics_steps * report["timestep_s"]
            if agent == 0:
                report["A_north"] = measure(env, agent, ("north",))
            report[f"{'AB'[agent]}_pickup_{turn}_onion"] = measure(env, agent, (turn, "interact"))
            if agent == 0:
                env.reset()
                route = ("east", "north", "west", "west", "interact", "east", "north", "interact")
                report["A_onion_to_pot"] = measure(env, agent, route)
        finally:
            env.close()
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
