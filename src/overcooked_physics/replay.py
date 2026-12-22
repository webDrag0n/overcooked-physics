import math
from pathlib import Path

import numpy as np

from overcooked_physics.api import OvercookedPhysicsEnv
from overcooked_physics.official import OFFICIAL_REVISION
from overcooked_physics.benchmark import save_rendered_episode
from overcooked_physics.recording import SCHEMA_VERSION, action_from_record, read_records, to_jsonable
from overcooked_physics.scene_assets import validate_scene_bundle


class ReplayMismatch(AssertionError):
    pass


def replay_trajectory(trajectory_path, *, scene_file=None, tolerance=1e-9, max_steps=None, output_dir=None):
    trajectory_path = Path(trajectory_path)
    records = iter(read_records(trajectory_path))
    env = None
    rewards = []
    physics_fields = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "eq_active", "eq_data")
    max_errors = dict.fromkeys((*physics_fields, "score", "reward"), 0.0)
    checked_steps = 0
    checked_mdp_steps = 0
    complete = False

    def compare(actual, expected, name, step):
        actual = np.asarray(actual, dtype=float)
        expected = np.asarray(expected, dtype=float)
        if actual.shape != expected.shape:
            raise ReplayMismatch(f"Step {step}: {name} shape {actual.shape} != {expected.shape}")
        error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
        max_errors[name] = max(max_errors[name], error)
        if error > tolerance:
            raise ReplayMismatch(f"Step {step}: {name} max error {error} exceeds {tolerance}")

    current_record = None

    def check_tick(tick):
        nonlocal checked_steps, current_record
        step = checked_steps
        if current_record is None or current_record.get("record_type") != "transition":
            raise ReplayMismatch(f"Missing physics transition {step}")
        if current_record["step"] != step or current_record["mdp_step"] != checked_mdp_steps:
            raise ReplayMismatch(f"Physics/MDP transition alignment differs at step {step}")
        for name in physics_fields:
            compare(tick["physics"][name], current_record["physics"][name], name, step)
        compare(tick["score"], current_record["score"], "score", step)
        compare(tick["reward"], current_record["reward"], "reward", step)
        if to_jsonable(tick["next_observation"]) != current_record["next_observation"]:
            raise ReplayMismatch(f"Step {step}: next observations differ")
        if to_jsonable(tick["state"]) != current_record["state"]:
            raise ReplayMismatch(f"Step {step}: environment state differs")
        if tick["environment_done"] != current_record["environment_done"]:
            raise ReplayMismatch(f"Step {step}: termination flag differs")
        if tick["terminated"] != current_record["terminated"] or tick["truncated"] != current_record["truncated"]:
            raise ReplayMismatch(f"Step {step}: physical or time-limit termination differs")
        if to_jsonable(tick["official_info"]) != current_record["official_info"]:
            raise ReplayMismatch(f"Step {step}: official MDP info differs")
        rewards.append(float(tick["reward"]))
        checked_steps += 1
        current_record = next(records, None)
        if max_steps is not None and checked_steps >= max_steps:
            raise StopIteration

    try:
        header = next(records)
        if header.get("record_type") != "episode_start" or header.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported trajectory header or schema version")
        config = dict(header["config"])
        config.pop("robot_model", None)
        config.pop("physical_manipulation", None)
        config.pop("grasp_mode", None)
        revision = config.pop("official_revision", header["environment"]["official_revision"])
        if revision != OFFICIAL_REVISION:
            raise ValueError(f"Official MDP revision mismatch: {revision} != {OFFICIAL_REVISION}")
        packaged_scene = trajectory_path.parent / "scene.xml"
        if scene_file is not None:
            config["scene_file"] = scene_file
        elif packaged_scene.is_file():
            config["scene_file"] = str(packaged_scene)
        config["render"] = output_dir is not None
        env = OvercookedPhysicsEnv(**config)
        try:
            validate_scene_bundle(env.config["scene_file"], header["environment"])
        except ValueError as error:
            raise ReplayMismatch(str(error)) from error
        observation = env.reset()
        initial_physics = header["initial_physics"]
        if to_jsonable(observation) != header["initial_observation"]:
            raise ReplayMismatch("Initial observations differ from the recording")
        for name in physics_fields:
            compare(env.physics_snapshot()[name], initial_physics[name], name, 0)
        current_record = next(records, None)
        while current_record is not None and current_record.get("record_type") == "transition":
            actions = {int(agent): action_from_record(action) for agent, action in current_record["actions"].items()}
            try:
                env.step(actions, on_physics_step=check_tick)
            except StopIteration:
                break
            checked_mdp_steps += 1
        if current_record is not None and current_record.get("record_type") == "episode_end":
            if current_record.get("incomplete"):
                raise ReplayMismatch(f"Recorded episode is incomplete: {current_record.get('error')}")
            result = current_record["result"]
            if result["physics_steps"] != checked_steps or result["steps"] != checked_mdp_steps:
                raise ReplayMismatch("Recorded MDP or physics step counts differ from the trajectory")
            if not math.isclose(math.fsum(rewards), result["reward_sum"], abs_tol=1e-8):
                raise ReplayMismatch("Trajectory rewards do not match the episode summary")
            complete = True
        elif current_record is not None:
            raise ReplayMismatch(f"Unknown record type: {current_record.get('record_type')}")
        report = {
            "trajectory": str(trajectory_path.resolve()),
            "episode_id": header["episode_id"],
            "checked_steps": checked_steps,
            "checked_mdp_steps": checked_mdp_steps,
            "complete": complete,
            "tolerance": tolerance,
            "max_absolute_errors": max_errors,
            "reward_sum": math.fsum(rewards),
            "final_score": env.episode_score(),
        }
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            report["rendered_frames"] = save_rendered_episode(env, output_dir, gif_name="replay.gif")
        return report
    finally:
        if hasattr(records, "close"):
            records.close()
        if env is not None:
            env.close()
