import math
from pathlib import Path

import mujoco
import numpy as np

from overcooked_physics.api import OvercookedPhysicsEnv
from overcooked_physics.benchmark import save_rendered_episode
from overcooked_physics.recording import (
    SCHEMA_VERSION,
    action_from_record,
    read_records,
    to_jsonable,
)
from overcooked_physics.scene_assets import validate_scene_bundle


class ReplayMismatch(AssertionError):
    pass


def replay_trajectory(trajectory_path, *, scene_file=None, tolerance=1e-9, max_steps=None, output_dir=None):
    trajectory_path = Path(trajectory_path)
    records = iter(read_records(trajectory_path))
    env = None
    rewards = []
    max_errors = {"qpos": 0.0, "qvel": 0.0, "ctrl": 0.0, "score": 0.0, "reward": 0.0}
    checked_steps = 0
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

    try:
        header = next(records)
        if header.get("record_type") != "episode_start" or header.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported trajectory header or schema version")
        config = dict(header["config"])
        config.setdefault("cooking_enabled", False)
        config.setdefault("recipe_mode", "pot_recipe")
        packaged_scene = trajectory_path.parent / "scene.xml"
        if scene_file is not None:
            config["scene_file"] = scene_file
        elif packaged_scene.is_file():
            config["scene_file"] = str(packaged_scene)
        elif not Path(config["scene_file"]).is_file():
            config["scene_file"] = None
        config["render"] = output_dir is not None
        env = OvercookedPhysicsEnv(**config)
        try:
            validate_scene_bundle(env.config["scene_file"], header["environment"])
        except ValueError as error:
            raise ReplayMismatch(str(error)) from error
        observation = env.reset()
        physics = env.connector._env
        initial_physics = header["initial_physics"]
        initial_matches = all(
            np.array_equal(env.physics_snapshot()[name], initial_physics[name])
            for name in ("qpos", "qvel", "ctrl")
        )
        if not initial_matches:
            physics.data.qpos[:] = initial_physics["qpos"]
            physics.data.qvel[:] = initial_physics["qvel"]
            physics.data.ctrl[:] = initial_physics["ctrl"]
            mujoco.mj_forward(physics.model, physics.data)
            observation = env.observation()
        if "rng_state" in header:
            physics.rng.bit_generator.state = header["rng_state"]
        if to_jsonable(observation) != header["initial_observation"]:
            raise ReplayMismatch("Initial observations differ from the recording")
        for name in ("qpos", "qvel", "ctrl"):
            compare(env.physics_snapshot()[name], initial_physics[name], name, 0)
        previous_score = header["initial_score"]
        for record in records:
            record_type = record.get("record_type")
            if record_type == "episode_end":
                if record.get("incomplete"):
                    raise ReplayMismatch(f"Recorded episode is incomplete: {record.get('error')}")
                result = record["result"]
                if result["steps"] != checked_steps:
                    raise ReplayMismatch(f"Expected {result['steps']} transitions, checked {checked_steps}")
                if not math.isclose(math.fsum(rewards), result["reward_sum"], abs_tol=1e-8):
                    raise ReplayMismatch("Trajectory rewards do not match the episode summary")
                complete = True
                break
            if record_type != "transition":
                raise ReplayMismatch(f"Unknown record type: {record_type}")
            if max_steps is not None and checked_steps >= max_steps:
                break
            step = record["step"]
            if step != checked_steps:
                raise ReplayMismatch(f"Expected transition {checked_steps}, found {step}")
            actions = {
                int(agent): action_from_record(action)
                for agent, action in record["actions"].items()
            }
            observation, score, done, info = env.step(actions)
            for name in ("qpos", "qvel", "ctrl"):
                compare(env.physics_snapshot()[name], record["physics"][name], name, step)
            compare(score, record["score"], "score", step)
            reward = score - previous_score
            compare(reward, record["reward"], "reward", step)
            if to_jsonable(observation) != record["next_observation"]:
                raise ReplayMismatch(f"Step {step}: next observations differ")
            state = env.state_snapshot()
            state["simulation_time_s"] = env.connector.timestep * physics.model.opt.timestep
            state["score_breakdown"] = info["score_breakdown"]
            if to_jsonable(state) != record["state"]:
                raise ReplayMismatch(f"Step {step}: environment state differs")
            if done != record["environment_done"]:
                raise ReplayMismatch(f"Step {step}: termination flag differs")
            rewards.append(reward)
            previous_score = score
            checked_steps += 1
        report = {
            "trajectory": str(trajectory_path.resolve()),
            "episode_id": header["episode_id"],
            "checked_steps": checked_steps,
            "complete": complete,
            "tolerance": tolerance,
            "max_absolute_errors": max_errors,
            "reward_sum": math.fsum(rewards),
            "final_score": previous_score,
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
