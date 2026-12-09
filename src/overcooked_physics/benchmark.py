import csv
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
import platform
import time

import mujoco
import numpy as np
from PIL import Image

from overcooked_physics import __version__
from overcooked_physics.api import OvercookedPhysicsEnv
from overcooked_physics.metrics import EpisodeMetrics, aggregate_metrics
from overcooked_physics.recording import (
    SCHEMA_VERSION,
    TrajectoryRecorder,
    canonical_action,
    file_sha256,
    write_json,
)
from overcooked_physics.scene_assets import copy_scene_bundle, scene_metadata

BENCHMARK_NAME = "Overcooked-Physics BeefBurger-v1"
COOKING_BENCHMARK_NAME = "Overcooked-Physics Cooking-v1"
COOKING_BENCHMARK_V2 = "Overcooked-Physics Cooking-v2"
COOKING_BENCHMARK_V3 = "Overcooked-Physics Cooking-v3"


def _benchmark_name(env):
    if not env.config.get("cooking_enabled", False):
        return BENCHMARK_NAME
    if env.config.get("plate_required", False):
        return COOKING_BENCHMARK_V3
    if env.config.get("recipe_mode", "pot_recipe") == "beef_burger":
        return COOKING_BENCHMARK_V2
    return COOKING_BENCHMARK_NAME


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _policy_metadata(policy):
    source = Path(inspect.getfile(type(policy)))
    return {
        "class": f"{type(policy).__module__}.{type(policy).__qualname__}",
        "source_file": str(source),
        "source_sha256": file_sha256(source),
    }


def _environment_metadata(env):
    physics = env.connector._env
    scene = Path(env.config["scene_file"]).resolve()
    return {
        "package_version": __version__,
        "python_version": platform.python_version(),
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "scene": str(scene),
        **scene_metadata(scene),
        "timestep_s": float(physics.model.opt.timestep),
        "nq": int(physics.model.nq),
        "nv": int(physics.model.nv),
        "nu": int(physics.model.nu),
        "observation_spec": env.connector.observation_spec(),
        "action_spec": env.connector.action_spec(),
    }


def _new_milestones(state, score, seen):
    holders = state["holders"]
    conditions = {
        "beef_picked": holders["payload"] is not None,
        "lettuce_collected": holders["lettuce"] == "B",
        "bread_collected": holders["bread"] == "B",
        "handoff_completed": holders["payload"] == "B",
        "burger_assembled": state["assembled"],
        "burger_served": state["served"],
        "trash_collected": holders["trash"] == "A",
        "trash_disposed": state["trash_disposed"],
    }
    events = []
    for name, condition in conditions.items():
        if condition and name not in seen:
            seen.add(name)
            events.append({
                "name": name,
                "step": state["t"],
                "simulation_time_s": state["simulation_time_s"],
                "score": score,
                "positions": state["positions"],
            })
    return events


def save_rendered_episode(env, output_dir, gif_name="demo.gif"):
    frames = env.connector.frames
    if not frames:
        return 0
    output_dir = Path(output_dir)
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(output_dir / "first.png")
    images[-1].save(output_dir / "final.png")
    Image.fromarray(env.render("overview")).save(output_dir / "overview.png")
    images[0].save(
        output_dir / gif_name,
        save_all=True,
        append_images=images[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    return len(frames)


def run_episode(
    policy,
    output_dir,
    *,
    config=None,
    seed=0,
    policy_name=None,
    max_steps=None,
    record=True,
    allow_overwrite=False,
    save_frames=False,
):
    output_dir = Path(output_dir)
    result_path = output_dir / "result.json"
    trajectory_path = output_dir / "trajectory.jsonl.gz"
    if (result_path.exists() or trajectory_path.exists()) and not allow_overwrite:
        raise FileExistsError(f"{output_dir} already contains an episode; use --allow-overwrite or a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    env_config = dict(config or {})
    env_config["seed"] = int(seed)
    if save_frames:
        env_config["render"] = True
    env = OvercookedPhysicsEnv(**env_config)
    policy_name = policy_name or type(policy).__name__
    if max_steps is not None and max_steps <= 0:
        env.close()
        raise ValueError("max_steps must be positive")
    step_cap = env.connector.horizon if max_steps is None else min(max_steps, env.connector.horizon)
    timestep_s = float(env.connector._env.model.opt.timestep)
    scene_path = Path(env.config["scene_file"]).resolve()
    try:
        copy_scene_bundle(scene_path, output_dir)
        environment = _environment_metadata(env)
    except Exception:
        env.close()
        raise
    recorder = None
    started_at = _utc_now()
    wall_start = time.perf_counter()
    try:
        observation = env.reset()
        pending = {agent: None for agent in range(env.num_agents)}
        metrics = EpisodeMetrics(env.num_agents)
        metrics.previous_positions = np.array([
            env.connector._env.robot_position(agent) for agent in range(env.num_agents)
        ])
        milestones = []
        milestone_names = set()
        rewards = []
        initial_score = env.connector.episode_score()
        if record:
            recorder = TrajectoryRecorder(trajectory_path, {
                "benchmark": _benchmark_name(env),
                "episode_id": f"seed_{seed}",
                "seed": seed,
                "policy": policy_name,
                "config": env.config,
                "environment": environment,
                "policy_implementation": _policy_metadata(policy),
                "initial_observation": observation,
                "initial_state": env.state_snapshot(),
                "initial_orders": env.orders_snapshot(),
                "initial_score": initial_score,
                "initial_physics": env.physics_snapshot(),
                "rng_state": env.connector._env.rng.bit_generator.state,
            })
        done = False
        score = initial_score
        while not done and env.connector.timestep < step_cap:
            step = env.connector.timestep
            previous_observation = observation
            new_actions = {}
            policy_actions = {}
            for agent in range(env.num_agents):
                new_actions[agent] = pending[agent] is None
                if new_actions[agent]:
                    pending[agent] = policy.action(agent, observation[agent])
                policy_actions[agent] = canonical_action(pending[agent], agent) if new_actions[agent] else None
            actions = {agent: canonical_action(pending[agent], agent) for agent in range(env.num_agents)}
            observation, score, environment_done, info = env.step(pending)
            steps = env.connector.timestep
            done = environment_done or steps >= step_cap
            reward = float(info["reward"])
            rewards.append(reward)
            results = info["ground_results"]
            positions = [env.connector._env.robot_position(agent) for agent in range(env.num_agents)]
            metrics.update(actions, new_actions, results, positions)
            state = info["state"]
            state["simulation_time_s"] = steps * timestep_s
            state["score_breakdown"] = info["score_breakdown"]
            milestones.extend(_new_milestones(state, score, milestone_names))
            if recorder is not None:
                recorder.append({
                    "step": step,
                    "simulation_time_s": step * timestep_s,
                    "next_simulation_time_s": steps * timestep_s,
                    "observation": previous_observation,
                    "actions": actions,
                    "new_actions": new_actions,
                    "policy_actions": policy_actions,
                    "ground_results": results,
                    "next_observation": observation,
                    "state": state,
                    "orders": info["orders"],
                    "reward": reward,
                    "score": score,
                    "score_breakdown": info["score_breakdown"],
                    "done": done,
                    "environment_done": environment_done,
                    "terminated": info["terminated"],
                    "truncated": done and not info["terminated"],
                    "physics": env.physics_snapshot(),
                })
            for agent, result in results.items():
                if result.done:
                    pending[agent] = None

        success = env.connector.is_success()
        steps = env.connector.timestep
        termination_reason = "success" if success else "horizon" if environment_done else "max_steps"
        reward_sum = math.fsum(rewards)
        result = {
            "schema_version": SCHEMA_VERSION,
            "benchmark": _benchmark_name(env),
            "episode_id": f"seed_{seed}",
            "seed": seed,
            "policy": policy_name,
            "navigation": env.config["navigation"],
            "success": success,
            "complete": True,
            "terminated": success,
            "truncated": not success,
            "termination_reason": termination_reason,
            "final_score": score,
            "initial_score": initial_score,
            "reward_sum": reward_sum,
            "score_consistency_error": abs(reward_sum - (score - initial_score)),
            "score_breakdown": env.connector.score_breakdown(),
            "steps": steps,
            "simulation_time_s": steps * timestep_s,
            "max_steps": step_cap,
            "orders": env.orders_snapshot(),
            "milestones": milestones,
            "metrics": metrics.as_dict(),
            "scene": str(scene_path),
            "scene_file": "scene.xml",
            "config": env.config,
            "environment": environment,
            "policy_implementation": _policy_metadata(policy),
            "trajectory": {
                "path": trajectory_path.name,
                "format": "jsonl.gz",
                "transitions": steps,
            } if recorder is not None else None,
            "frames": len(env.connector.frames or []),
            "rendering": "MuJoCo EGL offscreen" if env.connector.frames is not None else "disabled",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "wall_time_s": time.perf_counter() - wall_start,
        }
        if result["score_consistency_error"] > 1e-8:
            raise AssertionError(f"Score deltas do not sum to the final score: {result['score_consistency_error']}")
        if recorder is not None:
            recorder.finish(result)
            result["trajectory"] = recorder.artifact()
        write_json(result_path, result)
        if save_frames:
            save_rendered_episode(env, output_dir)
        return result
    except Exception as error:
        if recorder is not None:
            recorder.abort(error)
        raise
    finally:
        if recorder is not None:
            recorder.close()
        env.close()


def run_benchmark(
    policy_factory,
    seeds,
    output_dir,
    *,
    config=None,
    policy_name=None,
    max_steps=None,
    allow_overwrite=False,
    save_frames=False,
):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    output_dir = Path(output_dir)
    if (output_dir / "summary.json").exists() and not allow_overwrite:
        raise FileExistsError(f"{output_dir / 'summary.json'} exists; use --allow-overwrite or a new directory")
    episodes = []
    for seed in seeds:
        policy = policy_factory(seed)
        episode = run_episode(
            policy,
            output_dir / "episodes" / f"seed_{seed}",
            config=config,
            seed=seed,
            policy_name=policy_name,
            max_steps=max_steps,
            record=True,
            allow_overwrite=allow_overwrite,
            save_frames=save_frames,
        )
        episodes.append(episode)
        print(json.dumps({
            "seed": seed,
            "success": episode["success"],
            "score": episode["final_score"],
            "steps": episode["steps"],
            "termination": episode["termination_reason"],
        }), flush=True)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": episodes[0]["benchmark"],
        "created_at": _utc_now(),
        "seeds": seeds,
        "base_config": dict(config or {}),
        "aggregate": aggregate_metrics(episodes),
        "episodes": episodes,
    }
    write_json(output_dir / "summary.json", summary)
    fields = [
        "seed", "policy", "navigation", "success", "termination_reason", "final_score",
        "serve_credit", "trash_disposal_credit", "time_penalty", "late_failure_penalty",
        "reward_sum", "steps", "simulation_time_s", "total_path_length_m", "wall_time_s",
        "trajectory_bytes", "trajectory_sha256",
    ]
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in episodes:
            row = {key: episode[key] for key in fields if key in episode}
            row.update({key: episode["score_breakdown"][key] for key in (
                "serve_credit", "trash_disposal_credit", "time_penalty", "late_failure_penalty"
            )})
            row["total_path_length_m"] = episode["metrics"]["total_path_length_m"]
            row["trajectory_bytes"] = episode["trajectory"]["bytes"]
            row["trajectory_sha256"] = episode["trajectory"]["sha256"]
            writer.writerow(row)
    return summary
