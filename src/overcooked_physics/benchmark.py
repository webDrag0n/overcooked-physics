import csv
from datetime import datetime, timezone
from importlib.metadata import version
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
from overcooked_physics.official import BENCHMARK_NAME, OFFICIAL_REVISION
from overcooked_physics.recording import SCHEMA_VERSION, TrajectoryRecorder, canonical_action, file_sha256, write_json
from overcooked_physics.scene_assets import copy_scene_bundle, scene_metadata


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
    scene = Path(env.config["scene_file"]).resolve()
    return {
        "package_version": __version__,
        "benchmark": BENCHMARK_NAME,
        "official_revision": OFFICIAL_REVISION,
        "official_package_version": version("overcooked_ai"),
        "python_version": platform.python_version(),
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "scene": str(scene),
        **scene_metadata(scene),
        "timestep_s": float(env._physics.model.opt.timestep),
        "nq": int(env._physics.model.nq),
        "nv": int(env._physics.model.nv),
        "nu": int(env._physics.model.nu),
        "observation_spec": env.observation_spec(),
        "action_spec": env.action_spec(),
        "rew_shaping_params": env.mdp.reward_shaping_params,
        "order_bonus": env.mdp.order_bonus,
    }


def _new_milestones(env, seen):
    events = {
        name: any(env.official.game_stats[name])
        for name in (
            "onion_pickup",
            "tomato_pickup",
            "potting_onion",
            "potting_tomato",
            "dish_pickup",
            "soup_pickup",
            "soup_delivery",
        )
    }
    soups = [obj for obj in env.state.objects.values() if obj.name == "soup"]
    events.update(
        {
            "three_ingredients": any(soup.is_full for soup in soups),
            "cooking_started": any(soup.is_cooking or soup.is_ready for soup in soups),
            "soup_ready": any(soup.is_ready for soup in soups),
        }
    )
    result = []
    for name, occurred in events.items():
        if occurred and name not in seen:
            seen.add(name)
            result.append(
                {
                    "name": name,
                    "step": env.timestep,
                    "physics_step": env.physics_steps,
                    "simulation_time_s": env.physics_steps * float(env._physics.model.opt.timestep),
                    "score": env.episode_score(),
                }
            )
    return result


def save_rendered_episode(env, output_dir, gif_name="demo.gif"):
    frames = env.frames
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
        duration=80,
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
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    env_config = dict(config or {})
    if save_frames:
        env_config["render"] = True
    env = OvercookedPhysicsEnv(**env_config)
    if hasattr(policy, "bind"):
        policy.bind(env.mdp)
    step_cap = env.horizon if max_steps is None else min(max_steps, env.horizon)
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
        metrics = EpisodeMetrics(env.num_agents)
        metrics.previous_positions = np.array([env._physics.robot_position(agent) for agent in range(env.num_agents)])
        milestones = []
        milestone_names = set()
        rewards = []
        initial_score = env.episode_score()
        if record:
            recorder = TrajectoryRecorder(
                trajectory_path,
                {
                    "benchmark": BENCHMARK_NAME,
                    "episode_id": f"seed_{seed}",
                    "seed": seed,
                    "policy": policy_name or type(policy).__name__,
                    "config": env.config,
                    "environment": environment,
                    "policy_implementation": _policy_metadata(policy),
                    "initial_observation": observation,
                    "initial_state": env.state_snapshot(),
                    "initial_orders": env.orders_snapshot(),
                    "initial_score": initial_score,
                    "initial_physics": env.physics_snapshot(),
                },
            )
        done = False
        while not done and env.timestep < step_cap:
            mdp_step = env.timestep
            physics_start = env.physics_steps
            actions = (
                policy.joint_action(observation)
                if hasattr(policy, "joint_action")
                else {agent: policy.action(agent, observation[agent]) for agent in range(env.num_agents)}
            )
            canonical_actions = {agent: canonical_action(action, agent) for agent, action in actions.items()}

            def record_physics(tick):
                metrics.update_physics([env._physics.robot_position(agent) for agent in range(env.num_agents)])
                rewards.append(float(tick["reward"]))
                if recorder is not None:
                    recorder.append(
                        {
                            "step": env.physics_steps - 1,
                            "mdp_step": tick.get("mdp_step", mdp_step),
                            "observation": tick["observation"],
                            "actions": tick["actions"],
                            "new_actions": {agent: env.physics_steps == physics_start + 1 for agent in actions},
                            "policy_actions": canonical_actions,
                            "next_observation": tick["next_observation"],
                            "state": tick["state"],
                            "orders": tick["orders"],
                            "official_info": tick["official_info"],
                            "reward": tick["reward"],
                            "shaped_reward": tick["shaped_reward"],
                            "score": tick["score"],
                            "score_breakdown": tick["score_breakdown"],
                            "done": tick["done"],
                            "environment_done": tick["environment_done"],
                            "terminated": tick["terminated"],
                            "truncated": tick["truncated"],
                            "physical_failures": tick["physical_failures"],
                            "physics": tick["physics"],
                        }
                    )

            observation, _, done, info = env.step(actions, on_physics_step=record_physics)
            metrics.update_actions(canonical_actions, info["state"])
            milestones.extend(_new_milestones(env, milestone_names))

        steps = env.timestep
        reward_sum = math.fsum(rewards)
        result = {
            "schema_version": SCHEMA_VERSION,
            "benchmark": BENCHMARK_NAME,
            "episode_id": f"seed_{seed}",
            "seed": seed,
            "policy": policy_name or type(policy).__name__,
            "success": env.is_success(),
            "complete": True,
            "terminated": bool(env.physical_failures),
            "truncated": not env.physical_failures,
            "termination_reason": "physical_drop" if env.physical_failures else "horizon" if done else "max_steps",
            "physical_failures": env.physical_failures,
            "final_score": env.episode_score(),
            "initial_score": initial_score,
            "reward_sum": reward_sum,
            "score_consistency_error": abs(reward_sum - (env.episode_score() - initial_score)),
            "score_breakdown": env.score_breakdown(),
            "steps": steps,
            "physics_steps": env.physics_steps,
            "simulation_time_s": env.physics_steps * float(env._physics.model.opt.timestep),
            "max_steps": step_cap,
            "orders": env.orders_snapshot(),
            "milestones": milestones,
            "metrics": metrics.as_dict(),
            "scene": str(scene_path),
            "scene_file": "scene.xml",
            "config": env.config,
            "environment": environment,
            "policy_implementation": _policy_metadata(policy),
            "trajectory": (
                {
                    "path": trajectory_path.name,
                    "format": "jsonl.gz",
                    "transitions": env.physics_steps,
                }
                if recorder is not None
                else None
            ),
            "frames": len(env.frames or []),
            "rendering": "MuJoCo EGL offscreen" if env.frames is not None else "disabled",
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
        print(
            json.dumps(
                {
                    "seed": seed,
                    "success": episode["success"],
                    "score": episode["final_score"],
                    "deliveries": episode["score_breakdown"]["deliveries"],
                    "dropped_items": len(episode["physical_failures"]),
                    "mdp_steps": episode["steps"],
                    "physics_steps": episode["physics_steps"],
                    "termination": episode["termination_reason"],
                }
            ),
            flush=True,
        )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "created_at": _utc_now(),
        "seeds": seeds,
        "base_config": dict(config or {}),
        "aggregate": aggregate_metrics(episodes),
        "episodes": episodes,
    }
    write_json(output_dir / "summary.json", summary)
    fields = [
        "seed",
        "policy",
        "success",
        "termination_reason",
        "final_score",
        "shaped_reward",
        "deliveries",
        "dropped_items",
        "reward_sum",
        "steps",
        "physics_steps",
        "simulation_time_s",
        "total_path_length_m",
        "max_tracking_error_m",
        "wall_time_s",
        "trajectory_bytes",
        "trajectory_sha256",
    ]
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in episodes:
            row = {key: episode[key] for key in fields if key in episode}
            row.update({key: episode["score_breakdown"][key] for key in ("shaped_reward", "deliveries")})
            row["dropped_items"] = len(episode["physical_failures"])
            row["total_path_length_m"] = episode["metrics"]["total_path_length_m"]
            row["max_tracking_error_m"] = episode["metrics"]["max_tracking_error_m"]
            row["trajectory_bytes"] = episode["trajectory"]["bytes"]
            row["trajectory_sha256"] = episode["trajectory"]["sha256"]
            writer.writerow(row)
    return summary
