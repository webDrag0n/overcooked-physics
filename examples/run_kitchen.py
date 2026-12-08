import argparse
import json
from pathlib import Path

import yaml

from overcooked_physics import KitchenPolicy, NoHandoffPolicy, run_episode


def main():
    parser = argparse.ArgumentParser(description="Run and record one Overcooked-Physics kitchen episode")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "kitchen.yaml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--policy", choices=["full", "no_handoff"], default="full")
    parser.add_argument("--direct-nav", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--no-trajectory", action="store_true", help="Disable recording for a quick debugging run")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", default="results/overcooked_physics/full")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config.get("scene_file"):
        scene_file = Path(config["scene_file"])
        if not scene_file.is_absolute():
            config["scene_file"] = str((config_path.parent / scene_file).resolve())
    config["seed"] = args.seed
    config["randomize"] = bool(args.randomize or config.get("randomize", False))
    config["navigation"] = "direct" if args.direct_nav else config["navigation"]
    config["render"] = not args.no_render
    policy = NoHandoffPolicy() if args.policy == "no_handoff" else KitchenPolicy()
    result = run_episode(
        policy,
        args.output_dir,
        config=config,
        seed=args.seed,
        policy_name=args.policy,
        max_steps=args.max_steps,
        record=not args.no_trajectory,
        allow_overwrite=args.allow_overwrite,
        save_frames=not args.no_render,
    )
    print(json.dumps({
        "success": result["success"],
        "score": result["final_score"],
        "reward_sum": result["reward_sum"],
        "steps": result["steps"],
        "termination": result["termination_reason"],
        "orders": result["orders"],
        "trajectory": result["trajectory"],
        "output": str(Path(args.output_dir).resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
