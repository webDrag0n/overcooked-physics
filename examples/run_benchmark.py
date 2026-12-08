import argparse
import json
from pathlib import Path

import yaml

from overcooked_physics import KitchenPolicy, NoHandoffPolicy, run_benchmark


def main():
    parser = argparse.ArgumentParser(description="Run reproducible Overcooked-Physics benchmark episodes")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "kitchen.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--policy", choices=["full", "no_handoff"], default="full")
    parser.add_argument("--navigation", choices=["astar", "direct"], default="astar")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output-dir", default="results/benchmark/full")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config.get("scene_file"):
        scene_file = Path(config["scene_file"])
        if not scene_file.is_absolute():
            config["scene_file"] = str((config_path.parent / scene_file).resolve())
    config["randomize"] = bool(args.randomize or config.get("randomize", False))
    config["navigation"] = args.navigation
    config["render"] = args.render
    policy_class = NoHandoffPolicy if args.policy == "no_handoff" else KitchenPolicy
    summary = run_benchmark(
        lambda seed: policy_class(),
        args.seeds,
        args.output_dir,
        config=config,
        policy_name=args.policy,
        max_steps=args.max_steps,
        allow_overwrite=args.allow_overwrite,
        save_frames=args.render,
    )
    print(json.dumps({"output": str(Path(args.output_dir).resolve()), **summary["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
