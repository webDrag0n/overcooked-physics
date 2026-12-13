import argparse
import json
from pathlib import Path

import yaml

from overcooked_physics import KitchenPolicy, StayPolicy, run_benchmark


def main():
    parser = argparse.ArgumentParser(description="Run official-Overcooked physics benchmark episodes")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "kitchen.yaml"))
    parser.add_argument("--layout")
    parser.add_argument("--old-dynamics", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--policy", choices=["scripted", "stay"], default="scripted")
    parser.add_argument("--max-steps", type=int, help="External MDP-step cap, not the environment horizon")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output-dir", default="results/benchmark/scripted")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.layout:
        config["layout_name"] = args.layout
        config.pop("scene_file", None)
    if args.old_dynamics:
        config.setdefault("mdp_params", {})["old_dynamics"] = True
    if args.render:
        config["render"] = True
    policy_class = StayPolicy if args.policy == "stay" else KitchenPolicy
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
