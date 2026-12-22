import argparse
import json
from pathlib import Path

import yaml

from overcooked_physics import KitchenPolicy, StayPolicy, SymbolicKitchenPolicy, run_episode


def main():
    parser = argparse.ArgumentParser(description="Record one official-Overcooked physics episode")
    parser.add_argument(
        "--config", default=str(Path(__file__).resolve().parents[1] / "config" / "overcooked_kitchen.yaml")
    )
    parser.add_argument("--layout")
    parser.add_argument("--old-dynamics", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", choices=["scripted", "symbolic", "stay"], default="scripted")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--no-trajectory", action="store_true")
    parser.add_argument("--max-steps", type=int, help="External MDP-step cap, not the environment horizon")
    parser.add_argument("--output-dir", default="results/official_demo")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.layout:
        config["layout_name"] = args.layout
        config.pop("scene_file", None)
    if args.old_dynamics:
        config.setdefault("mdp_params", {})["old_dynamics"] = True
    config["render"] = not args.no_render
    if args.policy == "stay":
        policy = StayPolicy()
    elif args.policy == "symbolic":
        policy = SymbolicKitchenPolicy()
    else:
        policy = KitchenPolicy()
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
    print(
        json.dumps(
            {
                "success": result["success"],
                "score": result["final_score"],
                "shaped_reward": result["score_breakdown"]["shaped_reward"],
                "deliveries": result["score_breakdown"]["deliveries"],
                "dropped_items": len(result["physical_failures"]),
                "mdp_steps": result["steps"],
                "physics_steps": result["physics_steps"],
                "termination": result["termination_reason"],
                "max_tracking_error_m": result["metrics"]["max_tracking_error_m"],
                "trajectory": result["trajectory"],
                "output": str(Path(args.output_dir).resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
