import argparse
import json
from pathlib import Path

from overcooked_physics import replay_trajectory
from overcooked_physics.recording import write_json


def main():
    parser = argparse.ArgumentParser(description="Validate or render a recorded Overcooked-Physics trajectory")
    parser.add_argument("trajectory", help="Path to trajectory.jsonl.gz")
    parser.add_argument("--scene-file", default=None, help="Optional replacement MJCF; its SHA-256 must match")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--max-steps", type=int, default=None, help="Validate only this prefix of the trajectory")
    parser.add_argument("--output-dir", default=None, help="Optional directory for replay.gif and validation.json")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    report = replay_trajectory(
        args.trajectory,
        scene_file=args.scene_file,
        tolerance=args.tolerance,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )
    if args.output_dir is not None:
        write_json(Path(args.output_dir) / "validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
