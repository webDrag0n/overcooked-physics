import argparse
from collections import Counter
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import SoupState
from PIL import Image

from overcooked_physics import OvercookedPhysicsEnv


FRAME_STRIDE = 20
FRAME_DURATION_MS = 40


class ClipRecorder:
    def __init__(self, env, agent, *, distance, side):
        self.env = env
        self.kitchen = env._physics
        self.agent = agent
        self.distance = distance
        self.side = side
        self.frames = []
        self.expressions = []
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = distance
        self.camera.elevation = -18
        self.camera.lookat[:] = 0
        self.azimuth = None
        self.view_initialized = False

    def reset_view(self, *, distance, side):
        self.distance = distance
        self.side = side
        self.camera.distance = distance
        self.azimuth = None
        self.view_initialized = False

    def capture(self):
        label = "A" if self.agent == 0 else "B"
        body = self.kitchen.data.body(f"robot_{label}")
        forward = body.xmat.reshape(3, 3)[:, 0]
        yaw = math.atan2(forward[1], forward[0])
        azimuth = math.degrees(yaw) + 180 + self.side
        if self.azimuth is None:
            self.azimuth = azimuth
        else:
            error = (azimuth - self.azimuth + 180) % 360 - 180
            self.azimuth += 0.22 * error
        self.camera.azimuth = self.azimuth

        focus = body.xpos + [0, 0, 0.68]
        task = self.kitchen.manipulation.robots[self.agent]["active"]
        if task is not None and not task.get("serve"):
            target = np.asarray(task["world_position"], dtype=float)
            target[2] = np.clip(target[2], 0.72, 0.96)
            focus = 0.72 * focus + 0.28 * target
        if not self.view_initialized:
            self.camera.lookat[:] = focus
            self.view_initialized = True
        else:
            self.camera.lookat[:] = 0.72 * self.camera.lookat + 0.28 * focus
        self.kitchen.renderer.update_scene(self.kitchen.data, camera=self.camera)
        self.frames.append(np.array(self.kitchen.renderer.render(), copy=True))
        self.expressions.append(self.kitchen.expressions.expression(self.agent))

    def sample(self, _tick):
        if self.env.physics_steps % FRAME_STRIDE == 0:
            self.capture()

    def save(self, path):
        if not self.frames:
            raise RuntimeError("No frames were recorded")
        images = [Image.fromarray(frame) for frame in self.frames]
        images[0].save(
            path,
            save_all=True,
            append_images=images[1:],
            duration=FRAME_DURATION_MS,
            loop=0,
            quality=84,
            method=4,
        )
        return {
            "clip": path.name,
            "frames": len(images),
            "duration_s": len(images) * FRAME_DURATION_MS / 1000,
            "expressions": dict(Counter(self.expressions)),
            "path": str(path.resolve()),
        }


def make_env():
    env = OvercookedPhysicsEnv(
        layout_name="cramped_room",
        render=True,
        render_width=800,
        render_height=468,
        frame_every=1000000,
    )
    env.reset()
    return env


def act(env, agent, action, recorder=None):
    actions = ["stay", "stay"]
    actions[agent] = action
    _, _, done, info = env.step(tuple(actions), on_physics_step=None if recorder is None else recorder.sample)
    result = info["skill_results"][agent]
    if not result["success"]:
        raise RuntimeError(f"Robot {agent} failed to {action}: {result}")
    if done and action != "interact":
        raise RuntimeError(f"Episode ended during {action}: {info['physical_failures']}")
    return info


def hold(env, agent, recorder, ticks=250):
    previous = env.config["min_physics_steps_per_action"]
    env.config["min_physics_steps_per_action"] = ticks
    try:
        act(env, agent, "stay", recorder)
    finally:
        env.config["min_physics_steps_per_action"] = previous


def record_pickup(path):
    env = make_env()
    try:
        recorder = ClipRecorder(env, 1, distance=1.30, side=38)
        recorder.capture()
        act(env, 1, "east", recorder)
        act(env, 1, "interact", recorder)
        hold(env, 1, recorder)
        if env.observation()[1]["physical_held"] != "onion":
            raise RuntimeError("The pickup clip did not finish with an onion in robot B's hand")
        return recorder.save(path)
    finally:
        env.close()


def record_service(path):
    env = make_env()
    try:
        pot = env.mdp.get_pot_locations()[0]
        soup = SoupState.get_soup(pot, num_onions=3)
        soup.auto_finish()
        env.state.add_object(soup)
        env._physics.sync_state(env.state)
        for action in ("south", "interact", "north", "east", "north"):
            act(env, 0, action)

        recorder = ClipRecorder(env, 0, distance=1.48, side=-38)
        recorder.capture()
        act(env, 0, "interact", recorder)
        if env.observation()[0]["physical_held"] != "soup":
            raise RuntimeError("The service clip did not finish ladling soup into the dish")

        for action in ("south", "east", "south"):
            act(env, 0, action)
        recorder.reset_view(distance=1.55, side=38)
        recorder.capture()
        act(env, 0, "interact", recorder)
        hold(env, 0, recorder, ticks=300)
        if env.episode_score() != 20:
            raise RuntimeError(f"The service clip did not complete delivery: score={env.episode_score()}")
        return recorder.save(path)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Record the README robot task clips with animated face screens")
    parser.add_argument("--clip", choices=("all", "pickup", "service"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs/images")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recordings = []
    if args.clip in ("all", "pickup"):
        recordings.append(record_pickup(args.output_dir / "controlled_pickup.webp"))
    if args.clip in ("all", "service"):
        recordings.append(record_service(args.output_dir / "ladle_service.webp"))
    print(json.dumps(recordings, indent=2))


if __name__ == "__main__":
    main()
