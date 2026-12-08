from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from overcooked_physics.connector import Overcooked3DConnector


@dataclass(frozen=True)
class Action:
    kind: str
    args: tuple = ()

    def to_op(self, agent_idx):
        return self.kind, {"args": [agent_idx, *self.args]}

    @staticmethod
    def goto(target):
        return Action("op_goto", (target,))

    @staticmethod
    def pick(object_name):
        return Action("op_pick", (object_name,))

    @staticmethod
    def handoff():
        return Action("op_handoff")

    @staticmethod
    def place(destination):
        return Action("op_place", (destination,))

    @staticmethod
    def wait():
        return Action("op_wait")


class OvercookedPhysicsEnv:
    def __init__(self, scene_file=None, **config):
        package_root = Path(__file__).resolve().parent
        scoring = {
            "serve": 100.0,
            "trash_disposal": 50.0,
            "step_cost": 0.003,
            "late_failure": 50.0,
            **config.pop("scoring", {}),
        }
        self.config = {
            "scene_file": str(package_root / "scenes" / "kitchen_scene.xml") if scene_file is None else scene_file,
            "drive_model": "mecanum",
            "horizon": 40000,
            "speed": 0.5,
            "deadline": 30000,
            "navigation": "astar",
            "scoring": scoring,
            **config,
        }
        self.connector = Overcooked3DConnector(self.config)
        self.num_agents = self.connector.num_agents

    def reset(self):
        self.connector.reset()
        return self.observation()

    def observation(self):
        return {i: self.connector.featurize(i) for i in range(self.num_agents)}

    def physics_snapshot(self):
        data = self.connector._env.data
        return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "ctrl": data.ctrl.copy()}

    def step(self, actions: Optional[Dict[int, Optional[Action]]] = None):
        pending = {}
        for agent_idx in range(self.num_agents):
            action = (actions or {}).get(agent_idx)
            if action is None:
                pending[agent_idx] = None
            elif isinstance(action, Action):
                pending[agent_idx] = action.to_op(agent_idx)
            elif isinstance(action, tuple):
                pending[agent_idx] = action
            else:
                raise TypeError(f"Unsupported action type: {type(action)!r}")
        previous_score = self.connector.episode_score()
        results = self.connector.tick(pending)
        score = self.connector.episode_score()
        success = self.connector.is_success()
        info = {
            "orders": self.connector.orders_snapshot(),
            "state": self.connector.state_snapshot(),
            "ground_results": results,
            "reward": score - previous_score,
            "score_breakdown": self.connector.score_breakdown(),
            "terminated": success,
            "truncated": self.connector.is_done() and not success,
        }
        return self.observation(), score, self.connector.is_done(), info

    def render(self, camera="overview"):
        return self.connector._env.render(camera)

    def orders_snapshot(self):
        return self.connector.orders_snapshot()

    def state_snapshot(self):
        return self.connector.state_snapshot()

    def close(self):
        self.connector.close()
