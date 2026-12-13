from copy import deepcopy
from numbers import Integral

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import DEFAULT_ENV_PARAMS, OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

OFFICIAL_REVISION = "739950a079cdaed5a44fcc662efc40244c205d06"
BENCHMARK_NAME = "Overcooked-Physics OfficialSoup-v1"
ACTION_NAMES = {
    Direction.NORTH: "north",
    Direction.SOUTH: "south",
    Direction.EAST: "east",
    Direction.WEST: "west",
    Action.STAY: "stay",
    Action.INTERACT: "interact",
}
NAME_ACTIONS = {name: action for action, name in ACTION_NAMES.items()}


def joint_action(actions, num_agents=2):
    if isinstance(actions, dict):
        actions = [actions.get(agent, Action.STAY) for agent in range(num_agents)]
    actions = tuple(actions)
    if len(actions) != num_agents:
        raise ValueError(f"Expected {num_agents} actions, received {len(actions)}")
    normalized = []
    for action in actions:
        if action is None:
            action = Action.STAY
        elif isinstance(action, Integral):
            action = Action.INDEX_TO_ACTION[int(action)]
        if action not in Action.ALL_ACTIONS:
            raise ValueError(f"Not an official Overcooked action: {action!r}")
        normalized.append(action)
    return tuple(normalized)


class OfficialOvercookedEnv:
    """Thin adapter that leaves all game semantics to the pinned official MDP."""

    def __init__(self, layout_name="cramped_room", horizon=DEFAULT_ENV_PARAMS["horizon"], mdp_params=None):
        self.mdp = OvercookedGridworld.from_layout_name(layout_name, **deepcopy(mdp_params or {}))
        self.official = OvercookedEnv.from_mdp(self.mdp, horizon=horizon, info_level=0)
        self.num_agents = self.mdp.num_players
        self.horizon = self.official.horizon
        self.config = {
            "layout_name": layout_name,
            "horizon": self.horizon,
            "mdp_params": deepcopy(mdp_params or {}),
        }
        self._score = 0.0
        self._shaped_score = 0.0

    @property
    def state(self):
        return self.official.state

    @property
    def timestep(self):
        return self.state.timestep

    def reset(self):
        self.official.reset(regen_mdp=False)
        self._score = 0.0
        self._shaped_score = 0.0
        return self.observation()

    def observation(self):
        encoded = self.official.lossless_state_encoding_mdp(self.state)
        state = self.state.to_dict()
        return {agent: {"state": state, "lossless": encoded[agent]} for agent in range(self.num_agents)}

    def featurize_state(self, num_pots=2):
        return self.official.featurize_state_mdp(self.state, num_pots=num_pots)

    def step(self, actions):
        actions = joint_action(actions, self.num_agents)
        _, reward, done, official_info = self.official.step(actions)
        shaped_reward = float(sum(official_info["shaped_r_by_agent"]))
        self._score += reward
        self._shaped_score += shaped_reward
        info = {
            "reward": reward,
            "shaped_reward": shaped_reward,
            "official_info": official_info,
            "score_breakdown": self.score_breakdown(),
            "terminated": False,
            "truncated": done,
        }
        return self.observation(), self.episode_score(), done, info

    def episode_score(self):
        return self._score

    def score_breakdown(self):
        return {
            "sparse_reward": self._score,
            "shaped_reward": self._shaped_score,
            "deliveries": self.delivery_count(),
            "total": self._score,
        }

    def delivery_count(self):
        return sum(len(events) for events in self.official.game_stats["soup_delivery"])

    def is_success(self):
        return self.delivery_count() > 0

    def is_done(self):
        return self.official.is_done()

    def orders_snapshot(self):
        return {
            "all_orders": [recipe.to_dict() for recipe in self.state.all_orders],
            "bonus_orders": [recipe.to_dict() for recipe in self.state.bonus_orders],
            "deliveries": self.delivery_count(),
        }

    def state_snapshot(self):
        return {
            "t": self.timestep,
            "positions": {str(i): list(player.position) for i, player in enumerate(self.state.players)},
            "mdp_state": self.state.to_dict(),
            "orders": self.orders_snapshot(),
            "score": self.episode_score(),
        }

    def observation_spec(self):
        return {
            "lossless_shape": list(self.mdp.get_lossless_state_encoding_shape()),
            "state": "official OvercookedState.to_dict()",
            "featurize_state": "call env.featurize_state() for the official player-centric vectors",
        }

    def action_spec(self):
        return {"type": "official_joint_action", "actions": list(ACTION_NAMES.values()), "horizon": self.horizon}

    def render_ascii(self):
        return str(self.official)

    def close(self):
        pass
