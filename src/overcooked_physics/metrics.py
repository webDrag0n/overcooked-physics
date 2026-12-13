from collections import Counter
import statistics

import numpy as np


class EpisodeMetrics:
    def __init__(self, num_agents):
        self.num_agents = num_agents
        self.previous_positions = None
        self.path_length = {str(agent): 0.0 for agent in range(num_agents)}
        self.policy_calls = Counter()
        self.operator_calls = Counter()
        self.idle_steps = Counter()
        self.separation_sum = 0.0
        self.separation_min = float("inf")
        self.separation_max = 0.0
        self.physics_steps = 0
        self.max_tracking_error = 0.0
        self.tracking_failures = Counter()

    def update_physics(self, positions):
        positions = np.asarray(positions, dtype=float)
        if self.previous_positions is not None:
            for agent in range(self.num_agents):
                self.path_length[str(agent)] += float(np.linalg.norm(positions[agent] - self.previous_positions[agent]))
        self.previous_positions = positions.copy()
        separation = float(np.linalg.norm(positions[0] - positions[1]))
        self.separation_sum += separation
        self.separation_min = min(self.separation_min, separation)
        self.separation_max = max(self.separation_max, separation)
        self.physics_steps += 1

    def update_actions(self, actions, state):
        for agent in range(self.num_agents):
            name = actions[agent]["operator"]
            self.policy_calls[str(agent)] += 1
            self.operator_calls[f"{agent}:{name}"] += 1
            if name == "stay":
                self.idle_steps[str(agent)] += 1
            error = state["tracking_error_m"][str(agent)]
            self.max_tracking_error = max(self.max_tracking_error, error)
            if error > 0.10:
                self.tracking_failures[str(agent)] += 1

    def as_dict(self):
        return {
            "num_agents": self.num_agents,
            "path_length_m": self.path_length,
            "total_path_length_m": sum(self.path_length.values()),
            "policy_calls": dict(self.policy_calls),
            "operator_calls": dict(self.operator_calls),
            "idle_mdp_steps": dict(self.idle_steps),
            "physics_steps": self.physics_steps,
            "max_tracking_error_m": self.max_tracking_error,
            "tracking_errors_over_0_1m": dict(self.tracking_failures),
            "mean_robot_separation_m": self.separation_sum / self.physics_steps if self.physics_steps else 0.0,
            "min_robot_separation_m": self.separation_min if self.physics_steps else None,
            "max_robot_separation_m": self.separation_max if self.physics_steps else 0.0,
        }


def _statistics(values):
    values = [float(value) for value in values]
    return (
        None
        if not values
        else {
            "mean": statistics.fmean(values),
            "std": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
            "median": statistics.median(values),
        }
    )


def aggregate_metrics(episodes):
    if not episodes:
        raise ValueError("At least one episode is required")
    milestone_names = sorted({milestone["name"] for episode in episodes for milestone in episode["milestones"]})
    return {
        "episodes": len(episodes),
        "successes": sum(episode["success"] for episode in episodes),
        "success_rate": statistics.fmean(float(episode["success"]) for episode in episodes),
        "score": _statistics([episode["final_score"] for episode in episodes]),
        "shaped_reward": _statistics([episode["score_breakdown"]["shaped_reward"] for episode in episodes]),
        "deliveries": _statistics([episode["score_breakdown"]["deliveries"] for episode in episodes]),
        "steps": _statistics([episode["steps"] for episode in episodes]),
        "physics_steps": _statistics([episode["physics_steps"] for episode in episodes]),
        "successful_episode_steps": _statistics([episode["steps"] for episode in episodes if episode["success"]]),
        "total_path_length_m": _statistics([episode["metrics"]["total_path_length_m"] for episode in episodes]),
        "max_tracking_error_m": max(episode["metrics"]["max_tracking_error_m"] for episode in episodes),
        "milestone_completion": {
            name: statistics.fmean(float(any(m["name"] == name for m in episode["milestones"])) for episode in episodes)
            for name in milestone_names
        },
        "physical_failure_episodes": sum(bool(episode["physical_failures"]) for episode in episodes),
        "dropped_items": sum(len(episode["physical_failures"]) for episode in episodes),
        "environment_steps": sum(episode["steps"] for episode in episodes),
        "physics_steps_total": sum(episode["physics_steps"] for episode in episodes),
        "wall_time_s": sum(episode["wall_time_s"] for episode in episodes),
    }
