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
        self.completions = Counter()
        self.failures = Counter()
        self.failure_reasons = Counter()
        self.idle_steps = Counter()
        self.separation_sum = 0.0
        self.separation_min = float("inf")
        self.separation_max = 0.0
        self.steps = 0

    def update(self, actions, new_actions, results, positions):
        positions = np.asarray(positions, dtype=float)
        if self.previous_positions is not None:
            for agent in range(self.num_agents):
                distance = float(np.linalg.norm(positions[agent] - self.previous_positions[agent]))
                self.path_length[str(agent)] += distance
        self.previous_positions = positions.copy()
        separation = float(np.linalg.norm(positions[0] - positions[1]))
        self.separation_sum += separation
        self.separation_min = min(self.separation_min, separation)
        self.separation_max = max(self.separation_max, separation)
        self.steps += 1
        for agent in range(self.num_agents):
            key = str(agent)
            action = actions.get(agent)
            if new_actions.get(agent, False):
                self.policy_calls[key] += 1
                operator = action["operator"] if action is not None else "idle"
                self.operator_calls[f"{key}:{operator}"] += 1
            if action is None:
                self.idle_steps[key] += 1
            result = results.get(agent)
            if action is not None and result is not None and result.done:
                self.completions[f"{key}:{action['operator']}"] += 1
            if result is not None and result.failed:
                self.failures[key] += 1
                operator = action["operator"] if action is not None else "none"
                self.failure_reasons[f"{key}:{operator}: {result.status}"] += 1

    def as_dict(self):
        return {
            "num_agents": self.num_agents,
            "path_length_m": self.path_length,
            "total_path_length_m": sum(self.path_length.values()),
            "policy_calls": dict(self.policy_calls),
            "operator_calls": dict(self.operator_calls),
            "action_completions": dict(self.completions),
            "action_failures": dict(self.failures),
            "failure_reasons": dict(self.failure_reasons),
            "idle_physics_steps": dict(self.idle_steps),
            "mean_robot_separation_m": self.separation_sum / self.steps if self.steps else 0.0,
            "min_robot_separation_m": self.separation_min if self.steps else None,
            "max_robot_separation_m": self.separation_max if self.steps else None,
        }


def _statistics(values):
    values = [float(value) for value in values]
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
    }


def aggregate_metrics(episodes):
    if not episodes:
        raise ValueError("At least one episode is required")
    milestone_names = (
        "beef_picked",
        "bread_collected",
        "burger_assembled",
        "burger_served",
        "handoff_completed",
        "lettuce_collected",
        "trash_collected",
        "trash_disposed",
    )
    return {
        "episodes": len(episodes),
        "successes": sum(episode["success"] for episode in episodes),
        "success_rate": statistics.fmean(float(episode["success"]) for episode in episodes),
        "score": _statistics([episode["final_score"] for episode in episodes]),
        "task_fraction": _statistics([episode["score_breakdown"]["task_fraction"] for episode in episodes]),
        "steps": _statistics([episode["steps"] for episode in episodes]),
        "successful_episode_steps": _statistics([
            episode["steps"] for episode in episodes if episode["success"]
        ]),
        "total_path_length_m": _statistics([
            episode["metrics"]["total_path_length_m"] for episode in episodes
        ]),
        "action_failures": {
            str(agent): sum(episode["metrics"]["action_failures"].get(str(agent), 0) for episode in episodes)
            for agent in range(episodes[0]["metrics"].get("num_agents", 2))
        },
        "milestone_completion": {
            name: statistics.fmean(
                float(any(milestone["name"] == name for milestone in episode["milestones"]))
                for episode in episodes
            )
            for name in milestone_names
        },
        "environment_steps": sum(episode["steps"] for episode in episodes),
        "wall_time_s": sum(episode["wall_time_s"] for episode in episodes),
    }
