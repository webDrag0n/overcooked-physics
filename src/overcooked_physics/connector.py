import numpy as np
from overcooked_physics import state as pyhop

from overcooked_physics.api_types import GroundResult
from overcooked_physics.navigation import GridNavigator
from overcooked_physics.base import Transport3DConnector


class Overcooked3DConnector(Transport3DConnector):
    name = "overcooked3d"

    def __init__(self, env_conf, display=False):
        self.holders = {"payload": None, "lettuce": None, "bread": None, "trash": None, "burger": None}
        self.assembled = False
        self.served = False
        self.trash_disposed = False
        super().__init__(env_conf, display)

    def reset(self):
        result = super().reset()
        station_bodies = {
            "beef": "beef_station",
            "lettuce": "lettuce_station",
            "bread": "bread_station",
            "handover": "handover_station",
            "assembly": "assembly_station",
            "serve": "serve_station",
            "trash": "trash_source",
            "trash_bin": "trash_bin",
        }
        self.stations = {
            name: np.array(self._env.model.body(body_name).pos[:2], copy=True)
            for name, body_name in station_bodies.items()
        }
        self.holders = {"payload": None, "lettuce": None, "bread": None, "trash": None, "burger": None}
        self.assembled = False
        self.served = False
        self.trash_disposed = False
        self.active_target = [None, None]
        self.paths = [None, None]
        self.path_indices = [0, 0]
        obstacle_geoms = [f"{body_name}_base" for body_name in (
            "beef_station", "lettuce_station", "bread_station",
            "assembly_station", "serve_station", "trash_bin",
        )]
        obstacle_geoms.extend(
            self._env.model.geom(index).name
            for index in range(self._env.model.ngeom)
            if (self._env.model.geom(index).name or "").startswith("nav_")
        )
        obstacles = []
        for geom_name in obstacle_geoms:
            center = self._env.data.geom(geom_name).xpos
            size = self._env.model.geom(geom_name).size
            obstacles.append((center[0], center[1], size[0], size[1]))
        self.navigator = GridNavigator(
            obstacles,
            clearance=float(self.cfg.get("navigation_clearance", 0.32)),
        )
        self._env.model.geom("burger_geom").rgba = np.array([0.75, 0.35, 0.08, 0.04])
        return result

    def _held_items(self, agent_idx):
        label = self._label(agent_idx)
        return sorted(name for name, holder in self.holders.items() if holder == label)

    def _target_position(self, agent_idx, target):
        position = np.array(self.stations[target], copy=True)
        offsets = {
            "beef": (0.0, -0.65),
            "lettuce": (0.0, -0.65),
            "bread": (0.0, -0.65),
            "assembly": (-0.75, 0.0),
            "serve": (0.75, 0.0),
            "trash_bin": (-0.75, 0.0),
        }
        if target in offsets:
            position += offsets[target]
        elif target == "handover":
            offset = float(self.cfg.get("handover_offset", 0.28))
            position[1] += -offset if agent_idx == 0 else offset
        return position

    def _goto(self, agent_idx, target):
        if self.cfg.get("navigation", "astar") == "direct":
            current = self._env.robot_position(agent_idx)
            destination = self._target_position(agent_idx, target)
            delta = destination - current
            distance = float(np.linalg.norm(delta))
            if distance <= 0.20:
                self._env.set_controls(agent_idx, 0, 0, 0)
                return GroundResult(done=True, status="Succeeded", env_action={"target": target, "stop": True})
            velocity = delta / max(distance, 1e-8) * min(self.speed, distance * 2.5)
            self._env.set_controls(agent_idx, velocity[0], velocity[1], 0.0)
            return GroundResult(done=False, status=f"Working, direct to {target} ({distance:.2f}m)",
                                env_action={"target": target, "vx": float(velocity[0]), "vy": float(velocity[1]), "w": 0.0})
        if self.active_target[agent_idx] != target:
            self.active_target[agent_idx] = target
            current = self._env.robot_position(agent_idx)
            self.paths[agent_idx] = self.navigator.plan(current, self._target_position(agent_idx, target))
            self.path_indices[agent_idx] = 0
        path = self.paths[agent_idx]
        index = self.path_indices[agent_idx]
        if index >= len(path):
            self._env.set_controls(agent_idx, 0, 0, 0)
            return GroundResult(done=True, status="Succeeded", env_action={"target": target, "stop": True})
        current = self._env.robot_position(agent_idx)
        waypoint = path[index]
        delta = waypoint - current
        distance = float(np.linalg.norm(delta))
        if distance <= 0.20:
            self.path_indices[agent_idx] += 1
            if self.path_indices[agent_idx] >= len(path):
                self._env.set_controls(agent_idx, 0, 0, 0)
                return GroundResult(done=True, status="Succeeded", env_action={"target": target, "stop": True})
            waypoint = path[self.path_indices[agent_idx]]
            delta = waypoint - current
            distance = float(np.linalg.norm(delta))
        velocity = delta / max(distance, 1e-8) * min(self.speed, distance * 2.5)
        self._env.set_controls(agent_idx, velocity[0], velocity[1], 0.0)
        return GroundResult(
            done=False,
            status=f"Working, moving to {target} ({distance:.2f}m)",
            env_action={"target": target, "via": waypoint.tolist(),
                        "vx": float(velocity[0]), "vy": float(velocity[1]), "w": 0.0},
        )

    def _pick(self, agent_idx, object_name):
        if object_name not in self.holders or object_name == "burger":
            return GroundResult(done=True, status=f"Failed, cannot pick {object_name}")
        if self.holders[object_name] is not None:
            return GroundResult(done=True, status=f"Failed, {object_name} already held")
        if self._distance(agent_idx, self._env.object_position(object_name)[:2]) > float(self.cfg.get("pickup_range", 0.85)):
            return GroundResult(done=True, status=f"Failed, {object_name} out of pickup range")
        self.holders[object_name] = self._label(agent_idx)
        return GroundResult(done=True, status="Succeeded", env_action={"pick": object_name})

    def _placement_position(self, destination, object_name, default_height):
        x, y = self.stations[destination]
        if not self.cfg.get("auto_surface_height", False):
            return np.array([x, y, default_height])
        body_name = {
            "assembly": "assembly_station",
            "serve": "serve_station",
            "trash_bin": "trash_bin",
        }[destination]
        base_name = f"{body_name}_base"
        surface = self._env.data.geom(base_name).xpos[2] + self._env.model.geom(base_name).size[2]
        object_height = self._env.model.geom(f"{object_name}_geom").size[2]
        return np.array([x, y, surface + object_height + 0.02])

    def _place(self, agent_idx, destination):
        if destination == "assembly":
            if any(self.holders[name] != "B" for name in ("payload", "lettuce", "bread")):
                return GroundResult(done=True, status="Failed, burger requires payload+lettuce+bread held by B")
            if self._distance(agent_idx, self._target_position(agent_idx, "assembly")) > 0.80:
                return GroundResult(done=True, status="Failed, assembly station out of range")
            for name in ("payload", "lettuce", "bread"):
                self.holders[name] = None
            self.holders["burger"] = "B"
            self.assembled = True
            self._env.model.geom("burger_geom").rgba = np.array([0.75, 0.35, 0.08, 1.0])
            self._env.set_object_pose("burger", self._placement_position(destination, "burger", 0.18))
            return GroundResult(done=True, status="Succeeded", env_action={"assemble": "BeefBurger"})
        if destination == "serve":
            if self.holders["burger"] != "B":
                return GroundResult(done=True, status="Failed, B is not holding an assembled burger")
            if self._distance(agent_idx, self._target_position(agent_idx, "serve")) > 0.80:
                return GroundResult(done=True, status="Failed, serve station out of range")
            self.holders["burger"] = None
            self.served = True
            self._env.set_object_pose("burger", self._placement_position(destination, "burger", 0.18))
            return GroundResult(done=True, status="Succeeded", env_action={"serve": "BeefBurger"})
        if destination == "trash_bin":
            if self.holders["trash"] != "A":
                return GroundResult(done=True, status="Failed, A is not holding trash")
            if self._distance(agent_idx, self._target_position(agent_idx, "trash_bin")) > 0.80:
                return GroundResult(done=True, status="Failed, trash_bin out of range")
            self.holders["trash"] = None
            self.trash_disposed = True
            self._env.set_object_pose("trash", self._placement_position(destination, "trash", 0.16))
            return GroundResult(done=True, status="Succeeded", env_action={"place": "trash"})
        return GroundResult(done=True, status=f"Failed, unknown destination {destination}")

    def tick(self, pending_ops):
        results = super().tick(pending_ops)
        for object_name, holder in self.holders.items():
            if holder is not None:
                agent_idx = 0 if holder == "A" else 1
                x, y = self._env.robot_position(agent_idx)
                self._env.set_object_pose(object_name, np.array([x, y, 0.36]))
        return results

    def score_breakdown(self):
        scoring = self.cfg.get("scoring", {})
        serve_credit = float(scoring.get("serve", 100.0)) if self.served else 0.0
        trash_credit = float(scoring.get("trash_disposal", 50.0)) if self.trash_disposed else 0.0
        time_penalty = float(scoring.get("step_cost", 0.003)) * self._t
        late_failure_penalty = (
            float(scoring.get("late_failure", 50.0))
            if self._t > int(self.cfg.get("deadline", 30000)) and not self.is_success()
            else 0.0
        )
        task_credit = serve_credit + trash_credit
        maximum_task_credit = float(scoring.get("serve", 100.0)) + float(scoring.get("trash_disposal", 50.0))
        return {
            "serve_credit": serve_credit,
            "trash_disposal_credit": trash_credit,
            "task_credit": task_credit,
            "maximum_task_credit": maximum_task_credit,
            "task_fraction": task_credit / maximum_task_credit if maximum_task_credit else 0.0,
            "time_penalty": time_penalty,
            "late_failure_penalty": late_failure_penalty,
            "total": task_credit - time_penalty - late_failure_penalty,
        }

    def episode_score(self):
        return self.score_breakdown()["total"]

    def is_success(self):
        return self.served and self.trash_disposed

    def is_done(self):
        return self.is_success() or self._t >= self.horizon

    def featurize(self, agent_idx):
        state = pyhop.State(f"overcooked3d_agent_{agent_idx}")
        state.agent = agent_idx
        state.position = self._env.robot_position(agent_idx).tolist()
        state.held_items = self._held_items(agent_idx)
        state.partner_held_items = self._held_items(1 - agent_idx)
        state.payload_holder = self.holders["payload"]
        state.trash_holder = self.holders["trash"]
        state.burger_holder = self.holders["burger"]
        state.burger_assembled = self.assembled
        state.served = self.served
        state.trash_disposed = self.trash_disposed
        state.at_beef = self._at(agent_idx, "beef", tolerance=0.75)
        state.at_lettuce = self._at(agent_idx, "lettuce", tolerance=0.75)
        state.at_bread = self._at(agent_idx, "bread", tolerance=0.75)
        state.at_handover = self._at(agent_idx, "handover", tolerance=0.35)
        state.partner_at_handover = self._at(1 - agent_idx, "handover", tolerance=0.35)
        state.at_assembly = self._at(agent_idx, "assembly", tolerance=0.80)
        state.at_serve = self._at(agent_idx, "serve", tolerance=0.80)
        state.at_trash = self._at(agent_idx, "trash", tolerance=float(self.cfg.get("trash_tolerance", 0.75)))
        state.at_trash_bin = self._at(agent_idx, "trash_bin", tolerance=0.80)
        state.signature = (
            tuple(np.round(self._env.robot_position(agent_idx), 2)),
            tuple(state.held_items),
            self.assembled,
            self.served,
            self.trash_disposed,
        )
        return state

    def orders_snapshot(self):
        return [
            {"name": "BeefBurger", "assembled": self.assembled, "served": self.served,
             "ingredients": {name: self.holders[name] for name in ("payload", "lettuce", "bread")}},
            {"name": "trash", "holder": self.holders["trash"], "placed": self.trash_disposed,
             "destination": "trash_bin"},
        ]

    def state_snapshot(self, agent_idx=0):
        return {
            "t": self._t,
            "positions": {self._label(i): self._env.robot_position(i).round(4).tolist() for i in range(2)},
            "holders": dict(self.holders),
            "assembled": self.assembled,
            "served": self.served,
            "trash_disposed": self.trash_disposed,
            "score": self.episode_score(),
        }

    def observation_spec(self):
        return {"type": "structured_json", "agents": 2,
                "fields": ["position", "held_items", "partner_held_items", "burger_assembled", "served"]}

    def action_spec(self):
        return {"type": "mid_level_ops", "operators": self.allowed_operators(),
                "low_level": "mecanum force/torque control with A* navigation"}

    def allowed_operators(self):
        return ["op_goto", "op_pick", "op_handoff", "op_place", "op_wait"]

    def env_legend(self):
        return (
            "3D Overcooked-like kitchen with two mecanum robots. BeefBurger requires payload+lettuce+bread held by B. "
            "A supplies payload to B at handover; B assembles and serves it. A disposes trash. "
            "A* navigation avoids station geometry; mecanum chassis are driven by force/torque dynamics."
        )
