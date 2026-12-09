import numpy as np
from overcooked_physics import state as pyhop

from overcooked_physics.api_types import GroundResult
from overcooked_physics.navigation import GridNavigator
from overcooked_physics.base import Transport3DConnector


class Overcooked3DConnector(Transport3DConnector):
    name = "overcooked3d"

    def __init__(self, env_conf, display=False):
        self.holders = {"payload": None, "lettuce": None, "bread": None, "plate": None, "trash": None, "burger": None}
        self.assembled = False
        self.served = False
        self.trash_disposed = False
        self.pot_contents = set()
        self.assembly_contents = set()
        self.cooking = False
        self.cook_steps = 0
        self.cook_duration = max(1, int(env_conf.get("cook_duration", 1200)))
        self.pot_burger = False
        self.pot_patty = False
        self.plated = False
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
        if self.cfg.get("plate_required", False):
            station_bodies["plate"] = "plate_station"
        self.stations = {
            name: np.array(self._env.model.body(body_name).pos[:2], copy=True)
            for name, body_name in station_bodies.items()
        }
        self.holders = {"payload": None, "lettuce": None, "bread": None, "plate": None, "trash": None, "burger": None}
        self.assembled = False
        self.served = False
        self.trash_disposed = False
        self.pot_contents = set()
        self.assembly_contents = set()
        self.cooking = False
        self.cook_steps = 0
        self.cook_duration = max(1, int(self.cfg.get("cook_duration", 1200)))
        self.pot_burger = False
        self.pot_patty = False
        self.plated = False
        if not hasattr(self, "_ingredient_rgba"):
            self._ingredient_rgba = {
                name: np.array(self._env.model.geom(f"{name}_geom").rgba, copy=True)
                for name in ("payload", "lettuce", "bread", "plate")
            }
        for name, rgba in self._ingredient_rgba.items():
            self._env.model.geom(f"{name}_geom").rgba = np.array(rgba, copy=True)
        self.active_target = [None, None]
        self.paths = [None, None]
        self.path_indices = [0, 0]
        obstacle_geoms = [f"{body_name}_base" for body_name in (
            "beef_station", "lettuce_station", "bread_station",
            "assembly_station", "serve_station", "trash_bin",
        )]
        if self.cfg.get("plate_required", False):
            obstacle_geoms.append("plate_station_base")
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
        self._refresh_pot_visuals()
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
        if object_name not in self.holders:
            return GroundResult(done=True, status=f"Failed, cannot pick {object_name}")
        label = self._label(agent_idx)
        if self.cfg.get("plate_required", False) and object_name != "burger":
            if any(holder == label for holder in self.holders.values()):
                return GroundResult(done=True, status="Failed, hands full; place the current item before picking another")
        if object_name == "plate":
            if not self.cfg.get("plate_required", False):
                return GroundResult(done=True, status="Failed, plate is not enabled in this scene")
            if self._distance(agent_idx, self._env.object_position("plate")[:2]) > float(self.cfg.get("pickup_range", 0.85)):
                return GroundResult(done=True, status="Failed, plate out of pickup range")
            self.holders["plate"] = label
            return GroundResult(done=True, status="Succeeded", env_action={"pick": "plate"})
        if object_name == "burger":
            if not self.cfg.get("cooking_enabled", False):
                return GroundResult(done=True, status="Failed, cannot pick burger")
            recipe_mode = self.cfg.get("recipe_mode", "pot_recipe")
            ready = self.pot_patty if recipe_mode == "beef_burger" else self.pot_burger
            if not ready:
                return GroundResult(done=True, status="Failed, cooked patty is not ready" if recipe_mode == "beef_burger" else "Failed, burger is not cooked yet")
            if self.cfg.get("plate_required", False):
                if self.holders["plate"] != label:
                    return GroundResult(done=True, status="Failed, plate required to assemble burger")
                if not {"lettuce", "bread"}.issubset(self.assembly_contents):
                    return GroundResult(done=True, status="Failed, place lettuce and bread on the assembly counter first")
            if self._distance(agent_idx, self._env.object_position("burger")[:2]) > float(self.cfg.get("pickup_range", 0.85)):
                return GroundResult(done=True, status="Failed, cooked burger out of pickup range")
            if recipe_mode == "beef_burger":
                if not self.cfg.get("plate_required", False):
                    if self.holders["lettuce"] != label or self.holders["bread"] != label:
                        return GroundResult(done=True, status="Failed, cooked patty requires lettuce and bread for assembly")
                self.pot_patty = False
                self.holders["lettuce"] = None
                self.holders["bread"] = None
                self.holders["plate"] = None
                self.assembly_contents.clear()
                for name in ("lettuce", "bread", "plate"):
                    rgba = np.array(self._ingredient_rgba[name], copy=True)
                    rgba[3] = 0.04
                    self._env.model.geom(f"{name}_geom").rgba = rgba
                self.assembled = True
                self.plated = self.cfg.get("plate_required", False)
            else:
                self.pot_burger = False
            self.pot_patty = False
            self.cook_steps = 0
            self.holders["burger"] = label
            self._refresh_pot_visuals()
            return GroundResult(done=True, status="Succeeded", env_action={
                "pick": "burger",
                "from": "pot",
                "assembled_with": ["lettuce", "bread"] if recipe_mode == "beef_burger" else [],
                "plate": "plate" if self.cfg.get("plate_required", False) else None,
            })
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

    def _pot_content_position(self, object_name):
        position = self._placement_position("assembly", object_name, 0.18)
        offsets = {"payload": (-0.07, -0.05), "lettuce": (0.07, -0.04), "bread": (0.0, 0.07)}
        offset_x, offset_y = offsets[object_name]
        position[0] += offset_x
        position[1] += offset_y
        position[2] += 0.03
        return position

    def _counter_content_position(self, object_name):
        position = self._placement_position("assembly", object_name, 0.18)
        offset_x, offset_y = {"lettuce": (0.06, -0.12), "bread": (0.06, 0.12)}[object_name]
        position[0] += offset_x
        position[1] += offset_y
        position[2] += 0.03
        return position

    def _place_on_counter(self, agent_idx, object_name):
        if self.assembled:
            return GroundResult(done=True, status="Failed, burger is already assembled")
        if object_name in self.assembly_contents:
            return GroundResult(done=True, status=f"Failed, {object_name} is already on the assembly counter")
        label = self._label(agent_idx)
        if self._distance(agent_idx, self._target_position(agent_idx, "assembly")) > 0.80:
            return GroundResult(done=True, status="Failed, assembly counter out of placement range")
        self.holders[object_name] = None
        self.assembly_contents.add(object_name)
        self._env.set_object_pose(object_name, self._counter_content_position(object_name))
        return GroundResult(done=True, status="Succeeded", env_action={
            "counter_add": object_name,
            "assembly_contents": sorted(self.assembly_contents),
        })

    def _place_in_pot(self, agent_idx):
        label = self._label(agent_idx)
        recipe_mode = self.cfg.get("recipe_mode", "pot_recipe")
        object_name = next(
            (name for name in ("payload", "lettuce", "bread") if self.holders[name] == label),
            None,
        )
        if object_name is None:
            return GroundResult(done=True, status="Failed, not holding an ingredient for the pot")
        if recipe_mode == "beef_burger" and object_name in ("lettuce", "bread"):
            return self._place_on_counter(agent_idx, object_name)
        if recipe_mode == "beef_burger" and object_name != "payload":
            return GroundResult(done=True, status="Failed, pot only cooks beef; assemble lettuce and bread with the cooked patty")
        if self.cooking:
            return GroundResult(done=True, status="Failed, pot is already cooking")
        if self.pot_burger or self.pot_patty:
            return GroundResult(done=True, status="Failed, cooked patty is waiting in the pot")
        if object_name in self.pot_contents:
            return GroundResult(done=True, status=f"Failed, {object_name} is already in the pot")
        if self._distance(agent_idx, self._target_position(agent_idx, "assembly")) > 0.80:
            return GroundResult(done=True, status="Failed, pot out of placement range")
        self.holders[object_name] = None
        self.pot_contents.add(object_name)
        self._env.set_object_pose(object_name, self._pot_content_position(object_name))
        required_count = 1 if recipe_mode == "beef_burger" else 3
        if len(self.pot_contents) == required_count:
            self.cooking = True
            self.cook_steps = 0
        self._refresh_pot_visuals()
        return GroundResult(done=True, status="Succeeded", env_action={
            "pot_add": object_name,
            "pot_contents": sorted(self.pot_contents),
            "cooking": self.cooking,
        })

    def _refresh_pot_visuals(self):
        if not self.cfg.get("cooking_enabled", False):
            return
        ready = self.pot_burger or self.pot_patty
        progress = self.cook_steps / self.cook_duration if self.cooking or ready else 0.0
        progress = min(1.0, max(0.0, progress))
        fill = self._env.model.geom("cook_progress_fill")
        fill.size[0] = max(0.001, 0.20 * progress)
        fill.pos[0] = -0.20 + 0.20 * progress
        fill.rgba = np.array([0.20, 0.80, 0.30, 1.0]) if ready else np.array([0.95, 0.55, 0.10, 1.0])
        self._env.model.geom("stove_pot").rgba = (
            np.array([0.20, 0.62, 0.30, 1.0]) if ready else np.array([0.16, 0.18, 0.21, 1.0])
        )

    def _advance_cooking(self):
        if not self.cfg.get("cooking_enabled", False):
            return
        if self.cooking:
            self.cook_steps += 1
            if self.cook_steps >= self.cook_duration:
                self.cooking = False
                if self.cfg.get("recipe_mode", "pot_recipe") == "beef_burger":
                    self.pot_patty = True
                else:
                    self.pot_burger = True
                    self.assembled = True
                for name in self.pot_contents:
                    rgba = np.array(self._ingredient_rgba[name], copy=True)
                    rgba[3] = 0.04
                    self._env.model.geom(f"{name}_geom").rgba = rgba
                self._env.model.geom("burger_geom").rgba = np.array([0.75, 0.35, 0.08, 1.0])
                self._env.set_object_pose("burger", self._placement_position("assembly", "burger", 0.18))
        self._refresh_pot_visuals()

    def _place(self, agent_idx, destination):
        if destination == "assembly":
            if self.cfg.get("cooking_enabled", False):
                return self._place_in_pot(agent_idx)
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
        self._advance_cooking()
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
        if self.cfg.get("cooking_enabled", False):
            state.pot_contents = sorted(self.pot_contents)
            state.cooking = self.cooking
            state.cook_steps = self.cook_steps
            state.cook_duration = self.cook_duration
            state.cook_progress = min(1.0, self.cook_steps / self.cook_duration)
            if self.cfg.get("recipe_mode", "pot_recipe") == "beef_burger":
                state.pot_patty = self.pot_patty
            else:
                state.pot_burger = self.pot_burger
        if self.cfg.get("plate_required", False):
            state.assembly_contents = sorted(self.assembly_contents)
            state.plate_holder = self.holders["plate"]
            state.plated = self.plated
            state.at_plate = self._at(agent_idx, "plate", tolerance=float(self.cfg.get("plate_tolerance", 0.85)))
        state.signature = (
            tuple(np.round(self._env.robot_position(agent_idx), 2)),
            tuple(state.held_items),
            self.assembled,
            self.served,
            self.trash_disposed,
        )
        return state

    def _pot_snapshot(self):
        snapshot = {
            "contents": sorted(self.pot_contents),
            "cooking": self.cooking,
            "cook_steps": self.cook_steps,
            "cook_duration": self.cook_duration,
            "progress": min(1.0, self.cook_steps / self.cook_duration),
        }
        if self.cfg.get("recipe_mode", "pot_recipe") == "beef_burger":
            snapshot["patty_ready"] = self.pot_patty
        else:
            snapshot["burger_ready"] = self.pot_burger
        if self.cfg.get("plate_required", False):
            snapshot["assembly_contents"] = sorted(self.assembly_contents)
            snapshot["plated"] = self.plated
        return snapshot

    def orders_snapshot(self):
        order = {
            "name": "BeefBurger",
            "assembled": self.assembled,
            "served": self.served,
            "ingredients": {name: self.holders[name] for name in ("payload", "lettuce", "bread")},
        }
        if self.cfg.get("cooking_enabled", False):
            order["pot"] = self._pot_snapshot()
        if self.cfg.get("plate_required", False):
            order["assembly_contents"] = sorted(self.assembly_contents)
            order["plate"] = {"holder": self.holders["plate"], "plated": self.plated}
        return [
            order,
            {"name": "trash", "holder": self.holders["trash"], "placed": self.trash_disposed,
             "destination": "trash_bin"},
        ]

    def state_snapshot(self, agent_idx=0):
        snapshot = {
            "t": self._t,
            "positions": {self._label(i): self._env.robot_position(i).round(4).tolist() for i in range(2)},
            "holders": dict(self.holders),
            "assembled": self.assembled,
            "served": self.served,
            "trash_disposed": self.trash_disposed,
            "score": self.episode_score(),
        }
        if self.cfg.get("cooking_enabled", False):
            snapshot["pot"] = self._pot_snapshot()
        if self.cfg.get("plate_required", False):
            snapshot["assembly_contents"] = sorted(self.assembly_contents)
            snapshot["plate_holder"] = self.holders["plate"]
            snapshot["plated"] = self.plated
        return snapshot

    def observation_spec(self):
        fields = ["position", "held_items", "partner_held_items", "burger_assembled", "served"]
        if self.cfg.get("cooking_enabled", False):
            ready_field = "pot_patty" if self.cfg.get("recipe_mode", "pot_recipe") == "beef_burger" else "pot_burger"
            fields.extend(["pot_contents", "cooking", "cook_progress", ready_field])
        if self.cfg.get("plate_required", False):
            fields.extend(["assembly_contents", "plate_holder", "plated"])
        return {"type": "structured_json", "agents": 2, "fields": fields}

    def action_spec(self):
        return {"type": "mid_level_ops", "operators": self.allowed_operators(),
                "low_level": "mecanum force/torque control with A* navigation"}

    def allowed_operators(self):
        return ["op_goto", "op_pick", "op_handoff", "op_place", "op_wait"]

    def env_legend(self):
        recipe_mode = self.cfg.get("recipe_mode", "pot_recipe")
        if self.cfg.get("plate_required", False):
            return (
                "3D enclosed kitchen with Overcooked-style single-item carrying. Raw ingredients cannot be picked while another item is held. "
                "Lettuce and bread are placed on the assembly counter, not in the pot. Only payload is cooked. "
                "A plate must be picked up before the cooked patty can be collected and assembled with lettuce and bread. "
                "A supplies beef by handoff and clears trash."
            )
        if recipe_mode == "beef_burger":
            return (
                "3D enclosed kitchen with a real cooking pot. Only payload goes into the pot and starts cooking automatically. "
                "Lettuce and bread stay out of the pot. When the beef patty is cooked, the agent holding lettuce and bread "
                "picks it up to assemble the final burger before serving. A supplies beef by handoff and clears trash."
            )
        if self.cfg.get("cooking_enabled", False):
            return (
                "3D enclosed kitchen with a real cooking pot. Place payload, lettuce, and bread into the pot individually. "
                "The pot starts automatically when all three ingredients are present. After cook_duration physics steps, "
                "the burger is ready in the pot and must be picked up before serving. A supplies beef by handoff and clears trash."
            )
        return (
            "3D Overcooked-like kitchen with two mecanum robots. BeefBurger requires payload+lettuce+bread held by B. "
            "A supplies payload to B at handover; B assembles and serves it. A disposes trash. "
            "A* navigation avoids station geometry; mecanum chassis are driven by force/torque dynamics."
        )
