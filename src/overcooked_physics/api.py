from collections import deque
from pathlib import Path

import numpy as np
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.planning.planners import JointMotionPlanner, NO_COUNTERS_START_OR_PARAMS

from overcooked_physics.geometry import STOVE_KEY_HEIGHT, STOVE_KEY_RADIUS
from overcooked_physics.items import ItemSpec
from overcooked_physics.official import (
    ACTION_NAMES,
    NAME_ACTIONS,
    OfficialOvercookedEnv,
    joint_action,
)
from overcooked_physics.physics import MujocoKitchen


class OvercookedPhysicsEnv(OfficialOvercookedEnv):
    def __init__(
        self,
        layout_name="cramped_room",
        horizon=400,
        mdp_params=None,
        scene_file=None,
        render=False,
        render_width=960,
        render_height=720,
        frame_every=30,
        speed=1.2,
        min_physics_steps_per_action=30,
        max_physics_steps_per_action=4000,
    ):
        super().__init__(layout_name, horizon, mdp_params)
        if self.num_agents != 2:
            raise ValueError("OvercookedPhysicsEnv requires a two-player official layout")
        if scene_file is None:
            scene_file = Path(__file__).resolve().parent / "scenes" / f"official_{layout_name}.xml"
        self._physics = MujocoKitchen(
            scene_file,
            self.mdp,
            render=render,
            render_width=render_width,
            render_height=render_height,
            speed=speed,
        )
        self.config.update(
            {
                "scene_file": str(Path(scene_file).resolve()),
                "render": render,
                "render_width": render_width,
                "render_height": render_height,
                "frame_every": frame_every,
                "speed": speed,
                "min_physics_steps_per_action": min_physics_steps_per_action,
                "max_physics_steps_per_action": max_physics_steps_per_action,
                "robot_model": "mecanum_humanoid_dexterous",
                "physical_manipulation": True,
                "grasp_mode": "scene_assisted",
            }
        )
        if not 1 <= min_physics_steps_per_action <= max_physics_steps_per_action:
            raise ValueError("Physics step limits must satisfy 1 <= min <= max")
        if frame_every <= 0:
            raise ValueError("frame_every must be positive")
        self.physics_steps = 0
        self.physical_failures = []
        self.frames = [] if render else None
        self._motion_planner = None
        self._target_state = self.state
        self._physics.reset(self.state)
        if self.frames is not None:
            self.frames.append(self.render("overview"))

    @property
    def motion_planner(self):
        if self._motion_planner is None:
            counters = self.mdp.get_counter_locations()
            params = dict(
                NO_COUNTERS_START_OR_PARAMS,
                counter_goals=counters,
                counter_drop=counters,
                counter_pickup=counters,
            )
            self._motion_planner = JointMotionPlanner(self.mdp, params).motion_planner
        return self._motion_planner

    def reset(self):
        super().reset()
        self.physics_steps = 0
        self.physical_failures = []
        self._target_state = self.state
        self._physics.reset(self.state)
        if self.frames is not None:
            self.frames = [self.render("overview")]
        return self.observation()

    def observation(self):
        observations = super().observation()
        held = self._physics.items.held_items()
        for agent in observations:
            observations[agent]["physics_position"] = self._physics.robot_position(agent)
            observations[agent]["physical_held"] = held[str(agent)]
            observations[agent]["physical_lost_items"] = len(self._physics.items.lost)
            observations[agent]["physical_failure"] = bool(self.physical_failures)
            observations[agent]["robot"] = self._physics.manipulation.snapshot(agent)
        return observations

    def action_spec(self):
        return {
            "type": "hierarchical_joint_action",
            "skill_format": {"action": "move_to|pickup|place|interact|wait", "target": "station name or [x, y]"},
            "skills": {
                "move_to": "Navigate to a floor cell or an adjacent cell facing a station",
                "pickup": "Reach the observed object, shape the fingers, attach within grasp tolerance and lift",
                "place": "Navigate, lower the held object onto a counter or into a pot, open the hand and retreat",
                "interact": "Use the context-appropriate physical pickup, placement, ladling, cooking or window delivery skill",
                "wait": "Hold the current pose for one official decision",
            },
            "station_names": ["onion", "tomato", "dish", "pot", "serve", "counter"],
            "low_level_actions": list(ACTION_NAMES.values()),
            "execution": "Joint skill commands run as atomic agent-ordered macros; low-level joint actions remain supported",
            "success_condition": "Official interactions are committed only after the observed manipulation sequence succeeds",
        }

    def _record_drops(self, events):
        for event in sorted(
            events, key=lambda item: item["key"][2] if item["key"][0] == "pot_ingredient" else -1, reverse=True
        ):
            key = event["key"]
            if key[0] == "held":
                player = self.state.players[key[1]]
                if player.has_object():
                    player.remove_object()
            elif key[0] in ("counter", "pot_soup"):
                if self.state.has_object(key[1]):
                    self.state.remove_object(key[1])
            elif key[0] == "pot_ingredient":
                soup = self.state.objects.get(key[1])
                if soup is not None and key[2] < len(soup._ingredients):
                    del soup._ingredients[key[2]]
                    if not soup._ingredients:
                        self.state.remove_object(key[1])
            event["mdp_step"] = self.timestep
            event["physics_step"] = self.physics_steps
        self.physical_failures.extend(events)

    def is_success(self):
        return super().is_success() and not self.physical_failures

    def is_done(self):
        return bool(self.physical_failures) or super().is_done()

    def _failed_skill(self, agent, operation, target, reason):
        return {
            "agent": agent,
            "operation": operation,
            "target": list(target) if target is not None else None,
            "arm": "right",
            "success": False,
            "status": "failure",
            "failure_reason": reason,
            "phase": "validation",
            "physics_ticks": 0,
            "grasp_mode": "scene_assisted",
            "grasp_verified": False,
            "scoop": 0.0,
            "pour": 0.0,
            "handoff": 0.0,
        }

    def _interaction_task(self, agent, next_state):
        player = self.state.players[agent]
        next_player = next_state.players[agent]
        dx, dy = next_player.orientation
        target = (next_player.position[0] + dx, next_player.position[1] + dy)
        if not (0 <= target[0] < self.mdp.width and 0 <= target[1] < self.mdp.height):
            return None, self._failed_skill(agent, "interact", target, "target_outside_layout")
        tile = self.mdp.terrain_mtx[target[1]][target[0]]
        held = player.held_object
        next_held = next_player.held_object
        current_object = self.state.objects.get(target)
        next_object = next_state.objects.get(target)
        task = None
        if held is None and next_held is not None:
            name = next_held.name
            if tile == "X" and current_object is not None:
                source_key = ("counter", target)
            elif tile in ("O", "T", "D"):
                source_key = ("dispenser", agent)
                self._physics.items.spawn(source_key, ItemSpec(name, target, name == "soup"))
            else:
                return None, self._failed_skill(agent, "pickup", target, "no_physical_pickup_source")
            task = {
                "operation": "pickup",
                "target_grid": target,
                "source_key": source_key,
                "object_name": name,
                "world_position": self._physics.items._target_position(source_key, ItemSpec(name, target)),
            }
        elif held is not None and next_held is not None and held.name != next_held.name:
            if tile != "P" or held.name != "dish" or next_held.name != "soup":
                return None, self._failed_skill(agent, "fill", target, "official_transition_is_not_soup_filling")
            x, y = self._physics.world_position(target)
            task = {
                "operation": "fill",
                "target_grid": target,
                "object_name": "dish",
                "world_position": [x, y, 0.856],
            }
        elif held is not None and next_held is None:
            if tile not in ("X", "P", "S"):
                return None, self._failed_skill(agent, "place", target, "invalid_placement_station")
            if tile == "P":
                old_count = len(current_object.ingredients) if current_object is not None else 0
                new_count = len(next_object.ingredients) if next_object is not None else 0
                if next_object is None or new_count <= old_count:
                    return None, self._failed_skill(agent, "place", target, "pot_did_not_accept_ingredient")
                target_key = ("pot_ingredient", target, new_count - 1)
                height = 0.85
            else:
                target_key = ("counter", target)
                height = 0.71 if tile == "S" else 0.69 if held.name in ("onion", "tomato") else 0.64
            x, y = self._physics.world_position(target)
            task = {
                "operation": "place",
                "target_grid": target,
                "target_key": target_key,
                "serve": tile == "S",
                "object_name": held.name,
                "world_position": [x, y, height],
            }
        elif held is None and next_held is None and tile == "P" and next_object is not None:
            was_active = current_object is not None and (current_object.is_cooking or current_object.is_ready)
            is_active = next_object.is_cooking or next_object.is_ready
            if is_active and not was_active:
                x, y = self._physics.world_position(target)
                task = {
                    "operation": "cook",
                    "target_grid": target,
                    "object_name": "dish",
                    "world_position": [x - STOVE_KEY_RADIUS * dx, y + STOVE_KEY_RADIUS * dy, STOVE_KEY_HEIGHT],
                }
        if task is None:
            return None, self._failed_skill(agent, "interact", target, "official_interaction_has_no_effect")
        task["arm"] = "right"
        return task, None

    @staticmethod
    def _canonical_low_level(actions):
        return {
            agent: {"operator": ACTION_NAMES[action], "kwargs": {}}
            for agent, action in enumerate(actions)
        }

    def _step_official(self, actions, on_physics_step=None):
        if self.physical_failures:
            raise RuntimeError("Cannot continue an episode after physical item loss")
        actions = joint_action(actions, self.num_agents)
        mdp_step = self.timestep
        previous_observation = self.observation()
        predicted_state, _ = self.mdp.get_state_transition(self.state, actions)
        self._target_state = predicted_state
        for agent, action in enumerate(actions):
            if action not in (Action.STAY, Action.INTERACT):
                self._physics.leave_station(agent, self.state)
        skill_results = {}
        for agent, action in enumerate(actions):
            if action != Action.INTERACT:
                continue
            task, failure = self._interaction_task(agent, predicted_state)
            if failure is not None:
                skill_results[agent] = failure
            else:
                # Leave forearm room in front of the near-side stove key.
                offset = {"cook": -0.04, "fill": -0.02}.get(task["operation"], 0.12)
                self._physics.set_interaction_pose(agent, predicted_state, task["target_grid"], offset=offset)
                self._physics.manipulation.begin(agent, task)
                skill_results[agent] = None

        official_done = False
        info = {
            "reward": 0,
            "shaped_reward": 0,
            "official_info": None,
            "score_breakdown": self.score_breakdown(),
        }
        action_physics_steps = 0
        observation = previous_observation
        executed_actions = actions
        for tick in range(self.config["max_physics_steps_per_action"]):
            before_tick = observation
            self._physics.drive(predicted_state)
            ready_agents = {
                agent
                for agent, result in skill_results.items()
                if result is None and self._physics.manipulation_ready(agent, predicted_state)
            }
            self._physics.manipulation.update(ready_agents)
            self._physics.step()
            self.physics_steps += 1
            action_physics_steps += 1
            drops = self._physics.check_drops()
            if drops:
                self._record_drops(drops)
            settled = (
                not drops
                and self._physics.at_targets(predicted_state, skip_agents=set(skill_results))
                and all(
                    self._physics.manipulation.manipulation_done(agent)
                    for agent, result in skill_results.items()
                    if result is None
                )
            )
            finish = bool(drops) or tick + 1 == self.config["max_physics_steps_per_action"] or (
                tick + 1 >= self.config["min_physics_steps_per_action"] and settled
            )
            if finish:
                executed = list(actions)
                for agent, result in skill_results.items():
                    if result is None:
                        skill_results[agent] = self._physics.manipulation.complete(agent)
                    if not skill_results[agent]["success"]:
                        executed[agent] = Action.STAY
                executed_actions = tuple(executed)
                if not drops:
                    _, _, official_done, info = OfficialOvercookedEnv.step(self, executed_actions)
                    self._physics.sync_state(self.state)
                for agent, action in enumerate(executed_actions):
                    if agent in skill_results:
                        continue
                    operation = "wait" if action == Action.STAY else "navigate"
                    tracking_error = float(
                        np.linalg.norm(
                            self._physics.control_position(agent, predicted_state) - self._physics.robot_position(agent)
                        )
                    )
                    tolerance = 0.12 if action == Action.STAY else 0.055
                    success = bool(not drops and tracking_error < tolerance)
                    skill_results[agent] = {
                        "agent": agent,
                        "operation": operation,
                        "success": success,
                        "status": "success" if success else "failure",
                        "failure_reason": None if success else "physical_drop" if drops else "navigation_tracking_error",
                        "tracking_error_m": float(tracking_error),
                    }
            observation = self.observation()
            done = self.is_done()
            action_done = done and (bool(drops) or settled or finish)
            if self.frames is not None and self.physics_steps % self.config["frame_every"] == 0:
                self.frames.append(self.render("overview"))
            if on_physics_step is not None:
                on_physics_step(
                    {
                        "mdp_step": mdp_step,
                        "observation": before_tick,
                        "next_observation": observation,
                        "actions": self._canonical_low_level(executed_actions),
                        "reward": info["reward"] if finish else 0,
                        "shaped_reward": info["shaped_reward"] if finish else 0,
                        "score": self.episode_score(),
                        "score_breakdown": self.score_breakdown(),
                        "official_info": info["official_info"] if finish else None,
                        "orders": self.orders_snapshot(),
                        "state": self.state_snapshot(),
                        "done": action_done,
                        "environment_done": action_done,
                        "terminated": bool(self.physical_failures),
                        "truncated": official_done and not self.physical_failures,
                        "physical_failures": self.physical_failures,
                        "physics": self.physics_snapshot(),
                    }
                )
            if finish:
                break
        self._target_state = self.state
        info["state"] = self.state_snapshot()
        info["physics_steps"] = action_physics_steps
        info["terminated"] = bool(self.physical_failures)
        info["truncated"] = official_done and not self.physical_failures
        info["physical_failures"] = self.physical_failures
        info["skill_results"] = skill_results
        info["executed_actions"] = self._canonical_low_level(executed_actions)
        return observation, self.episode_score(), self.is_done(), info

    def _resolve_target(self, agent, target, operation):
        player = self.state.players[agent]
        if target is None:
            dx, dy = player.orientation
            return player.position[0] + dx, player.position[1] + dy
        if isinstance(target, str):
            name = target.lower().replace("_dispenser", "").replace("_station", "")
            locations = {
                "onion": self.mdp.get_onion_dispenser_locations(),
                "tomato": self.mdp.get_tomato_dispenser_locations(),
                "dish": self.mdp.get_dish_dispenser_locations(),
                "plate": self.mdp.get_dish_dispenser_locations(),
                "pot": self.mdp.get_pot_locations(),
                "serve": self.mdp.get_serving_locations(),
                "delivery": self.mdp.get_serving_locations(),
            }.get(name)
            if name == "counter":
                if operation in ("place", "interact") and player.held_object is not None:
                    locations = self.mdp.get_empty_counter_locations(self.state)
                else:
                    locations = [p for p in self.mdp.get_counter_locations() if self.state.has_object(p)]
                    locations = locations or self.mdp.get_counter_locations()
            if not locations:
                raise ValueError(f"No available target for {target!r}")
            return min(locations, key=lambda p: abs(p[0] - player.position[0]) + abs(p[1] - player.position[1]))
        if isinstance(target, (list, tuple)) and len(target) == 2:
            position = (int(target[0]), int(target[1]))
            if not (0 <= position[0] < self.mdp.width and 0 <= position[1] < self.mdp.height):
                raise ValueError(f"Target is outside the layout: {position}")
            return position
        raise ValueError(f"Invalid skill target: {target!r}")

    def _grid_navigation_plan(self, agent, target, goals):
        player = self.state.players[agent]
        occupied = {
            other.position for index, other in enumerate(self.state.players) if index != agent
        }
        candidates = []
        for goal_position, goal_orientation in goals:
            queue = deque([player.position])
            previous = {player.position: None}
            while queue:
                position = queue.popleft()
                if position == goal_position:
                    break
                for direction in (Direction.EAST, Direction.SOUTH, Direction.WEST, Direction.NORTH):
                    next_position = (position[0] + direction[0], position[1] + direction[1])
                    if next_position in previous or next_position in occupied:
                        continue
                    if not (0 <= next_position[0] < self.mdp.width and 0 <= next_position[1] < self.mdp.height):
                        continue
                    if self.mdp.terrain_mtx[next_position[1]][next_position[0]] != " ":
                        continue
                    previous[next_position] = (position, direction)
                    queue.append(next_position)
            if goal_position not in previous:
                continue
            actions = []
            position = goal_position
            while previous[position] is not None:
                position, direction = previous[position]
                actions.append(direction)
            actions.reverse()
            final_orientation = actions[-1] if actions else player.orientation
            if self.mdp.terrain_mtx[target[1]][target[0]] != " " and final_orientation != goal_orientation:
                actions.append(goal_orientation)
            actions.append(Action.INTERACT)
            candidates.append((len(actions), actions, (goal_position, goal_orientation)))
        if not candidates:
            raise ValueError(f"No collision-free navigation plan from {player.pos_and_or} to {target}")
        return min(candidates, key=lambda plan: plan[0])

    def _navigation_plan(self, agent, target):
        player = self.state.players[agent]
        goals = list(self.motion_planner.motion_goals_for_pos.get(target, ()))
        if not goals and self.mdp.terrain_mtx[target[1]][target[0]] == " ":
            goals = [
                (target, direction)
                for direction in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST)
            ]
        plans = []
        occupied = {
            other.position for index, other in enumerate(self.state.players) if index != agent
        }
        for goal in goals:
            if self.motion_planner.is_valid_motion_start_goal_pair(player.pos_and_or, goal):
                actions, _, cost = self.motion_planner.get_plan(player.pos_and_or, goal)
                position = player.position
                collision = False
                for action in actions:
                    if action == Action.INTERACT:
                        continue
                    position = (position[0] + action[0], position[1] + action[1])
                    if position in occupied:
                        collision = True
                        break
                if not collision:
                    plans.append((cost, actions, goal))
        if not plans:
            return self._grid_navigation_plan(agent, target, goals)
        return min(plans, key=lambda plan: plan[0])

    def step_skill(self, actions, on_physics_step=None):
        if not isinstance(actions, dict):
            raise TypeError("Skill actions must be a dictionary keyed by agent index")
        actions = {int(agent): action for agent, action in actions.items()}
        observation = self.observation()
        done = self.is_done()
        aggregate_reward = 0.0
        aggregate_shaped = 0.0
        results = {}
        last_info = {
            "official_info": None,
            "physical_failures": self.physical_failures,
        }
        for agent in range(self.num_agents):
            command = actions.get(agent, {"action": "wait"})
            if isinstance(command, str):
                command = {"action": command}
            if not isinstance(command, dict):
                raise TypeError(f"Agent {agent} skill must be a string or dictionary")
            operation = command.get("action", command.get("operator", "wait")).lower()
            operation = {"navigate": "move_to", "pick": "pickup", "put": "place", "cook": "interact"}.get(
                operation, operation
            )
            if operation in ("north", "south", "east", "west", "stay", "interact") and "target" not in command:
                low_level = Action.STAY if operation == "wait" else NAME_ACTIONS[operation]
                joint = [Action.STAY] * self.num_agents
                joint[agent] = low_level
                observation, _, done, last_info = self._step_official(joint, on_physics_step=on_physics_step)
                aggregate_reward += last_info["reward"]
                aggregate_shaped += last_info["shaped_reward"]
                results[agent] = last_info["skill_results"][agent]
                if done:
                    break
                continue
            if operation not in ("move_to", "pickup", "place", "interact", "wait"):
                raise ValueError(f"Unknown robot skill: {operation}")
            if operation == "wait":
                observation, _, done, last_info = self._step_official(
                    [Action.STAY] * self.num_agents, on_physics_step=on_physics_step
                )
                aggregate_reward += last_info["reward"]
                aggregate_shaped += last_info["shaped_reward"]
                results[agent] = last_info["skill_results"][agent]
                continue
            try:
                target = self._resolve_target(agent, command.get("target"), operation)
                navigation_steps = 0
                if operation != "move_to":
                    dx, dy = self.state.players[agent].orientation
                    facing = (
                        self.state.players[agent].position[0] + dx,
                        self.state.players[agent].position[1] + dy,
                    )
                else:
                    facing = None
                if facing != target:
                    _, plan, _ = self._navigation_plan(agent, target)
                    for low_level in plan:
                        if low_level == Action.INTERACT:
                            continue
                        joint = [Action.STAY] * self.num_agents
                        joint[agent] = low_level
                        observation, _, done, last_info = self._step_official(joint, on_physics_step=on_physics_step)
                        aggregate_reward += last_info["reward"]
                        aggregate_shaped += last_info["shaped_reward"]
                        navigation_steps += 1
                        if done:
                            break
                if done:
                    results[agent] = {
                        "agent": agent,
                        "operation": operation,
                        "target": list(target),
                        "success": False,
                        "status": "failure",
                        "failure_reason": "environment_done",
                        "navigation_steps": navigation_steps,
                    }
                    break
                dx, dy = self.state.players[agent].orientation
                actual_facing = (
                    self.state.players[agent].position[0] + dx,
                    self.state.players[agent].position[1] + dy,
                )
                target_reached = (
                    self.state.players[agent].position == target
                    if self.mdp.terrain_mtx[target[1]][target[0]] == " "
                    else actual_facing == target
                )
                if operation == "move_to" or not target_reached:
                    results[agent] = {
                        "agent": agent,
                        "operation": operation,
                        "target": list(target),
                        "success": bool(target_reached),
                        "status": "success" if target_reached else "failure",
                        "failure_reason": None if target_reached else "navigation_target_not_reached",
                        "actual_facing": list(actual_facing),
                        "navigation_steps": navigation_steps,
                    }
                    continue
                joint = [Action.STAY] * self.num_agents
                joint[agent] = Action.INTERACT
                observation, _, done, last_info = self._step_official(joint, on_physics_step=on_physics_step)
                aggregate_reward += last_info["reward"]
                aggregate_shaped += last_info["shaped_reward"]
                manipulation = last_info["skill_results"][agent]
                results[agent] = {
                    **manipulation,
                    "operation": operation,
                    "navigation_steps": navigation_steps,
                    "manipulation": manipulation,
                }
                if done:
                    break
            except ValueError as error:
                results[agent] = {
                    "agent": agent,
                    "operation": operation,
                    "target": command.get("target"),
                    "success": False,
                    "status": "failure",
                    "failure_reason": str(error),
                    "navigation_steps": 0,
                }
        info = {
            **last_info,
            "reward": aggregate_reward,
            "shaped_reward": aggregate_shaped,
            "state": self.state_snapshot(),
            "terminated": bool(self.physical_failures),
            "truncated": self.official.is_done() and not self.physical_failures,
            "skill_results": results,
        }
        return observation, self.episode_score(), self.is_done(), info

    def step(self, actions, on_physics_step=None):
        if isinstance(actions, dict):
            actions = {int(agent): action for agent, action in actions.items()}
        values = list(actions.values()) if isinstance(actions, dict) else list(actions)
        skill_command = any(
            isinstance(action, dict) or isinstance(action, str) and action not in NAME_ACTIONS
            for action in values
        )
        if skill_command:
            return self.step_skill(actions, on_physics_step=on_physics_step)
        if any(isinstance(action, str) for action in values):
            if isinstance(actions, dict):
                actions = {
                    agent: NAME_ACTIONS[action] if isinstance(action, str) else action
                    for agent, action in actions.items()
                }
            else:
                actions = [NAME_ACTIONS[action] if isinstance(action, str) else action for action in actions]
        return self._step_official(actions, on_physics_step=on_physics_step)

    def physics_snapshot(self):
        data = self._physics.data
        return {
            "qpos": data.qpos.copy(),
            "qvel": data.qvel.copy(),
            "ctrl": data.ctrl.copy(),
            "mocap_pos": data.mocap_pos.copy(),
            "mocap_quat": data.mocap_quat.copy(),
            "eq_active": data.eq_active.copy(),
            "eq_data": self._physics.model.eq_data.copy(),
        }

    def state_snapshot(self):
        state = super().state_snapshot()
        target_state = getattr(self, "_target_state", self.state)
        state.update(
            {
                "grid_positions": state["positions"],
                "positions": {
                    str(agent): self._physics.robot_position(agent).round(6).tolist()
                    for agent in range(self.num_agents)
                },
                "physics_step": self.physics_steps,
                "simulation_time_s": self.physics_steps * float(self._physics.model.opt.timestep),
                "tracking_error_m": {
                    str(agent): float(error) for agent, error in enumerate(self._physics.tracking_errors(target_state))
                },
                "physical_items": self._physics.items.snapshot(),
                "physical_failure": bool(self.physical_failures),
                "skills": {
                    str(agent): self._physics.manipulation.snapshot(agent) for agent in range(self.num_agents)
                },
            }
        )
        return state

    def render(self, camera="overview"):
        return self._physics.render(camera)

    def close(self):
        self._physics.close()


__all__ = ["Action", "Direction", "OfficialOvercookedEnv", "OvercookedPhysicsEnv"]
