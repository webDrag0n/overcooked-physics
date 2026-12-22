from collections import Counter

from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
from overcooked_ai_py.planning.planners import JointMotionPlanner, NO_COUNTERS_START_OR_PARAMS


class KitchenPolicy:
    def __init__(self):
        self.mdp = None
        self.planner = None
        self.joint_planner = None

    def bind(self, mdp):
        self.mdp = mdp
        counters = mdp.get_counter_locations()
        params = dict(
            NO_COUNTERS_START_OR_PARAMS,
            counter_goals=counters,
            counter_drop=counters,
            counter_pickup=counters,
        )
        self.joint_planner = JointMotionPlanner(mdp, params)
        self.planner = self.joint_planner.motion_planner

    def _target(self, state, player):
        pots = self.mdp.get_pot_states(state)
        held = player.held_object
        if held is not None:
            if held.name == "soup":
                return self.mdp.get_serving_locations()
            if held.name in ("onion", "tomato"):
                fillable = pots["empty"] + self.mdp.get_partially_full_pots(pots)
                return fillable or self.mdp.get_empty_counter_locations(state)
            if held.name == "dish":
                useful_pots = pots["ready"] + pots["cooking"]
                return useful_pots or self.mdp.get_empty_counter_locations(state)
        if pots["ready"]:
            return self.mdp.get_dish_dispenser_locations()
        if not self.mdp.old_dynamics and self.mdp.get_full_but_not_cooking_pots(pots):
            return self.mdp.get_full_but_not_cooking_pots(pots)
        if pots["cooking"]:
            return self.mdp.get_dish_dispenser_locations()
        idle_pots = pots["empty"] + self.mdp.get_partially_full_pots(pots)
        if idle_pots:
            ingredient = self._ingredient(state, idle_pots[0])
            if ingredient == "onion":
                return self.mdp.get_onion_dispenser_locations()
            return self.mdp.get_tomato_dispenser_locations()
        return []

    def _ingredient(self, state, pot_position):
        soup = state.objects.get(pot_position)
        current = Counter(soup.ingredients if soup is not None else ())
        for recipe in state.all_orders:
            missing = Counter(recipe.ingredients) - current
            if missing:
                ingredient = next(iter(missing))
                locations = (
                    self.mdp.get_onion_dispenser_locations()
                    if ingredient == "onion"
                    else self.mdp.get_tomato_dispenser_locations()
                )
                if locations:
                    return ingredient
        return "onion" if self.mdp.get_onion_dispenser_locations() else "tomato"

    def _goal(self, player, positions):
        if not positions:
            positions = (
                self.mdp.get_pot_locations()
                + self.mdp.get_onion_dispenser_locations()
                + self.mdp.get_tomato_dispenser_locations()
                + self.mdp.get_dish_dispenser_locations()
                + self.mdp.get_serving_locations()
            )
        goals = []
        for position in positions:
            goals.extend(self.planner.motion_goals_for_pos[position])
        plans = []
        for goal in goals:
            if self.planner.is_valid_motion_start_goal_pair(player.pos_and_or, goal):
                _, _, cost = self.planner.get_plan(player.pos_and_or, goal)
                plans.append((cost, goal))
        return min(plans, key=lambda plan: plan[0])[1] if plans else player.pos_and_or

    def joint_action(self, observation):
        if self.joint_planner is None:
            raise RuntimeError("KitchenPolicy must be bound to the environment MDP before use")
        state = OvercookedState.from_dict(observation[0]["state"])
        goals = tuple(self._goal(player, self._target(state, player)) for player in state.players)
        start = state.players_pos_and_or
        if not self.joint_planner.is_valid_joint_motion_pair(start, goals):
            return {agent: Action.STAY for agent in range(len(goals))}
        plans, _, _ = self.joint_planner.get_low_level_action_plan(start, goals)
        if not plans:
            return {agent: Action.STAY for agent in range(len(goals))}
        return dict(enumerate(plans[0]))

    def action(self, agent_idx, observation):
        if self.planner is None:
            raise RuntimeError("KitchenPolicy must be bound to the environment MDP before use")
        state = OvercookedState.from_dict(observation["state"])
        player = state.players[agent_idx]
        goal = self._goal(player, self._target(state, player))
        if not self.planner.is_valid_motion_start_goal_pair(player.pos_and_or, goal):
            return Action.STAY
        actions, _, _ = self.planner.get_plan(player.pos_and_or, goal)
        return actions[0] if actions else Action.STAY


class SymbolicKitchenPolicy(KitchenPolicy):
    def _approach_cells(self, target):
        cells = []
        for direction in ((0, -1), (0, 1), (1, 0), (-1, 0)):
            position = (target[0] - direction[0], target[1] - direction[1])
            if not (0 <= position[0] < self.mdp.width and 0 <= position[1] < self.mdp.height):
                continue
            if self.mdp.terrain_mtx[position[1]][position[0]] == " ":
                cells.append(position)
        return cells

    def _interaction_blockers(self, state, agent, target):
        cells = self._approach_cells(target)
        if not cells:
            return set()
        occupied = {index: player.position for index, player in enumerate(state.players) if index != agent}
        if any(position not in occupied.values() for position in cells):
            return set()
        return {index for index in occupied if occupied[index] in cells}

    def _yield_target(self, state, blocker, blocked_target):
        player = state.players[blocker]
        occupied = {other.position for other in state.players}
        blocked_cells = set(self._approach_cells(blocked_target))
        candidates = []
        for y, row in enumerate(self.mdp.terrain_mtx):
            for x, tile in enumerate(row):
                position = (x, y)
                if tile != " " or position in occupied or position in blocked_cells:
                    continue
                distance = abs(x - player.position[0]) + abs(y - player.position[1])
                candidates.append((distance, position))
        return min(candidates)[1] if candidates else None

    def _add_yield_action(self, state, actions):
        for agent, command in actions.items():
            if command.get("action") != "interact":
                continue
            target = tuple(command["target"])
            blockers = self._interaction_blockers(state, agent, target)
            if not blockers:
                continue
            blocker = max(blockers)
            yield_target = self._yield_target(state, blocker, target)
            if yield_target is not None:
                actions[blocker] = {"action": "move_to", "target": list(yield_target)}
            return

    def _symbolic_target(self, state, player, agent=None):
        if player.held_object is not None and player.held_object.name in ("onion", "tomato"):
            pots = self.mdp.get_pot_states(state)
            fillable = pots["empty"] + self.mdp.get_partially_full_pots(pots)
            if not fillable and self.mdp.get_full_but_not_cooking_pots(pots):
                other_empty = any(
                    index != agent and other.held_object is None
                    for index, other in enumerate(state.players)
                )
                if not other_empty and agent == 1:
                    return self.mdp.get_empty_counter_locations(state)
            return fillable
        return self._target(state, player)

    def joint_action(self, observation):
        state = OvercookedState.from_dict(observation[0]["state"])
        actions = {}
        for agent, player in enumerate(state.players):
            targets = self._symbolic_target(state, player, agent)
            if not targets:
                actions[agent] = {"action": "wait"}
                continue
            target = min(
                targets,
                key=lambda position: abs(position[0] - player.position[0]) + abs(position[1] - player.position[1]),
            )
            actions[agent] = {"action": "interact", "target": list(target)}
        self._add_yield_action(state, actions)
        return actions

    def action(self, agent_idx, observation):
        state = OvercookedState.from_dict(observation["state"])
        player = state.players[agent_idx]
        targets = self._symbolic_target(state, player, agent_idx)
        if not targets:
            return {"action": "wait"}
        target = min(
            targets,
            key=lambda position: abs(position[0] - player.position[0]) + abs(position[1] - player.position[1]),
        )
        return {"action": "interact", "target": list(target)}


class StayPolicy:
    def bind(self, mdp):
        pass

    def action(self, agent_idx, observation):
        return Action.STAY
