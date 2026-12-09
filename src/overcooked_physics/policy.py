from overcooked_physics.api import Action


class KitchenPolicy:
    def __init__(self, allow_handoff=True):
        self.allow_handoff = allow_handoff

    def _trash_next(self, state, agent):
        if state.trash_disposed:
            return None
        if state.trash_holder == "A":
            if state.at_trash_bin:
                return Action.place("trash_bin")
            return Action.goto("trash_bin")
        if state.at_trash:
            return Action.pick("trash")
        return Action.goto("trash")

    def action(self, agent_idx, state):
        if agent_idx == 0:
            if not state.burger_assembled and not set(getattr(state, "pot_contents", ())):
                if state.payload_holder is None:
                    if state.at_beef:
                        return Action.pick("payload")
                    return Action.goto("beef")
                if state.payload_holder == "A":
                    if state.at_handover:
                        return Action.wait()
                    return Action.goto("handover")
            return self._trash_next(state, agent_idx)

        if not state.served:
            if state.burger_holder == "B":
                if state.at_serve:
                    return Action.place("serve")
                return Action.goto("serve")
            if getattr(state, "pot_patty", False):
                assembly_contents = set(getattr(state, "assembly_contents", ()))
                if not {"lettuce", "bread"}.issubset(assembly_contents):
                    if any(name in state.held_items for name in ("lettuce", "bread")):
                        if state.at_assembly:
                            return Action.place("assembly")
                        return Action.goto("assembly")
                    if "lettuce" not in assembly_contents:
                        if state.at_lettuce:
                            return Action.pick("lettuce")
                        return Action.goto("lettuce")
                    if state.at_bread:
                        return Action.pick("bread")
                    return Action.goto("bread")
                if "plate" not in state.held_items:
                    if state.at_plate:
                        return Action.pick("plate")
                    return Action.goto("plate")
                if state.at_assembly:
                    return Action.pick("burger")
                return Action.goto("assembly")
            if getattr(state, "pot_burger", False):
                if state.at_assembly:
                    return Action.pick("burger")
                return Action.goto("assembly")
            if getattr(state, "cooking", False):
                return Action.wait()
            pot_contents = set(getattr(state, "pot_contents", ()))
            assembly_contents = set(getattr(state, "assembly_contents", ()))
            ingredients = ("payload", "lettuce", "bread")
            beef_only = hasattr(state, "pot_patty")
            if not beef_only and all(name in state.held_items for name in ingredients):
                if state.at_assembly:
                    return Action.place("assembly")
                return Action.goto("assembly")
            if "payload" in state.held_items or any(name in state.held_items for name in ("lettuce", "bread")):
                if state.at_assembly:
                    return Action.place("assembly")
                return Action.goto("assembly")
            if "lettuce" not in state.held_items and "lettuce" not in assembly_contents:
                if state.at_lettuce:
                    return Action.pick("lettuce")
                return Action.goto("lettuce")
            if "bread" not in state.held_items and "bread" not in assembly_contents:
                if state.at_bread:
                    return Action.pick("bread")
                return Action.goto("bread")
            if "payload" not in pot_contents:
                if state.at_handover:
                    if self.allow_handoff and state.partner_at_handover and state.payload_holder == "A":
                        return Action.handoff()
                    return Action.wait()
                return Action.goto("handover")
        return None


class NoHandoffPolicy(KitchenPolicy):
    def __init__(self):
        super().__init__(allow_handoff=False)
