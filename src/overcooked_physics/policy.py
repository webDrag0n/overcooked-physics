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
            if not state.burger_assembled:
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
            if all(name in state.held_items for name in ("payload", "lettuce", "bread")):
                if state.at_assembly:
                    return Action.place("assembly")
                return Action.goto("assembly")
            if "lettuce" not in state.held_items:
                if state.at_lettuce:
                    return Action.pick("lettuce")
                return Action.goto("lettuce")
            if "bread" not in state.held_items:
                if state.at_bread:
                    return Action.pick("bread")
                return Action.goto("bread")
            if state.at_handover:
                if self.allow_handoff and state.partner_at_handover and state.payload_holder == "A":
                    return Action.handoff()
                return Action.wait()
            return Action.goto("handover")
        return None


class NoHandoffPolicy(KitchenPolicy):
    def __init__(self):
        super().__init__(allow_handoff=False)
