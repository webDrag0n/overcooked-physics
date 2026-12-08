from pyhop import hop as pyhop


def op_goto(state, agent, target):
    return state


def op_pick(state, agent, object_name):
    return state


def op_handoff(state, agent):
    return state


def op_place(state, agent, destination):
    return state


def op_wait(state, agent):
    return state


def _trash_next(state, agent):
    if state.trash_disposed:
        return []
    if state.trash_holder == "A":
        if state.at_trash_bin:
            return [("op_place", agent, "trash_bin")]
        return [("op_goto", agent, "trash_bin")]
    if state.at_trash:
        return [("op_pick", agent, "trash")]
    return [("op_goto", agent, "trash")]


def m_cook(state, agent):
    if agent == 0:
        if not state.burger_assembled:
            if state.payload_holder is None:
                if state.at_beef:
                    return [("op_pick", agent, "payload")]
                return [("op_goto", agent, "beef")]
            if state.payload_holder == "A":
                if state.at_handover:
                    return [("op_wait", agent)]
                return [("op_goto", agent, "handover")]
        return _trash_next(state, agent)

    if not state.served:
        if state.burger_holder == "B":
            if state.at_serve:
                return [("op_place", agent, "serve")]
            return [("op_goto", agent, "serve")]
        if all(name in state.held_items for name in ("payload", "lettuce", "bread")):
            if state.at_assembly:
                return [("op_place", agent, "assembly")]
            return [("op_goto", agent, "assembly")]
        if "lettuce" not in state.held_items:
            if state.at_lettuce:
                return [("op_pick", agent, "lettuce")]
            return [("op_goto", agent, "lettuce")]
        if "bread" not in state.held_items:
            if state.at_bread:
                return [("op_pick", agent, "bread")]
            return [("op_goto", agent, "bread")]
        if state.at_handover:
            if state.partner_at_handover and state.payload_holder == "A":
                return [("op_handoff", agent)]
            return [("op_wait", agent)]
        return [("op_goto", agent, "handover")]
    return []


def derive_tasks(state, agent):
    if state.served and state.trash_disposed:
        return []
    return [("cook", agent)]


def declare_rules(pyhop_module):
    pyhop_module.declare_operators(op_goto, op_pick, op_handoff, op_place, op_wait)
    pyhop_module.declare_methods("cook", m_cook)
