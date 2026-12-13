from dataclasses import dataclass

import mujoco
import numpy as np

from overcooked_physics.geometry import grid_to_world


@dataclass(frozen=True)
class ItemSpec:
    name: str
    position: tuple
    ready: bool = False


class ItemPhysics:
    def __init__(self, model, data, mdp):
        self.model = model
        self.data = data
        self.mdp = mdp
        self.slots = []
        index = 0
        while (joint := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"item_{index}_free")) >= 0:
            self.slots.append(
                {
                    "body": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"item_{index}"),
                    "joint": joint,
                    "qpos": int(model.jnt_qposadr[joint]),
                    "dof": int(model.jnt_dofadr[joint]),
                    "geom": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"item_{index}_geom"),
                    "broth": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"item_{index}_broth"),
                }
            )
            index += 1
        if not self.slots:
            raise ValueError("The scene has no physical item bodies")
        self.assignments = {}
        self.specs = {}
        self.lost = {}
        self.drop_events = []

    def reset(self):
        self.assignments = {}
        self.specs = {}
        self.lost = {}
        self.drop_events = []
        for index, slot in enumerate(self.slots):
            self._deactivate(slot)
            self.data.qpos[slot["qpos"] : slot["qpos"] + 3] = [0, 0, -2 - index * 0.25]
            self.data.qpos[slot["qpos"] + 3 : slot["qpos"] + 7] = [1, 0, 0, 0]

    def _deactivate(self, slot):
        self.model.body_gravcomp[slot["body"]] = 1
        for name in ("geom", "broth"):
            self.model.geom(slot[name]).rgba = [0, 0, 0, 0]
        self.data.qvel[slot["dof"] : slot["dof"] + 6] = 0

    @staticmethod
    def _ingredients(state, position, soup):
        if soup.is_idle:
            return [
                (("pot_ingredient", position, index), ItemSpec(name, position))
                for index, name in enumerate(soup.ingredients)
            ]
        return [(("pot_soup", position), ItemSpec("soup", position, soup.is_ready))]

    def _desired_items(self, state):
        desired = {}
        for agent, player in enumerate(state.players):
            if player.held_object is not None:
                obj = player.held_object
                desired[("held", agent)] = ItemSpec(obj.name, player.position, obj.name == "soup")
        pots = set(self.mdp.get_pot_locations())
        for position, obj in state.objects.items():
            if obj.name == "soup" and position in pots:
                for key, spec in self._ingredients(state, position, obj):
                    desired[key] = spec
            else:
                desired[("counter", position)] = ItemSpec(obj.name, position, obj.name == "soup")
        return desired

    def _target_position(self, key, spec):
        if key[0] == "held":
            agent = key[1]
            robot = self.data.body(f"robot_{'A' if agent == 0 else 'B'}")
            return robot.xpos + robot.xmat.reshape(3, 3) @ np.array([0, 0, 0.23])
        x, y = grid_to_world(spec.position, self.mdp.shape)
        if key[0] == "counter":
            return np.array([x, y, 0.69 if spec.name in ("onion", "tomato") else 0.64])
        if key[0] == "pot_ingredient":
            return np.array([x + (key[2] - 1) * 0.12, y, 0.85])
        return np.array([x, y, 0.81])

    def _set_style(self, slot, spec):
        geom = self.model.geom(slot["geom"])
        old_type = int(geom.type)
        if spec.name in ("onion", "tomato"):
            geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
            radius = 0.07
            geom.size = [radius, radius, radius]
            geom.rgba = [0.85, 0.58, 0.16, 1] if spec.name == "onion" else [0.85, 0.12, 0.08, 1]
            mass = 0.12
            inertia = [0.4 * mass * radius**2] * 3
        else:
            geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            radius, half_height = (0.12, 0.018) if spec.name == "soup" else (0.11, 0.012)
            geom.size = [radius, radius, half_height]
            geom.rgba = [0.94, 0.94, 0.90, 1]
            mass = 0.25 if spec.name == "soup" else 0.18
            inertia = [
                mass * (3 * radius**2 + (2 * half_height) ** 2) / 12,
                mass * (3 * radius**2 + (2 * half_height) ** 2) / 12,
                mass * radius**2 / 2,
            ]
        self.model.body_mass[slot["body"]] = mass
        self.model.body_inertia[slot["body"]] = inertia
        geom.contype = 1
        geom.conaffinity = 1
        geom.friction = [0.8, 0.8, 0.005]
        self.model.body_gravcomp[slot["body"]] = 0
        broth = self.model.geom(slot["broth"])
        broth.rgba = (
            [0.20, 0.65, 0.24, 1]
            if spec.name == "soup" and spec.ready
            else [0.64, 0.36, 0.12, 1] if spec.name == "soup" else [0, 0, 0, 0]
        )
        return old_type != int(geom.type) or spec.name == "soup"

    def _activate(self, slot, key, spec):
        self._set_style(slot, spec)
        address = slot["qpos"]
        self.data.qpos[address : address + 3] = self._target_position(key, spec)
        self.data.qpos[address + 3 : address + 7] = [1, 0, 0, 0]
        self.data.qvel[slot["dof"] : slot["dof"] + 6] = 0

    def sync(self, state):
        desired = self._desired_items(state)
        previous = self.assignments
        previous_specs = self.specs
        assignments = {}
        used = set()
        for key, spec in desired.items():
            if key in previous and previous_specs[key].name == spec.name:
                slot = previous[key]
                assignments[key] = slot
                used.add(slot)
                self._set_style(self.slots[slot], spec)
        for key, spec in desired.items():
            if key in assignments or key[0] != "held" or key not in previous:
                continue
            slot = previous[key]
            assignments[key] = slot
            used.add(slot)
            self._set_style(self.slots[slot], spec)
        candidates = [(key, slot) for key, slot in previous.items() if slot not in used and slot not in self.lost]
        for key, spec in desired.items():
            if key in assignments:
                continue
            match = next(
                ((old_key, slot) for old_key, slot in candidates if previous_specs[old_key].name == spec.name),
                None,
            )
            if match is not None:
                candidates.remove(match)
                slot = match[1]
            else:
                free = set(range(len(self.slots))) - used - set(self.lost)
                if not free:
                    raise RuntimeError("Physical item pool is smaller than the official object count")
                slot = min(free)
            self._activate(self.slots[slot], key, spec)
            assignments[key] = slot
            used.add(slot)
        for slot in set(previous.values()) - used - set(self.lost):
            self._deactivate(self.slots[slot])
        self.assignments = assignments
        self.specs = desired
        mujoco.mj_forward(self.model, self.data)

    def check_drops(self):
        events = []
        for key, slot_index in list(self.assignments.items()):
            slot = self.slots[slot_index]
            position = self.data.qpos[slot["qpos"] : slot["qpos"] + 3].copy()
            if key[0] == "held":
                agent = key[1]
                robot = self.data.body(f"robot_{'A' if agent == 0 else 'B'}")
                local = robot.xmat.reshape(3, 3).T @ (position - robot.xpos)
                dropped = abs(local[0]) > 0.32 or abs(local[1]) > 0.27 or local[2] < -0.04 or local[2] > 0.65
            else:
                target = np.array(grid_to_world(self.specs[key].position, self.mdp.shape))
                dropped = np.linalg.norm(position[:2] - target) > 0.48 or position[2] < 0.10
            if not dropped:
                continue
            event = {
                "key": key,
                "object_name": self.specs[key].name,
                "slot": slot_index,
                "position": position.tolist(),
            }
            events.append(event)
            self.lost[slot_index] = event
            self.drop_events.append(event)
            del self.assignments[key]
            del self.specs[key]
        return events

    def held_items(self):
        return {
            str(agent): self.specs[("held", agent)].name if ("held", agent) in self.specs else None
            for agent in range(2)
        }

    def snapshot(self):
        return {
            "managed_items": len(self.assignments),
            "lost_items": len(self.lost),
            "held": self.held_items(),
            "drops": self.drop_events,
        }
