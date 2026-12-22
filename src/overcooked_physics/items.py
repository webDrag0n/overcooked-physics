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
        self.pot_surfaces = {}
        broth_material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "food_broth")
        if broth_material >= 0:
            for x, y in mdp.get_pot_locations():
                pot = model.body(f"pot_{x}_{y}")
                for gid in range(pot.geomadr[0], pot.geomadr[0] + pot.geomnum[0]):
                    if model.geom_matid[gid] == broth_material:
                        self.pot_surfaces[x, y] = gid
        index = 0
        while (joint := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"item_{index}_free")) >= 0:
            self.slots.append(
                {
                    "body": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"item_{index}"),
                    "joint": joint,
                    "qpos": int(model.jnt_qposadr[joint]),
                    "dof": int(model.jnt_dofadr[joint]),
                    "geom": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"item_{index}_geom"),
                    "visual": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"item_{index}_visual"),
                    "broth": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"item_{index}_broth"),
                }
            )
            slot = self.slots[-1]
            # Older recordings used a pair of primitives. Some also rendered
            # the collider directly and have no separate "visual" geom.
            if slot["visual"] < 0:
                slot["visual"] = slot["geom"]
            if model.geom_type[slot["visual"]] == mujoco.mjtGeom.mjGEOM_MESH:
                for part in ("tomato", "dish", "bowl"):
                    slot[part] = model.geom(f"item_{index}_{part}").id
                slot["visuals"] = [slot[part] for part in ("visual", "tomato", "dish", "bowl", "broth")]
            else:
                slot["visuals"] = [slot["visual"], slot["broth"]]
            index += 1
        if not self.slots:
            raise ValueError("The scene has no physical item bodies")
        self.assignments = {}
        self.specs = {}
        self.lost = {}
        self.drop_events = []
        self.delivering = set()

    def reset(self):
        self.assignments = {}
        self.specs = {}
        self.lost = {}
        self.drop_events = []
        self.delivering = set()
        for gid in self.pot_surfaces.values():
            self.model.geom_rgba[gid] = 0
        for index, slot in enumerate(self.slots):
            self._deactivate(slot)
            self.data.qpos[slot["qpos"] : slot["qpos"] + 3] = [0, 0, -2 - index * 0.25]
            self.data.qpos[slot["qpos"] + 3 : slot["qpos"] + 7] = [1, 0, 0, 0]

    def _deactivate(self, slot):
        self.model.body_gravcomp[slot["body"]] = 1
        self.model.geom_rgba[slot["visuals"]] = 0
        geom = self.model.geom(slot["geom"])
        geom.rgba = [0, 0, 0, 0]
        geom.contype = 0
        geom.conaffinity = 0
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
            robot = f"robot_{'A' if agent == 0 else 'B'}"
            site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{robot}_right_grip")
            return np.array(self.data.site_xpos[site])
        x, y = grid_to_world(spec.position, self.mdp.shape)
        if key[0] in ("counter", "dispenser"):
            return np.array([x, y, 0.69 if spec.name in ("onion", "tomato") else 0.64])
        if key[0] == "pot_ingredient":
            return np.array([x + (key[2] - 1) * 0.12, y, 0.85])
        return np.array([x, y, 0.81])

    def _set_style(self, slot, spec, key=()):
        geom = self.model.geom(slot["geom"])
        old_type = int(geom.type[0])
        if spec.name in ("onion", "tomato"):
            geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
            radius = 0.07
            geom.size = [radius, radius, radius]
            geom.rgba = [0, 0, 0, 0]
            half_height = radius
            bound = radius
            mass = 0.12
            inertia = [0.4 * mass * radius**2] * 3
        else:
            geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            radius, half_height = (0.12, 0.018) if spec.name == "soup" else (0.11, 0.012)
            geom.size = [radius, half_height, 0]
            geom.rgba = [0, 0, 0, 0]
            bound = np.hypot(radius, half_height)
            mass = 0.25 if spec.name == "soup" else 0.18
            inertia = [
                mass * (3 * radius**2 + (2 * half_height) ** 2) / 12,
                mass * (3 * radius**2 + (2 * half_height) ** 2) / 12,
                mass * radius**2 / 2,
            ]
        # Each pooled item has one collider. The compiled sphere's bounds
        # would miss contacts at the wider rim of a plate.
        gid = slot["geom"]
        self.model.geom_rbound[gid] = bound
        self.model.geom_aabb[gid, 3:] = [radius, radius, half_height]
        node = self.model.body_bvhadr[slot["body"]]
        if node >= 0 and self.model.body_bvhnum[slot["body"]] == 1:
            self.model.bvh_aabb[node, 3:] = self.model.geom_aabb[gid, 3:]
        self.model.body_mass[slot["body"]] = mass
        self.model.body_inertia[slot["body"]] = inertia
        geom.contype = 1
        geom.conaffinity = 1
        geom.condim = 4
        geom.friction = [1.0, 1.0, 0.02]
        self.model.body_gravcomp[slot["body"]] = 0
        if "bowl" in slot:
            self.model.geom_rgba[slot["visuals"]] = 0
            if key and key[0] == "pot_soup" and spec.position in self.pot_surfaces:
                # Liquid stays level in its vessel as the hidden free body settles.
                surface = self.pot_surfaces[spec.position]
                self.model.geom_rgba[surface] = [1, 1, 1, 1] if spec.ready else [0.82, 0.71, 0.60, 1]
            elif spec.name == "soup":
                self.model.geom_rgba[[slot["bowl"], slot["broth"]]] = 1
            else:
                part = "visual" if spec.name == "onion" else spec.name
                self.model.geom_rgba[slot[part]] = 1
        else:
            self._style_primitives(slot, spec, geom)
        return old_type != int(geom.type[0]) or spec.name == "soup"

    def _style_primitives(self, slot, spec, geom):
        visual = self.model.geom(slot["visual"])
        visual.type = geom.type
        visual.size = geom.size
        if spec.name in ("onion", "tomato"):
            visual.rgba = [0.85, 0.58, 0.16, 1] if spec.name == "onion" else [0.85, 0.12, 0.08, 1]
        else:
            visual.rgba = [0.94, 0.94, 0.90, 1]
        broth = self.model.geom(slot["broth"])
        broth.rgba = (
            [0.20, 0.65, 0.24, 1]
            if spec.name == "soup" and spec.ready
            else [0.64, 0.36, 0.12, 1] if spec.name == "soup" else [0, 0, 0, 0]
        )

    def _activate(self, slot, key, spec, position=None):
        self._set_style(slot, spec, key)
        address = slot["qpos"]
        target = self._target_position(key, spec) if position is None else np.asarray(position, dtype=float)
        self.data.qpos[address : address + 3] = target
        self.data.qpos[address + 3 : address + 7] = [1, 0, 0, 0]
        self.data.qvel[slot["dof"] : slot["dof"] + 6] = 0

    def spawn(self, key, spec, position=None):
        if key in self.assignments:
            return self.assignments[key]
        free = set(range(len(self.slots))) - set(self.assignments.values()) - set(self.lost)
        if not free:
            raise RuntimeError("Physical item pool is smaller than the official object count")
        slot = min(free)
        self._activate(self.slots[slot], key, spec, position)
        self.assignments[key] = slot
        self.specs[key] = spec
        mujoco.mj_forward(self.model, self.data)
        return slot

    def claim(self, source_key, target_key, spec):
        if source_key not in self.assignments:
            raise KeyError(f"Cannot claim missing physical item: {source_key}")
        if target_key in self.assignments and target_key != source_key:
            raise KeyError(f"Physical item target is already occupied: {target_key}")
        slot = self.assignments.pop(source_key)
        self.specs.pop(source_key, None)
        self.assignments[target_key] = slot
        self.specs[target_key] = spec
        self._set_style(self.slots[slot], spec, target_key)

    def sync(self, state):
        desired = self._desired_items(state)
        for gid in self.pot_surfaces.values():
            self.model.geom_rgba[gid] = 0
        previous = self.assignments
        previous_specs = self.specs
        assignments = {}
        used = set()
        for key, spec in desired.items():
            if key in previous and previous_specs[key].name == spec.name:
                slot = previous[key]
                assignments[key] = slot
                used.add(slot)
                self._set_style(self.slots[slot], spec, key)
        for key, spec in desired.items():
            if key in assignments or key[0] != "held" or key not in previous:
                continue
            slot = previous[key]
            assignments[key] = slot
            used.add(slot)
            self._set_style(self.slots[slot], spec, key)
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
                self._set_style(self.slots[slot], spec, key)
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
        self.delivering.clear()
        self.specs = desired

    def slide_to_window(self, key, position):
        """Guide a delivered bowl across the collection shelf outside the playable grid."""
        slot = self.slots[self.assignments[key]]
        self.delivering.add(key)
        self.model.geom_contype[slot["geom"]] = 0
        self.model.geom_conaffinity[slot["geom"]] = 0
        self.model.body_gravcomp[slot["body"]] = 1
        self.data.qpos[slot["qpos"] : slot["qpos"] + 3] = position
        self.data.qvel[slot["dof"] : slot["dof"] + 6] = 0

    def check_drops(self):
        events = []
        for key, slot_index in list(self.assignments.items()):
            if key in self.delivering:
                continue
            slot = self.slots[slot_index]
            position = self.data.qpos[slot["qpos"] : slot["qpos"] + 3].copy()
            if key[0] == "held":
                agent = key[1]
                robot_name = f"robot_{'A' if agent == 0 else 'B'}"
                robot = self.data.body(robot_name)
                local = robot.xmat.reshape(3, 3).T @ (position - robot.xpos)
                grip_site = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SITE, f"{robot_name}_right_grip"
                )
                grip_error = np.linalg.norm(position - self.data.site_xpos[grip_site])
                dropped = (
                    abs(local[0]) > 1.0
                    or abs(local[1]) > 0.8
                    or local[2] < -0.10
                    or local[2] > 1.5
                    or grip_error > 0.38
                )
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
