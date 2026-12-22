"""Kinematic soup visuals. All moving surfaces are massless and contact-free."""

from dataclasses import dataclass
from math import cos, pi, sin, sqrt

import mujoco
import numpy as np


# Local frame of a level ladle, with a lip at +Y and the handle toward -X.
GRIP = np.array([-0.225, 0.0, 0.125])
LIP = np.array([0.0, 0.068, -0.004])
STREAM_PARTS = 8


@dataclass
class _Ladle:
    mocap: int
    liquid: int
    stream: list[int]
    herbs: list[int]
    drops: list[int]


@dataclass
class _Pot:
    surface: int
    stock: int
    garnish: np.ndarray
    bubbles: np.ndarray
    level: float = 0.0
    steaming: bool = False
    drawn: float = 0.0


class SoupVisuals:
    """Set poses before mj_step so the same geometry is visible in all cameras."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self._rest = model.geom_pos.copy()
        self._ladles = {}
        self._pots = {}
        self._serving = {}
        for agent, label in enumerate("AB"):
            name = f"robot_{label}_ladle"
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:  # Earlier scene bundles have neither the tools nor garnish.
                continue

            def components(part, count):
                return [model.geom(f"{name}_{part}_{i}").id for i in range(count)]

            ladle = _Ladle(
                model.body_mocapid[bid],
                model.geom(f"{name}_liquid").id,
                components("jet", STREAM_PARTS),
                components("herb", 3),
                components("drop", 3),
            )
            self._ladles[agent] = ladle
            # MuJoCo otherwise elides per-geom transforms when a visual was
            # compiled at its body's origin. These frames change every tick.
            model.geom_sameframe[[ladle.liquid, *ladle.stream, *ladle.herbs, *ladle.drops]] = 0
        if not self._ladles:
            return
        for bid in range(model.nbody):
            name = model.body(bid).name
            if not name.startswith("pot_"):
                continue
            position = tuple(map(int, name.split("_")[1:]))
            ids = np.flatnonzero(model.geom_bodyid == bid)

            def parts(material):
                return ids[model.geom_matid[ids] == model.mat(material).id]

            self._pots[position] = _Pot(
                parts("food_broth")[0], parts("soup_stock")[0], parts("soup_scallion"), parts("soup_bubble")
            )
            pot = self._pots[position]
            model.geom_sameframe[[pot.surface, pot.stock, *pot.garnish, *pot.bubbles]] = 0

    def reset(self):
        for agent in self._ladles:
            self.finish(agent)
        for pot in self._pots.values():
            pot.level = 0
            self._hide_pot(pot)

    def _hide_pot(self, pot):
        self.model.geom_rgba[[pot.surface, pot.stock], 3] = 0
        self.model.geom_rgba[pot.garnish, 3] = 0
        self.model.geom_rgba[pot.bubbles, 3] = 0

    def sync(self, state):
        """Reconcile liquid levels after ItemPhysics has applied the official state."""
        for position, pot in self._pots.items():
            soup = state.objects.get(position)
            self._hide_pot(pot)
            if soup is None or soup.name != "soup":
                pot.level = 0
                continue
            pot.steaming = not soup.is_idle
            if soup.is_idle:
                pot.level = 0.79 + 0.011 * len(soup.ingredients)
                self.model.geom_rgba[pot.stock] = [0.99, 0.65, 0.25, 0.84]
            else:
                progress = 1 if soup.is_ready else min(1, soup._cooking_tick / max(soup.cook_time, 1))
                pot.level = 0.823 + 0.059 * progress
                self.model.geom_rgba[pot.surface] = [1, 0.83 + 0.17 * progress, 0.65 + 0.35 * progress, 1]
            self.model.geom_rgba[pot.garnish] = [0.33, 0.58, 0.17, 1]
        self.simmer()

    def simmer(self):
        for pot in self._pots.values():
            if pot.level:
                self._surface(pot)

    def _surface(self, pot):
        m = self.model
        t = self.data.time
        # Keep the rim of a submerged cup (z = 0.856) below the surface
        # through the last frame of scooping, before the upward stroke.
        z = pot.level - 0.018 * pot.drawn + 0.001 * sin(4 * t)
        m.geom_pos[pot.surface, 2] = self._rest[pot.surface, 2] + z - 0.875
        m.geom_pos[pot.stock, 2] = z - 0.003
        # Let sliced scallions drift with the current around the central scoop.
        ids = pot.garnish
        angles = np.arange(len(ids)) * 2.4 + 0.16 * t
        radii = 0.142 + 0.032 * np.sin(angles * 3 + t)
        m.geom_pos[ids, 0] = radii * np.cos(angles)
        m.geom_pos[ids, 1] = radii * np.sin(angles)
        m.geom_pos[ids, 2] = z + 0.001 + 0.0015 * np.sin(angles + 5 * t)
        if pot.steaming:
            ids = pot.bubbles
            index = np.arange(len(ids))
            cycle = (t * (1.05 + 0.09 * index) + 0.618 * index) % 1
            size = 0.009 * np.sin(pi * cycle)
            theta = index * 2.4 + 0.07 * t
            radii = 0.179 - 0.012 * (index % 4)
            m.geom_pos[ids, 0] = radii * np.cos(theta)
            m.geom_pos[ids, 1] = radii * np.sin(theta)
            m.geom_pos[ids, 2] = z
            m.geom_size[ids] = np.maximum(0.0001, size[:, None] * [1, 1, 0.72])
            m.geom_rgba[ids] = [1, 0.61, 0.15, 0.75]

    def set_ladle(self, agent, position, rotation):
        if agent in self._ladles:
            mocap = self._ladles[agent].mocap
            self.data.mocap_pos[mocap] = position
            mujoco.mju_mat2Quat(self.data.mocap_quat[mocap], np.asarray(rotation).flatten())

    def finish(self, agent):
        if agent not in self._ladles:
            return
        ladle = self._ladles[agent]
        self.model.geom_rgba[[ladle.liquid, *ladle.stream, *ladle.herbs, *ladle.drops], 3] = 0
        if agent in self._serving:
            position, slot = self._serving.pop(agent)
            pot = self._pots[position]
            pot.drawn = 0
            if pot.level:
                self._surface(pot)
            # A failed pour must leave the plate empty. Once a successful
            # transition commits, the loaded cylinder is 12 cm in radius.
            m = self.model
            m.geom_pos[slot["broth"]] = self._rest[slot["broth"]]
            if m.geom_contype[slot["geom"]] and np.isclose(m.geom_size[slot["geom"], 0], 0.11):
                m.geom_rgba[[slot["bowl"], slot["broth"]], 3] = 0
                m.geom_rgba[slot["dish"]] = 1

    def update(self, agent, pot, scoop, pour, bowl, slot):
        """Apply two cumulative fractions, from zero to one. Bowl is its world centre."""
        position = tuple(pot)
        if agent not in self._ladles or position not in self._pots:
            return
        self._serving[agent] = (position, slot)
        vessel = self._pots[position]
        vessel.drawn = scoop
        if vessel.level:
            self._surface(vessel)

        ladle = self._ladles[agent]
        rotation = np.empty((3, 3))
        mujoco.mju_quat2Mat(rotation.ravel(), self.data.mocap_quat[ladle.mocap])
        self._fill_ladle(ladle, rotation[2], scoop * (1 - pour))
        m = self.model
        # Inside the flared bowl the wall masks the perimeter as the soup rises.
        fill = max(0, (pour - 0.10) / 0.90)
        level = -0.007 + 0.017 * fill
        m.geom_rgba[slot["dish"]] = [1, 1, 1, 1 - min(1, 10 * pour)]
        m.geom_rgba[slot["bowl"]] = [1, 1, 1, min(1, 10 * pour)]
        m.geom_rgba[slot["broth"]] = [1, 1, 1, min(1, 12 * fill)]
        m.geom_pos[slot["broth"], 2] = self._rest[slot["broth"], 2] + level - 0.010
        if 0 < pour < 1:
            target = np.asarray(bowl) + [0, 0, level]
            self._pour(ladle, rotation.T @ (target - self.data.mocap_pos[ladle.mocap]), rotation, pour)
        else:
            m.geom_rgba[ladle.stream + ladle.drops, 3] = 0

    def _fill_ladle(self, ladle, up, fill):
        # Intersect the half-ellipsoid interior with a horizontal plane in
        # world space. As the spoon rolls, the liquid cannot exceed its low rim.
        m = self.model
        geom = ladle.liquid
        if fill <= 0:
            m.geom_rgba[[geom, *ladle.herbs], 3] = 0
            return
        r, h = 0.061, 0.047
        radial = np.hypot(up[0], up[1])
        depth = np.hypot(r * radial, h * up[2])
        offset = min(-depth * (1 - 0.93 * fill), -r * radial)
        scale = sqrt(max(0, 1 - (offset / depth) ** 2))
        major = np.array([-up[1], up[0], 0]) / radial if radial > 1e-7 else np.array([1, 0, 0])
        axes = np.column_stack((major, np.cross(up, major), up))
        m.geom_pos[geom] = up * [r * r, r * r, h * h] * (offset / depth**2)
        m.geom_size[geom] = [r * scale, r * h / depth * scale, 0.0018 * scale]
        mujoco.mju_mat2Quat(m.geom_quat[geom], axes.ravel())
        m.geom_rgba[geom] = 1
        for i, herb in enumerate(ladle.herbs):
            x, y = ((0.022, 0.007), (-0.025, 0.009), (-0.013, -0.003))[i]
            m.geom_pos[herb] = m.geom_pos[geom] + axes @ [x * scale, y * scale, 0.0019]
            m.geom_quat[herb] = m.geom_quat[geom]
            m.geom_rgba[herb] = [0.28, 0.52, 0.08, min(1, fill * 5)]

    def _pour(self, ladle, target, rotation, pour):
        # A ballistic arc in ladle-local coordinates, with a taper toward
        # the receiving surface. Propagate the leading and trailing edges.
        m = self.model
        stream = ladle.stream
        up = rotation[2]
        t = np.linspace(max(0, (pour - 0.88) / 0.12), min(1, pour / 0.12), len(stream))
        height = max(0, (LIP - target) @ up)
        points = LIP + t[:, None] * (target - LIP) + (0.82 * height * t * (1 - t))[:, None] * up
        points = np.vstack((points[0] - [0, 0.012 * max(0, 1 - t[0] * 9), 0.001], points))
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        m.geom_pos[stream] = (points[:-1] + points[1:]) / 2
        m.geom_size[stream, 0] = (0.010 - 0.004 * t) * sin(pi * pour) ** 0.34
        m.geom_size[stream, 1] = lengths / 2
        m.geom_rgba[stream] = [0.99, 0.42, 0.058, 1]
        for geom, direction in zip(stream, segments):
            mujoco.mju_quatZ2Vec(m.geom_quat[geom], direction)
        for i, geom in enumerate(ladle.drops):
            phase = (pour * 5 + i / 3) % 1
            radius, angle = 0.008 + 0.017 * phase, 2.4 * i + 3 * pour
            height = 0.045 * phase * (1 - phase)
            m.geom_pos[geom] = target + rotation.T @ [radius * cos(angle), radius * sin(angle), height]
            m.geom_rgba[geom] = [1, 0.52, 0.10, float(0.12 < pour < 0.96)]
