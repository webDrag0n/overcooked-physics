"""Validate the assembled cabinet fronts and physical locations of serving hatches."""

from pathlib import Path
import unittest

import mujoco
import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

import overcooked_physics
from overcooked_physics.geometry import CELL_SIZE, STOVE_KEY_HEIGHT, STOVE_KEY_RADIUS
from overcooked_physics.scene_assets import load_mujoco_model


SCENES = Path(overcooked_physics.__file__).parent / "scenes"
LAYOUTS = (
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "forced_coordination",
    "counter_circuit",
)


def inside_box(model, data, material, point):
    boxes = (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (model.geom_matid == model.material(material).id)
    for gid in np.flatnonzero(boxes):
        local = data.geom_xmat[gid].reshape(3, 3).T @ (point - data.geom_xpos[gid])
        if np.all(np.abs(local) <= model.geom_size[gid]):
            return True
    return False


class StationLayoutTests(unittest.TestCase):
    def test_station_layouts(self):
        for layout in LAYOUTS:
            mdp = OvercookedGridworld.from_layout_name(layout)
            model = load_mujoco_model(SCENES / f"official_{layout}.xml")
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            aisle = set(mdp.get_valid_player_positions())
            for y, row in enumerate(mdp.terrain_mtx):
                for x, tile in enumerate(row):
                    if tile == " ":
                        continue
                    with self.subTest(layout=layout, station=(x, y)):
                        body = model.body(f"{'pot' if tile == 'P' else 'tile'}_{x}_{y}")
                        open_sides = {
                            (dx, -dy)
                            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))
                            if (x + dx, y + dy) in aisle
                        }
                        for mesh in ("station_drawers", "station_pulls"):
                            ids = np.flatnonzero(
                                (model.geom_bodyid == body.id) & (model.geom_dataid == model.mesh(mesh).id)
                            )
                            self.assertEqual(len(ids), int(bool(open_sides)))
                            if len(ids):
                                offset = data.geom_xpos[ids[0], :2] - data.xpos[body.id, :2]
                                facing = tuple(np.rint(offset / np.linalg.norm(offset)))
                                self.assertIn(facing, open_sides)

                        if tile == "P":
                            # A projecting stove key can catch a bent elbow on
                            # a half-turn in the adjacent aisle.
                            on_stove = model.geom_bodyid == body.id
                            boxes = model.geom_type == mujoco.mjtGeom.mjGEOM_BOX
                            top = model.geom_pos[:, 2] + model.geom_size[:, 2]
                            keys = np.flatnonzero(on_stove & boxes & np.isclose(top, STOVE_KEY_HEIGHT))
                            self.assertEqual(len(keys), 4)
                            for gid in keys:
                                xy = model.geom_pos[gid, :2]
                                self.assertAlmostEqual(np.linalg.norm(xy), STOVE_KEY_RADIUS)
                                rot = data.geom_xmat[gid].reshape(3, 3)
                                extent = np.abs(rot[:2]) @ model.geom_size[gid]
                                self.assertLess(np.max(np.abs(xy) + extent), CELL_SIZE / 2)

                        if tile in ("O", "T", "D"):
                            # Each dispenser has one approach. Stock sits behind the
                            # pickup point so the palm can enter from that aisle.
                            mesh = {"O": "food_onion", "T": "food_tomato", "D": "food_dish"}[tile]
                            ids = np.flatnonzero(
                                (model.geom_bodyid == body.id) & (model.geom_dataid == model.mesh(mesh).id)
                            )
                            self.assertGreater(len(ids), 0)
                            self.assertEqual(len(open_sides), 1)
                            offsets = data.geom_xpos[ids, :2] - data.xpos[body.id, :2]
                            self.assertLess((offsets @ next(iter(open_sides))).max(), 0)

                        if tile == "S":
                            site = model.site(f"serve_{x}_{y}_handoff")
                            self.assertEqual(site.bodyid[0], body.id)
                            self.assertAlmostEqual(site.pos[2], 0.655)
                            self.assertAlmostEqual(np.linalg.norm(site.pos[:2]), 0.56)
                            self.assertIn(tuple(-site.pos[:2] / 0.56), open_sides)
                            end = data.site_xpos[site.id]
                            self.assertTrue(inside_box(model, data, "oak", end - [0, 0, 0.001]))
                            # Check that the tile wall really has a cutout along the slide path.
                            for centre in np.linspace(data.xpos[body.id], end, 12):
                                self.assertFalse(inside_box(model, data, "backsplash", [*centre[:2], 0.8]))
