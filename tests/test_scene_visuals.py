"""Offline checks for the official kitchen scenes. No OpenGL context is needed."""

import unittest

import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState

from overcooked_physics import OvercookedPhysicsEnv
from overcooked_physics.scene_assets import flatten_scene


def visible_items(kitchen):
    model = kitchen.model
    return [
        model.mesh(model.geom_dataid[gid]).name
        for slot in kitchen.items.slots
        for gid in slot["visuals"]
        if model.geom_rgba[gid, 3] > 0
    ]


class SceneVisualTests(unittest.TestCase):
    def test_scene_assets_and_contacts(self):
        layouts = (
            "cramped_room",
            "asymmetric_advantages",
            "coordination_ring",
            "forced_coordination",
            "counter_circuit",
        )
        for layout in layouts:
            with self.subTest(layout=layout):
                env = OvercookedPhysicsEnv(layout_name=layout)
                kitchen = env._physics
                model = kitchen.model
                self.assertEqual(set(kitchen.items.pot_surfaces), set(env.mdp.get_pot_locations()))
                for name in ("oak", "quartz", "steel_brushed", "official_floor", "food_broth"):
                    material = model.material(name).id
                    self.assertIn(material, model.geom_matid, name)
                    self.assertTrue(np.any(model.mat_texid[material] >= 0), name)

                # Geometry mass is only available before MuJoCo combines body inertias.
                meshes = flatten_scene(kitchen.scene_file).findall(".//geom[@mesh]")
                families = {geom.get("mesh").split("_")[0] for geom in meshes}
                self.assertTrue({"bot", "station", "food"} <= families)
                for geom in meshes:
                    for attribute in ("mass", "contype", "conaffinity"):
                        self.assertEqual(float(geom.get(attribute, "nan")), 0, (geom.attrib, attribute))
                env.close()

    def test_task_driven_face_screen(self):
        env = OvercookedPhysicsEnv()
        self.addCleanup(env.close)
        kitchen = env._physics
        mesh_names = {kitchen.model.mesh(index).name for index in range(kitchen.model.nmesh)}
        self.assertIn("bot_screen", mesh_names)
        self.assertNotIn("bot_cap", mesh_names)
        self.assertNotIn("bot_visor", mesh_names)

        robot = kitchen.manipulation.robots[0]
        velocities = np.zeros((2, 3))
        cases = (
            ({"operation": "pickup", "phase": "approach"}, "curious"),
            ({"operation": "place", "phase": "descend"}, "careful"),
            ({"operation": "fill", "phase": "pour"}, "focused"),
            ({"operation": "cook", "phase": "press"}, "content"),
            ({"operation": "place", "phase": "handoff", "serve": True}, "happy"),
        )
        for task, expected in cases:
            with self.subTest(task=task["operation"], expression=expected):
                robot["active"] = task
                kitchen.expressions.update(kitchen.manipulation.robots, velocities, 0.002)
                self.assertEqual(kitchen.expressions.expression(0), expected)

        robot["active"] = None
        robot["last_result"] = {"success": True}
        kitchen.expressions.update(kitchen.manipulation.robots, velocities, 0.002)
        self.assertEqual(kitchen.expressions.expression(0), "happy")
        robot["last_result"] = {"success": False}
        kitchen.expressions.update(kitchen.manipulation.robots, velocities, 0.002)
        self.assertEqual(kitchen.expressions.expression(0), "sad")

    def test_reused_item_slot(self):
        env = OvercookedPhysicsEnv()
        self.addCleanup(env.close)
        kitchen, player = env._physics, env.state.players[0]
        used_slots = set()
        for name in ("onion", "tomato", "dish"):
            if player.has_object():
                player.remove_object()
            player.set_object(ObjectState(name, player.position))
            kitchen.sync_state(env.state)
            self.assertEqual(visible_items(kitchen), [f"food_{name}"])
            index = kitchen.items.assignments["held", 0]
            used_slots.add(index)
            slot = kitchen.items.slots[index]
            self.assertEqual(kitchen.model.geom_contype[slot["geom"]], 1)
            self.assertEqual(kitchen.model.geom_rgba[slot["geom"], 3], 0)
        self.assertEqual(len(used_slots), 1)
        env.reset()
        self.assertEqual(visible_items(kitchen), [])
        self.assertEqual(kitchen.model.geom_contype[slot["geom"]], 0)

    def test_cook_and_serve(self):
        env = OvercookedPhysicsEnv()
        self.addCleanup(env.close)
        kitchen = env._physics
        pos = env.mdp.get_pot_locations()[0]
        surface = kitchen.model.geom(kitchen.items.pot_surfaces[pos])
        progress = kitchen.model.geom(kitchen.pot_geoms[pos][5])
        soup = SoupState.get_soup(pos, num_onions=3)
        env.state.add_object(soup)
        kitchen.sync_state(env.state)
        self.assertEqual(surface.rgba[3], 0)
        self.assertEqual(visible_items(kitchen), ["food_onion"] * len(soup.ingredients))

        soup.begin_cooking()
        soup.cook()
        kitchen.sync_state(env.state)
        self.assertEqual(visible_items(kitchen), [])
        self.assertEqual(surface.rgba[3], 1)
        cooking_color = surface.rgba.copy()
        self.assertAlmostEqual(progress.size[0], 0.20 / soup.cook_time)
        soup.auto_finish()
        kitchen.sync_state(env.state)
        self.assertFalse(np.array_equal(surface.rgba, cooking_color))
        self.assertAlmostEqual(progress.size[0], 0.20)
        self.assertGreater(progress.rgba[1], progress.rgba[0])

        env.state.players[0].set_object(env.state.remove_object(pos))
        kitchen.sync_state(env.state)
        self.assertCountEqual(visible_items(kitchen), ["food_bowl", "food_broth"])
        self.assertEqual(surface.rgba[3], 0)
        self.assertAlmostEqual(progress.size[0], 0.001)
