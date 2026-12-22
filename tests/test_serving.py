"""Exercise a complete two-handed ladle stroke and window handoff in MuJoCo."""

import unittest

import mujoco
import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import SoupState

from overcooked_physics import OvercookedPhysicsEnv


class ServingTests(unittest.TestCase):
    def setUp(self):
        env = OvercookedPhysicsEnv()
        self.addCleanup(env.close)
        sim = env._physics
        pot = env.mdp.get_pot_locations()[0]
        soup = SoupState.get_soup(pot, num_onions=3)
        soup.auto_finish()
        env.state.add_object(soup)
        sim.sync_state(env.state)

        self.env, self.sim, self.pot = env, sim, pot

    def test_scoop_pour_and_deliver(self):
        env, sim, pot = self.env, self.sim, self.pot
        arms = sim.manipulation.robots[0]["arms"]
        joints = [joint for arm in arms.values() for joint in arm["joints"].values()]
        indices = sim.model.jnt_qposadr[joints]
        low, high = sim.model.jnt_range[joints].T

        def shell(side, link, mesh):
            body = sim.model.body(f"robot_A_{side}_{link}").id
            candidates = sim.model.geom_bodyid == body
            return np.flatnonzero(candidates & (sim.model.geom_dataid == sim.model.mesh(mesh).id)).item()

        shells = [
            (shell(side, "upper_arm", "bot_upper"), shell(side, "forearm", "bot_fore")) for side in arms
        ]

        def act(action, callback=None):
            def check_motion(tick):
                q = sim.data.qpos[indices]
                self.assertTrue(np.all((q >= low) & (q <= high)))
                for upper, fore in shells:
                    gap = mujoco.mj_geomDistance(sim.model, sim.data, upper, fore, 0.10, None)
                    self.assertGreater(gap, 0.035)
                if callback:
                    callback(tick)

            obs, _, _, info = env.step((action, "stay"), on_physics_step=check_motion)
            result = info["skill_results"][0]
            self.assertTrue(result["success"], result)
            self.assertFalse(env.physical_failures)
            return obs[0], result

        for action in ("south", "interact", "north", "east", "north"):
            act(action)
        index = sim.items.assignments["held", 0]
        poses = []
        tool = sim.model.body("robot_A_ladle").mocapid[0]
        stream = sim.model.geom("robot_A_ladle_jet_3")
        surface = sim.model.geom(sim.items.pot_surfaces[pot])
        full_level = float(surface.pos[2])

        def sample(tick):
            robot = tick["next_observation"][0]["robot"]
            skill = robot["active_skill"]
            if skill is None:
                return
            self.assertTrue(robot["grasp_constraint_active"])
            centre = tick["physics"]["mocap_pos"][tool]
            poses.append((skill["scoop"], skill["pour"], *centre))
            if 0.3 < skill["pour"] < 0.7:
                self.assertEqual(skill["scoop"], 1)
                self.assertEqual(robot["hand_gestures"], {"left": "handle", "right": "dish"})
                self.assertGreater(stream.rgba[3], 0)
                self.assertLess(surface.pos[2], full_level)
                self.assertEqual(env.state.players[0].held_object.name, "dish")

        obs, result = act("interact", sample)
        self.assertEqual((result["scoop"], result["pour"]), (1, 1))
        self.assertEqual(obs["physical_held"], "soup")
        self.assertEqual(sim.items.assignments["held", 0], index)
        self.assertEqual(stream.rgba[3], 0)
        self.assertEqual(surface.rgba[3], 0)
        self.assertNotIn(pot, env.state.objects)
        samples = np.array(poses)
        self.assertTrue(np.all(np.diff(samples[:, :2], axis=0) >= 0))
        distance = np.linalg.norm(samples[:, 2:4] - sim.world_position(pot), axis=1)
        depth = samples[:, 4]
        self.assertTrue(np.any((distance < 0.10) & (depth < 0.87)))
        # The 6.5 cm ladle must clear the rim on both traversals.
        self.assertGreater(depth[(distance > 0.19) & (distance < 0.30)].min(), 1.00)
        for action in ("south", "east", "south"):
            act(action)

        site = sim.data.site("serve_3_3_handoff").xpos.copy()
        crossings = []

        def window(tick):
            skill = tick["next_observation"][0]["robot"]["active_skill"]
            if skill and skill["handoff"] > 0:
                self.assertEqual(tick["reward"], 0)
                self.assertFalse(tick["next_observation"][0]["robot"]["grasp_constraint_active"])
                crossings.append(sim.manipulation.object_position(("counter", (3, 3))))

        _, result = act("interact", window)
        self.assertEqual(result["handoff"], 1)
        self.assertGreater(np.linalg.norm(crossings[0] - crossings[-1]), 0.5)
        np.testing.assert_allclose(crossings[-1], site + [0, 0, 0.018], atol=0.002)
        self.assertEqual(env.episode_score(), 20)
        self.assertNotIn(("counter", (3, 3)), sim.items.assignments)
        self.assertFalse(sim.items.delivering)

    def test_interrupted_pour_and_handoff_are_retryable(self):
        env, sim = self.env, self.sim
        limit = env.config["max_physics_steps_per_action"]

        def interrupt(budget, phase, held, progress):
            env.config["max_physics_steps_per_action"] = budget
            obs, score, done, info = env.step(("interact", "stay"))
            env.config["max_physics_steps_per_action"] = limit
            result = info["skill_results"][0]
            self.assertEqual(result["failure_reason"], "manipulation_step_budget_exhausted")
            self.assertEqual(result["phase"], phase)
            self.assertTrue(0 < result[progress] < 1)
            self.assertFalse(done)
            self.assertEqual(score, 0)
            self.assertEqual(obs[0]["physical_held"], held)
            self.assertEqual(env.state.players[0].held_object.name, held)
            self.assertTrue(obs[0]["robot"]["grasp_constraint_active"])
            self.assertFalse(sim.items.delivering)

        for action in ("south", "interact", "north", "east", "north"):
            env.step((action, "stay"))
        interrupt(2470, "pour", "dish", "pour")
        self.assertEqual(sim.model.geom("robot_A_ladle_jet_2").rgba[3], 0)
        self.assertTrue(env.state.objects[self.pot].is_ready)
        for action in ("interact", "south", "east", "south"):
            env.step((action, "stay"))
        interrupt(1500, "handoff", "soup", "handoff")
        _, score, _, info = env.step(("interact", "stay"))
        self.assertEqual(info["skill_results"][0]["handoff"], 1)
        self.assertEqual(score, 20)
        self.assertFalse(env.physical_failures)
