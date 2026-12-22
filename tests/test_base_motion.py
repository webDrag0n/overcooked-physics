"""Chassis command and navigation checks without an OpenGL context."""

import unittest

import mujoco
import numpy as np
from overcooked_ai_py.mdp.actions import Action, Direction

from overcooked_physics import OvercookedPhysicsEnv
from overcooked_physics.physics import angle_error


class BaseMotionTests(unittest.TestCase):
    def setUp(self):
        self.env = OvercookedPhysicsEnv()
        self.addCleanup(self.env.close)
        self.base = self.env._physics

    def test_command_ramps_and_reset(self):
        east, _ = self.env.mdp.get_state_transition(self.env.state, (Direction.EAST, Action.STAY))
        dt = self.base.model.opt.timestep
        for loaded, linear, angular in ((False, 3.2, 7.5), (True, 1.0, 2.0)):
            with self.subTest(loaded=loaded):
                self.env.reset()
                self.base.manipulation.robots[0]["grasped"] = loaded
                # Hold the measured state fixed to isolate the controller's
                # response to a step input followed by a stop.
                samples = [np.zeros(3)]
                for target in [east] * 60 + [self.env.state] * 60:
                    self.base.drive(target)
                    samples.append(self.base._drive_velocity[0].copy())
                rates = np.diff(samples, axis=0) / dt
                self.assertLessEqual(np.linalg.norm(rates[:, :2], axis=1).max(), linear + 1e-8)
                self.assertLessEqual(np.abs(rates[:, 2]).max(), angular + 1e-8)
                self.assertGreater(samples[60][0], 0)
                self.assertLess(samples[60][2], 0)
                self.assertLess(np.linalg.norm(samples[-1]), np.linalg.norm(samples[60]))
                self.env.reset()
                np.testing.assert_array_equal(self.base._drive_velocity, 0)

    def test_half_turn_keeps_direction_across_angle_wrap(self):
        south, _ = self.env.mdp.get_state_transition(self.env.state, (Direction.SOUTH, Action.STAY))
        start = self.base.model.jnt_qposadr[self.base.joints[0]] + 3
        rates = []
        for noise in (0.001, -0.001, 0.001, -0.001):
            yaw = np.pi / 2 + noise
            self.base.data.qpos[start : start + 4] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mujoco.mj_forward(self.base.model, self.base.data)
            self.base.drive(south)
            rates.append(self.base._drive_velocity[0, 2])
        self.assertTrue(np.all(np.diff(rates) > 0))

    def test_turn_and_reverse_settle_in_the_current_action(self):
        for action in (Direction.EAST, Direction.WEST):
            _, _, _, info = self.env.step((action, Action.STAY))
            self.assertTrue(info["skill_results"][0]["success"])
            self.assertLess(info["physics_steps"], self.env.config["max_physics_steps_per_action"])
            goal = self.base.target_yaw(0, self.env.state)
            self.assertLess(abs(angle_error(goal, self.base.robot_yaw(0))), 0.06)
