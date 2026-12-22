"""Trajectory and scene-assisted grasp tests using headless MuJoCo."""

import unittest

import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import SoupState

from overcooked_physics import OvercookedPhysicsEnv
from overcooked_physics.arm_motion import (
    ArmPath,
    QuinticPath,
    arm_angles,
    hand_frame,
    quintic_duration,
    tool_pose,
)
from overcooked_physics.geometry import STOVE_KEY_HEIGHT, STOVE_KEY_RADIUS
from overcooked_physics.items import ItemSpec
from overcooked_physics.models.hand_model import HAND_JOINTS
from overcooked_physics.models.mecanum_model import ARM_AXES, ARM_LINK_1, ARM_LINK_2, HAND_OFFSET, HINGES


LIMITS = np.radians([ARM_AXES[name][1] for name in HINGES])


class PathTests(unittest.TestCase):
    def test_quintic_respects_speed_acceleration_and_rests(self):
        for distance in (0.0, 0.05, 1.2):
            with self.subTest(distance=distance):
                dt = 0.001
                path = QuinticPath(0.0, distance, quintic_duration(distance, 1.0, 5.0))
                points = [0.0, 0.0]
                while not path.finished:
                    points.append(path.advance(dt))
                points.extend([path.advance(dt), path.advance(dt)])
                self.assertEqual(points[-1], distance)
                speed = np.diff(points) / dt
                self.assertGreaterEqual(speed.min(), -1e-10)
                self.assertLessEqual(speed.max(), 1.0)
                self.assertLessEqual(max(abs(np.diff(speed) / dt)), 5.0)
                np.testing.assert_allclose(speed[[0, -1]], 0)

    def test_mirrored_elbow_down_round_trip(self):
        for z in (0.08, -0.10, -0.28):
            right = np.array([0.64, 0.16, z, 0.16, 0.40, 0.15])
            left = right * [1, -1, 1, 1, -1, -1]
            q = arm_angles(right, "right")
            mirrored = arm_angles(left, "left")
            np.testing.assert_allclose(mirrored, q * [1, -1, -1, 1, -1, -1, 1], atol=1e-10)
            for angles, target in ((q, right), (mirrored, left)):
                np.testing.assert_allclose(tool_pose(angles), target, atol=1e-10)
                self.assertTrue(np.all((LIMITS[:, 0] <= angles) & (angles <= LIMITS[:, 1])))
                pitch, yaw = angles[:2]
                self.assertLess(-ARM_LINK_1 * np.sin(pitch) * np.cos(yaw), 0)

    def test_unreachable_wrist_stays_inside_reach_limits(self):
        for distance in (0.0, 0.01, 2.0):
            angles = arm_angles(np.array([distance + HAND_OFFSET, 0, 0, 0, 0, 0]))
            self.assertTrue(np.isfinite(angles).all())
            reach = tool_pose(angles)[0] - HAND_OFFSET
            near, far = np.sqrt(
                ARM_LINK_1**2
                + ARM_LINK_2**2
                + 2 * ARM_LINK_1 * ARM_LINK_2 * np.cos(LIMITS[HINGES.index("elbow"), ::-1])
            )
            self.assertLess(near, reach)
            self.assertLess(reach, far)

    def test_vertical_approach_and_moving_target(self):
        for side, sign in (("right", 1), ("left", -1)):
            start = np.array([0.64, 0.16 * sign, 0.08, 0.16, 0.4 * sign, 0.15 * sign])
            end = start - [0, 0, 0.18, 0, 0, 0]
            motion = ArmPath(arm_angles(start, side), LIMITS, side)
            samples = []
            for _ in range(400):
                angles = motion.move("descend", end, 0.002, cartesian=True)
                samples.append(tool_pose(angles))
            self.assertTrue(motion.finished)
            samples = np.asarray(samples)
            fixed = [0, 1, 3, 4, 5]
            np.testing.assert_allclose(
                samples[:, fixed], np.tile(start[fixed], (len(samples), 1)), atol=1e-10
            )
            self.assertLessEqual(np.diff(samples[:, 2]).max(), 1e-10)
            np.testing.assert_allclose(samples[-1], end, atol=1e-10)
            shifted = end + [0.02, 0, 0, 0, 0, 0]
            new_pose = tool_pose(motion.move("descend", shifted, 0.002, cartesian=True))
            self.assertEqual(end[0], start[0])
            self.assertGreater(new_pose[0], end[0])
            self.assertLess(new_pose[0], shifted[0])


class ManipulationTests(unittest.TestCase):
    def setUp(self):
        self.env = OvercookedPhysicsEnv()
        self.addCleanup(self.env.close)
        self.kitchen = self.env._physics

    def test_reset_arm_pose_and_control_limits(self):
        self.env.reset()
        model, data = self.kitchen.model, self.kitchen.data
        for robot in self.kitchen.manipulation.robots.values():
            base = data.body(robot["body"]).xmat.reshape(3, 3)
            for side, arm in robot["arms"].items():
                joints = [arm["joints"][name] for name in HINGES]
                motors = arm["motors"]
                self.assertEqual(len(set(joints)), 7)
                np.testing.assert_array_equal(model.actuator_trnid[motors, 0], joints)
                np.testing.assert_allclose(model.jnt_range[joints], LIMITS, atol=1e-9)
                np.testing.assert_array_equal(model.actuator_ctrlrange[motors], model.jnt_range[joints])
                q = data.qpos[model.jnt_qposadr[joints]]
                np.testing.assert_allclose(q, arm["home"])
                for values in (q, data.ctrl[motors]):
                    self.assertTrue(np.all((LIMITS[:, 0] <= values) & (values <= LIMITS[:, 1])))
                shoulder = data.body(arm["shoulder"]).xpos
                elbow = data.body(f"{robot['name']}_{side}_forearm").xpos
                self.assertLess(elbow[2], shoulder[2])
                pose = tool_pose(q)
                grip = data.site(arm["grip"])
                np.testing.assert_allclose(grip.xpos, shoulder + base @ pose[:3], atol=1e-9)
                np.testing.assert_allclose(grip.xmat.reshape(3, 3), base @ hand_frame(*pose[3:]), atol=1e-9)

    def step(self, joint_action, callback=None):
        obs, _, _, info = self.env.step(joint_action, on_physics_step=callback)
        for result in info["skill_results"].values():
            self.assertTrue(result["success"], result)
        self.assertFalse(self.env.physical_failures)
        self.assertLess(info["physics_steps"], self.env.config["max_physics_steps_per_action"])
        return obs

    def test_first_pickup_after_opposite_turns_and_reset(self):
        initial = self.env.physics_snapshot()
        self.step(("north", "stay"))
        self.step(("west", "east"))
        commands = [self.kitchen.data.ctrl.copy()]

        def sample(tick):
            commands.append(tick["physics"]["ctrl"])

        obs = self.step(("interact", "interact"), sample)
        delta = abs(np.diff(commands, axis=0)) / self.kitchen.model.opt.timestep
        for agent in (0, 1):
            robot = obs[agent]["robot"]
            self.assertEqual(robot["last_skill_result"]["grasp_mode"], "scene_assisted")
            self.assertTrue(robot["last_skill_result"]["grasp_verified"])
            self.assertEqual(robot["hand_gestures"]["right"], "sphere")
            self.assertTrue(robot["grasp_constraint_active"])
            self.assertEqual(obs[agent]["physical_held"], "onion")
            arm = self.kitchen.manipulation.robots[agent]["arms"]["right"]
            self.assertLessEqual(delta[:, arm["motors"]].max(), 4.0 + 1e-8)
            for side, hand in self.kitchen.manipulation.robots[agent]["arms"].items():
                self.assertEqual(len(set(hand["finger_motors"])), 16)
                self.assertEqual(len(robot["finger_joint_positions"][side]), len(HAND_JOINTS))
                self.assertLessEqual(delta[:, hand["finger_motors"]].max(), 9.0 + 1e-8)
                limits = self.kitchen.model.actuator_ctrlrange[hand["finger_motors"]]
                for pose in hand["gestures"].values():
                    self.assertTrue(np.all((limits[:, 0] <= pose) & (pose <= limits[:, 1])))
        self.env.reset()
        for key, values in initial.items():
            np.testing.assert_array_equal(self.env.physics_snapshot()[key], values)

    def test_drop_sites_leave_room_for_existing_ingredients(self):
        grid = tuple(self.env.mdp.get_pot_locations()[0])
        center = self.kitchen.world_position(grid)
        task = {"target_grid": grid, "world_position": [*center, 0.85]}
        sites = []
        for index in range(3):
            point = self.kitchen.manipulation._pot_drop_target(task)
            self.assertLess(np.linalg.norm(point[:2] - center) + 0.07, 0.20)
            for other in sites:
                self.assertGreater(np.linalg.norm(other - point), 0.14)
            sites.append(point)
            self.kitchen.items.spawn(("pot_ingredient", grid, index), ItemSpec("onion", grid), point)

    def test_retract_then_turn_away_from_pot(self):
        for action in ("north", "west", "interact", "east", "north"):
            self.step((action, "stay"))
        model, data = self.kitchen.model, self.kitchen.data
        robot = model.body("robot_A").id
        on_robot = model.body_rootid[model.geom_bodyid] == robot
        on_pot = model.geom_bodyid == model.body("pot_2_0").id

        def check_clearance(_tick):
            a, b = data.contact.geom.T
            touching = (on_robot[a] & on_pot[b]) | (on_pot[a] & on_robot[b])
            self.assertFalse(touching.any(), (self.env.physics_steps, data.contact.geom[touching]))

        obs = self.step(("interact", "stay"), check_clearance)
        self.assertEqual(obs[0]["robot"]["last_skill_result"]["phase"], "clear_pot")
        self.step(("west", "stay"), check_clearance)

    def test_stove_press_tracks_the_visible_switch(self):
        pot = self.env.mdp.get_pot_locations()[0]
        self.env.state.add_object(SoupState.get_soup(pot, num_onions=3))
        self.kitchen.sync_state(self.env.state)
        for action in ("north", "east", "north"):
            self.step((action, "stay"))
        centre = self.kitchen.world_position(pot) - [0, STOVE_KEY_RADIUS]
        key = np.array([*centre, STOVE_KEY_HEIGHT])
        tip = self.kitchen.data.site("robot_A_right_index_tip")
        distances, pitches = [], []

        def sample(tick):
            robot = tick["next_observation"][0]["robot"]
            distances.append(np.linalg.norm(tip.xpos - key))
            pitches.append(robot["head_joint_positions"]["pitch"])

        self.step(("interact", "stay"), sample)
        self.assertTrue(self.env.state.objects[pot].is_cooking)
        self.assertLess(min(distances), 0.010)
        self.assertGreater(max(pitches) - pitches[0], 0.15)

    def test_dish_rim_grasp_release_and_regrasp(self):
        self.step(("south", "stay"))
        obs = self.step(("interact", "stay"))
        self.assertTrue(obs[0]["robot"]["last_skill_result"]["grasp_verified"])
        self.assertEqual(obs[0]["robot"]["hand_gestures"]["right"], "dish")
        slots = self.kitchen.items.assignments
        index = slots["held", 0]
        self.step(("west", "stay"))
        obs = self.step(("interact", "stay"))
        self.assertFalse(obs[0]["robot"]["grasp_constraint_active"])
        self.assertEqual(self.kitchen.items.assignments["counter", (0, 2)], index)
        obs = self.step(("interact", "stay"))
        self.assertEqual(obs[0]["physical_held"], "dish")
        self.assertEqual(self.kitchen.items.assignments["held", 0], index)
