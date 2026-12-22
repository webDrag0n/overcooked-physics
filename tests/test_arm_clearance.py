"""Check rendered arm geometry even for adjacent bodies excluded by MuJoCo."""

import unittest

import mujoco
import numpy as np

from overcooked_physics import OvercookedPhysicsEnv


def shell_parts(model, body):
    index = model.body(body).id
    return np.flatnonzero((model.geom_bodyid == index) & (model.geom_rgba[:, 3] > 0))


class ElbowClearanceTests(unittest.TestCase):
    def test_full_flexion_sweep(self):
        env = OvercookedPhysicsEnv()
        self.addCleanup(env.close)
        model, data = env._physics.model, env._physics.data
        for side in ("left", "right"):
            prefix = f"robot_A_{side}"
            upper = shell_parts(model, f"{prefix}_upper_arm")
            lower = shell_parts(model, f"{prefix}_forearm")
            for name, parts in (("upper", upper), ("fork", upper), ("tongue", lower), ("fore", lower)):
                self.assertIn(model.mesh(f"bot_{name}").id, model.geom_dataid[parts])
            joint = model.joint(f"{prefix}_elbow_joint")
            self.assertTrue(joint.limited[0])
            np.testing.assert_allclose(np.degrees(joint.range), [5, 130], atol=1e-6)
            # Relative link poses depend only on elbow flexion. Test the
            # housings, end rings, fasteners, fork and moving insert explicitly.
            for angle in np.linspace(*joint.range, 126):
                data.qpos[joint.qposadr[0]] = angle
                mujoco.mj_forward(model, data)
                gap, a, b = min(
                    (mujoco.mj_geomDistance(model, data, i, j, 0.10, None), i, j)
                    for i in upper
                    for j in lower
                )
                self.assertGreater(gap, 0.0002, (side, np.degrees(angle), a, b))
                hulls = [model.geom(f"{prefix}_{link}_geom").id for link in ("upper_arm", "forearm")]
                self.assertGreater(mujoco.mj_geomDistance(model, data, *hulls, 0.1, None), 0.008)
