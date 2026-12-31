"""CPU integration tests with real MuJoCo data bindings and a miniature task.

These verify the reset and evaluation protocol without OGBench's assets or
renderer. They are not a substitute for running env_eval.py on the real NPZ.
"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import mujoco
except ImportError:
    mujoco = None

if __package__:
    from . import env_eval
else:
    import env_eval


XML = """
<mujoco>
 <worldbody>
  <body><freejoint name="object_joint_0"/><geom type="sphere" size=".01"/></body>
  <body><joint type="slide" name="drawer_slide"/><geom type="sphere" size=".01"/></body>
  <body><joint type="slide" name="window_slide"/><geom type="sphere" size=".01"/></body>
  <body mocap="true"><geom type="sphere" size=".01"/></body>
  <site name="drawer_handle_center_target"/>
  <site name="window_handle_center_target"/>
 </worldbody>
</mujoco>
"""


class StubTask:
    _mode, _visualize_info, _terminate_at_goal = "task", False, True
    _num_cubes, _cube_target_mocap_ids = 1, [0]
    action_space = SimpleNamespace(low=-np.ones(5), high=np.ones(5), shape=(5,))

    def __init__(self, task):
        self.scene = task == "scene"
        self.unwrapped = self
        self._model = mujoco.MjModel.from_xml_string(XML)
        self._data = mujoco.MjData(self._model)

    def reset(self, seed, options):
        assert options == {"task_id": 1}
        self._data.time = 77.

    def set_state(self, pos, vel, buttons=None):
        self._data.qpos[:] = pos
        self._data.qvel[:] = vel
        if self.scene:
            self._cur_button_states = buttons.copy()
        mujoco.mj_forward(self._model, self._data)

    def pre_step(self):
        assert self._data.time == 0.

    def _compute_successes(self):
        xyz = self._data.qpos[:3]
        cubes = [np.linalg.norm(xyz-self._data.mocap_pos[0]) < 1e-5]
        if not self.scene:
            return cubes
        buttons = self._cur_button_states == self._target_button_states
        drawer = abs(self._data.qpos[7] - self._target_drawer_pos) < 1e-5
        window = abs(self._data.qpos[8] - self._target_window_pos) < 1e-5
        return cubes, buttons, drawer, window

    def compute_observation(self):
        return np.full((2, 2, 3), round(100*self._data.qpos[0]), np.uint8)

    def step(self, a):
        self._data.qpos[0] += a[0] * .01
        self._data.qpos[7] -= a[1] * .001
        self._data.qpos[8] += a[2] * .001
        if self.scene and self._data.qpos[0] > .399:
            self._cur_button_states[:] = [1, 0]
        success = env_eval._at_goal(self, self.scene)
        return self.compute_observation(), 0., success, False, {
            "success": success, "secret": self._data.qpos.copy()}

    def close(self):
        pass


@unittest.skipUnless(mujoco is not None, "MuJoCo required")
class TestEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "visual-scene-play-v0.npz"
        n = 70
        ids = np.arange(n)
        self.pos = np.zeros((n, 9))
        self.pos[:, 3] = 1
        self.pos[:, 0] = ids * .01
        self.pos[:, 7] = -ids * .001
        self.pos[:, 8] = ids * .001
        obs = np.broadcast_to(ids[:, None, None, None], (n, 2, 2, 3)).astype(np.uint8)
        np.savez_compressed(self.path, observations=obs, actions=np.ones((n, 5)), terminals=ids == n-1,
                            qpos=self.pos, qvel=np.ones((n, 8)),
                            button_states=np.stack([ids >= 40, ids < 40], axis=-1))
        stub = patch.object(env_eval, "_env", StubTask)
        stub.start()
        self.addCleanup(stub.stop)

    def test_scene(self):
        sim = env_eval.ReplayEnv(self.path, split="all")
        row = sim.windows(1)[0]
        obs, goal = sim.reset(row)
        self.assertEqual(sim.reset_mae, 0)
        self.assertFalse(sim.initial_success)
        self.assertEqual(int(goal[0, 0, 0])-int(obs[0, 0, 0]), 50)
        b = sim._base
        np.testing.assert_array_equal(b._cur_button_states, [0, 1])
        np.testing.assert_array_equal(b._target_button_states, [1, 0])
        self.assertAlmostEqual(b._target_drawer_pos, self.pos[row["goal"], 7])
        self.assertAlmostEqual(b._target_window_pos, self.pos[row["goal"], 8])
        np.testing.assert_allclose(b._data.qpos, self.pos[row["start"]])
        np.testing.assert_allclose(b._data.mocap_pos[0], self.pos[row["goal"], :3])
        r = env_eval.check_window(sim, row, "replay", 100)
        self.assertTrue(r["success"])
        self.assertEqual((r["steps"], r["last_rgb_mae"]), (50, 0.))
        with self.assertRaises(RuntimeError):
            sim.step(np.ones(5))
        with self.assertRaises(ValueError):
            sim.reset(dict(row, goal=row["goal"]-2))
        sim.close()

    def test_cube_and_sharing(self):
        s = env_eval.ReplayEnv(self.path, task="cube", split="all")
        t = env_eval.ReplayEnv(self.path, shared=s)
        self.assertIs(s.ds, t.ds)
        self.assertIs(s._states, t._states)
        row = s.windows(1)[0]
        s.reset(row)
        t.reset(row)
        _, success, _, info = s.step(np.ones(5))
        self.assertFalse(success)
        self.assertNotIn("secret", info)
        self.assertNotEqual(t._base._data.qpos[0], s._base._data.qpos[0])
        self.assertTrue(env_eval.check_window(t, row, "replay", 50)["success"])
        self.assertEqual(env_eval.check_window(t, row, "random", 3)["steps"], 3)
        t.close()
        s.close()


if __name__ == "__main__":
    unittest.main()
