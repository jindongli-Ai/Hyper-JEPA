"""CPU tests for the audit. These mocks do not test the author's policy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from tools.proworld_cube import audit


def fixture():
    envs = []
    for x in (0.04, 0.15):
        data = NS(qpos=np.array([x, 0., 0.]), qvel=np.zeros(3),
                  mocap_pos=np.zeros((1, 3)), mocap_quat=np.array([[1., 0., 0., 0.]]))
        data.joint = lambda name, obj=data: obj
        envs.append(NS(unwrapped=NS(_data=data, _cube_target_mocap_ids=[0])))
    info = dict(qpos=np.array([[e.unwrapped._data.qpos.copy()] for e in envs]),
                qvel=np.zeros((2, 1, 3)), goal_privileged_block_0_pos=np.zeros((2, 1, 3)),
                goal_privileged_block_0_quat=np.array([[[1., 0., 0., 0.]]] * 2),
                step_idx=np.array([[2], [8]]), goal_step_idx=np.array([[26], [32]]))
    world = NS(infos=info, num_envs=2, terminateds=np.zeros(2, dtype=bool), tick=0)

    def step():
        world.tick += 1
        # The second case reaches the goal once and then leaves it.
        envs[1].unwrapped._data.qpos[0] = 0.03 if world.tick == 7 else 0.1
        world.terminateds[:] = [True, world.tick == 7]

    world.step = step
    return NS(_get_unwrapped_envs=lambda w: envs), world


def evaluator(world, dataset, **kwargs):
    for _ in range(kwargs["eval_budget"]):
        world.step()
    return dict(success_rate=100., episode_successes=[True, True], first_terminated_steps=[1, 7])


class TestCube(unittest.TestCase):
    def run_case(self, field=None):
        ev, world = fixture()
        original = world.step
        if field:
            world.infos[field][1, 0] += 1
        with TemporaryDirectory() as directory:
            path = Path(directory)
            try:
                audit(ev, evaluator, world, None, path, 42, episodes_idx=[4, 4],
                      start_steps=[2, 8], goal_offset_steps=25, eval_budget=50)
            finally:
                self.assertIs(world.step, original)
            return json.loads((path / "audit.json").read_text())

    def test_ever_hit_and_initial_subset(self):
        result = self.run_case()
        self.assertEqual(result["successes"], 2)
        self.assertEqual(result["successes_from_far"], 1)
        self.assertEqual(result["initial_hits"], 1)
        self.assertEqual(result["distinct_windows"], 2)
        self.assertEqual(result["distinct_episodes"], 1)

    def test_reject_wrong_endpoint_or_missing_binding(self):
        for key in ("qpos", "qvel", "goal_privileged_block_0_pos",
                    "goal_privileged_block_0_quat", "goal_step_idx"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.run_case(key)


if __name__ == "__main__":
    unittest.main()
