"""D07 CPU checks. Run from engine/ or with python engine/test_action_rank.py."""
import unittest
from unittest.mock import patch

import torch
from torch import nn
from train import World, action_rank


class ActionTest(unittest.TestCase):
    def test_order(self):
        class Metric:
            def project(self, x):
                return x

            def _distance(self, x, y):
                return (x - y).norm(dim=-1)

        class Toy:
            crit = Metric()
            pred = nn.Identity()

            def predict(self, z, a):
                assert torch.equal(z[:2], z[2:])
                assert torch.equal(a[:2, :-1], a[2:, :-1])
                return a[:, -1]
        z = torch.rand(2, 3, 1)
        u = torch.tensor([[[1.], [2.], [1.]], [[4.], [5.], [-1.]]])
        good = action_rank(Toy(), z, u, u[:, -1])
        bad = action_rank(Toy(), z, u, -u[:, -1])
        self.assertLess(good['action_rank'], bad['action_rank'])
        self.assertEqual(good['action_accuracy'], 1.)
        self.assertEqual(bad['action_accuracy'], 0.)

    def test_gradients(self):
        torch.manual_seed(42)
        for arm in ('hyp_graph', 'euc_graph'):
            model = World(5, arm, size=28, depth=1, pdepth=1)
            z = torch.randn(4,3,192,requires_grad=True)
            target = torch.randn(4,192,requires_grad=True)
            u = torch.rand(4,3,25)
            state = torch.get_rng_state()
            value = action_rank(model,z,u,target)
            self.assertTrue(torch.equal(state,torch.get_rng_state()))
            self.assertTrue(model.pred[0].training)
            value['action_rank'].backward()
            self.assertIsNone(target.grad)
            for grad in (z.grad,model.act[0].weight.grad):
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
            model.eval()
            self.assertEqual(action_rank(model,z,u.zero_(),target)['action_rank'],0.)
            self.assertFalse(model.pred[0].training)
            model.train()
            with patch.object(model, 'predict', side_effect=RuntimeError('mock')):
                with self.assertRaises(RuntimeError):
                    action_rank(model,z,u,target)
            self.assertTrue(model.pred[0].training)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
