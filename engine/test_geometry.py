"""Run python engine/test_geometry.py. PyTorch and the standard library only."""
import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .geometry import GeometryLoss
else:
    from geometry import GeometryLoss


def lorentz_dot(a, b):
    return (a[..., 1:]*b[..., 1:]).sum(-1) - a[..., 0]*b[..., 0]


class GeometryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_lorentz_and_angles_against_double_reference(self):
        for c in (0.25, 1.0, 2.0):
            model = GeometryLoss(dim=7, curvature=c)
            model.head = nn.Identity()
            x, y, g = torch.randn(3, 20, 7)
            p, q, r = (model.project(z).double() for z in (x, y, g))
            torch.testing.assert_close(lorentz_dot(p, p),
                                       torch.full_like(p[:, 0], -1/c), atol=1e-5, rtol=1e-5)
            ref = torch.acosh(-c*lorentz_dot(p, q)) / math.sqrt(c)
            torch.testing.assert_close(model.distance(x,y).double(), ref,
                                       atol=2e-5, rtol=2e-5)
            # Independent tangent projection, using the ambient Lorentz metric.
            u = q + c * lorentz_dot(p, q)[:, None] * p
            v = r + c * lorentz_dot(p, r)[:, None] * p
            expected = lorentz_dot(u, v) / (lorentz_dot(u, u)*lorentz_dot(v, v)).sqrt()
            observed = F.cosine_similarity(model._ray(p, q), model._ray(p, r))
            torch.testing.assert_close(observed, expected, atol=2e-5, rtol=2e-5)

    def test_contrastive_time_axis_and_planning(self):
        for geom in ("hyperbolic", "euclidean"):
            m = GeometryLoss(dim=8, geometry=geom)
            x, y = torch.randn(2, 5, 3, 8)
            out = m(x, y)
            d = m.distance(x[:, None], y[None, :])
            labels = torch.arange(5)
            ref = 0
            for z in (-d / m.temperature).unbind(-1):
                ref += (F.cross_entropy(z, labels)+F.cross_entropy(z.T, labels))/6
            torch.testing.assert_close(out["ctr"], ref)
            torch.testing.assert_close(out["pred"], m.distance(x, y).square().mean())
            goal = torch.randn(5, 8)
            costs = m.planning_cost(x[:, None].expand(-1, 7, -1, -1), goal)
            self.assertEqual(tuple(costs.shape), (5, 7))
            s = m.distance(x, goal[:, None]).square()
            ref = s[:, -1]+0.35*s.amin(-1)+0.15*s.mean(-1)
            torch.testing.assert_close(costs[:, 0], ref)
            torch.testing.assert_close(m.planning_cost(x, goal), ref)

    def test_forward_abstain_reverse(self):
        for geom in ("hyperbolic", "euclidean"):
            m = GeometryLoss(dim=2, geometry=geom)
            m.head = nn.Identity()
            p = torch.zeros(3, 2)
            q = torch.tensor([[1.,0.], [0.,4.], [-1.,0.]])
            g = torch.tensor([[3.,0.]]).expand(3, -1)
            order = torch.tensor([1,0,-1])
            out = m(p, q, p, q, g, order)
            self.assertAlmostEqual(out["cone"].item(), 0.)
            self.assertAlmostEqual(out["coverage"].item(), 2/3)
            # Reverse distance only, never require reversal of physical controls.
            bad = m(p, q, p, q, g, -order)
            self.assertGreater(bad["progress"].item(), 0.)
            self.assertGreater(bad["angle"].item(), 0.)
            rev = m(p, q, p, q, g, -torch.ones(3))
            self.assertEqual(rev["angle"].item(), 0.)
            zero = m(p, q, p, q, g, torch.zeros(3))
            self.assertEqual(zero["cone"].item(), 0.)
            torch.testing.assert_close(zero["loss"], m(p, q)["loss"])
            torch.testing.assert_close(zero["loss"], zero["pred"]+0.03*zero["ctr"])
            torch.testing.assert_close(bad["loss"], zero["loss"]+0.02*bad["cone"])

    def test_coincident_and_extreme(self):
        for geom in ("hyperbolic", "euclidean"):
            m = GeometryLoss(dim=3, geometry=geom)
            m.head = nn.Identity()
            x = torch.tensor([[0.,0.,0.], [1.,0.,0.], [1e5,0.,0.]], requires_grad=True)
            d = m.distance(x, x)
            torch.testing.assert_close(d, torch.zeros_like(d))
            out = m(x, x, x, x, x)
            self.assertEqual(out["angle"].item(), 0.)
            self.assertAlmostEqual(out["progress"].item(), m.margin)
            (out["loss"] + d.sum()).backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_amp_and_gradients(self):
        devices = ["cpu"]
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            devices.append("cuda")
        for dev in devices:
            for geom in ("hyperbolic", "euclidean"):
                m = GeometryLoss(dim=16, geometry=geom).to(dev)
                x = torch.randn(5, 8, 16, device=dev, dtype=torch.bfloat16,
                                requires_grad=True)
                with torch.autocast(device_type=dev, dtype=torch.bfloat16):
                    out = m(*x.unbind())
                    self.assertTrue(all(t.dtype == torch.float32 for t in out.values()))
                    plan = m.planning_cost(x, x[:, 0])
                self.assertEqual(plan.dtype, torch.float32)
                (out["loss"] + plan.mean()).backward()
                for t in (x, *m.parameters()):
                    self.assertIsNotNone(t.grad)
                    self.assertTrue(torch.isfinite(t.grad).all())
                self.assertGreater(x.grad.abs().sum().item(), 0.)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
