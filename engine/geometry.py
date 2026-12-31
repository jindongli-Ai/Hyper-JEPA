"""Matched Lorentz / Euclidean heads for visual JEPA.

ProWorld-style objective, arXiv:2608.01926v1, Eqs. 5–23. The caller supplies
the encodings, prediction network and SIGReg. Map predictions onto the same
manifold as targets *after* the action-conditioned predictor.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class GeometryLoss(nn.Module):
    """Inputs are unprojected encoder or predictor outputs, channels last.

    direction = +1: child closer to goal, and goal-anchored cone.
    direction = -1: parent closer, distance margin only.
    direction =  0: no progress supervision (prediction and contrast remain).
    """

    def __init__(self, dim=192, geometry="hyperbolic", curvature=1.0,
                 hidden_dim=None, rho_max=4.0, temperature=0.15,
                 margin=0.03, aperture_min=0.10, aperture_max=0.95,
                 ctr_weight=0.03, cone_weight=0.02, angle_weight=1.0,
                 progress_weight=1.0):
        super().__init__()
        if geometry not in ("hyperbolic", "euclidean"):
            raise ValueError("geometry must be hyperbolic or euclidean")
        if dim < 1 or rho_max <= 0 or temperature <= 0 or curvature <= 0:
            raise ValueError("dim, rho_max, temperature, curvature must be positive")
        if not 0 <= aperture_min <= aperture_max <= math.pi:
            raise ValueError("invalid cone apertures (radians)")
        if geometry == "hyperbolic" and rho_max * math.sqrt(curvature) > 8:
            raise ValueError("radius too large for reliable fp32 Lorentz geometry")
        self.geometry = geometry
        self.dim = dim
        self.sqrt_c = math.sqrt(curvature)
        self.rho_max = rho_max
        self.temperature = temperature
        self.margin = margin
        self.aperture_min, self.aperture_max = aperture_min, aperture_max
        self.ctr_weight, self.cone_weight = ctr_weight, cone_weight
        self.angle_weight, self.progress_weight = angle_weight, progress_weight
        h = 2 * dim if hidden_dim is None else hidden_dim
        # Both arms have exactly the same parameter count and tangent clipping.
        self.head = nn.Sequential(nn.Linear(dim, h), nn.LayerNorm(h),
                                  nn.GELU(), nn.Linear(h, dim))

    def _project(self, x):
        # The module parameters should stay fp32 even in a mixed-precision run.
        u = self.head(x.float()) / math.sqrt(self.dim)
        r = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        t = r / self.rho_max
        # Analytic limit at zero avoids dropping gradients of the projection.
        u = u * torch.where(t < 1e-4, 1.0 - t.square()/3.0,
                            t.tanh() / t.clamp_min(1e-4))
        if self.geometry == "euclidean":
            return u
        theta = self.sqrt_c * torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        sinhc = torch.where(theta < 1e-4, 1.0 + theta.square()/6.0,
                            theta.sinh() / theta.clamp_min(1e-4))
        return torch.cat((theta.cosh() / self.sqrt_c, u * sinhc), dim=-1)

    def project(self, x):
        """Euclidean coordinates or Lorentz points ordered (time, space...)."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._project(x)

    def _distance(self, a, b, pairwise=False):
        """Projected points. Use the chord identity to avoid acosh(1 + tiny)."""
        if self.geometry == "hyperbolic":
            x, y = a[..., 1:], b[..., 1:]
        else:
            x, y = a, b
        if pairwise:
            spatial = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
        else:
            spatial = torch.linalg.vector_norm(x-y, dim=-1)
        if self.geometry == "euclidean":
            return spatial
        dt = (a[..., 0].unsqueeze(-1) - b[..., 0].unsqueeze(-2) if pairwise
              else a[..., 0] - b[..., 0])
        chord2 = (spatial.square() - dt.square()).clamp_min(0.0)
        # sqrt' at zero is infinite. Preserve exact zero for identical pairs.
        chord = torch.where(chord2 > 1e-12, chord2.clamp_min(1e-12).sqrt(),
                            chord2 * 1e6)
        return (2.0 / self.sqrt_c) * torch.asinh(chord * (self.sqrt_c / 2.0))

    def distance(self, x, y):
        """Pointwise, broadcastable distance on unprojected features."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._distance(self._project(x), self._project(y))

    def _ray(self, base, point):
        """Direction of log_base(point), expressed in an orthonormal frame.

        A Lorentz boost sends base to the origin. The spatial part of the
        transformed point is parallel to its log map. Subtract base first
        so repeated states give an exact zero even for non-unit curvature.
        """
        delta = point - base
        if self.geometry == "euclidean":
            return delta
        x = self.sqrt_c * base[..., 1:]
        dx = delta[..., 1:]
        factor = (x * dx).sum(-1, keepdim=True) / (1.0 + self.sqrt_c*base[..., :1])
        return dx + x * (factor - delta[..., :1])

    def _cone(self, p, q, g, direction):
        dp, dq = self._distance(p, g), self._distance(q, g)
        if direction is None:
            order = torch.ones_like(dp)
        else:
            order = direction.to(device=p.device, dtype=torch.float32)
            if order.numel() != dp.numel():
                raise ValueError("direction needs one value per progress pair")
            order = order.reshape_as(dp).sign()
        active = order.ne(0)
        n = active.float().sum().clamp_min(1.0)
        progress = (F.relu(order * (dq - dp) + self.margin) * active).sum() / n
        u, v = self._ray(p, q), self._ray(p, g)
        nu, nv = u.norm(dim=-1), v.norm(dim=-1)
        valid = (order > 0) & (nu > 1e-6) & (nv > 1e-6)
        cosine = (u * v).sum(-1) / (nu.clamp_min(1e-6) * nv.clamp_min(1e-6))
        theta = cosine.clamp(-1.0+1e-6, 1.0-1e-6).acos()
        aperture = self.aperture_min + (self.aperture_max - self.aperture_min) * (
            dp / self.rho_max).clamp(0.0, 1.0)
        angle = (F.relu(theta - aperture) * valid).sum() / n
        cone = self.angle_weight * angle + self.progress_weight * progress
        return dict(cone=cone, angle=angle, progress=progress,
                    coverage=active.float().mean())

    def forward(self, pred, target, parent=None, child=None, goal=None, direction=None):
        """Return scalar losses; add 0.06 * SIGReg(encoder_features) externally.

        pred/target: [B,D] or [B,T,D]. For T>1, contrast across the batch at
        each step. The progress triple can be [B,D] independently of T.
        Optional triples may all be omitted for predictive-only pretraining.
        """
        if pred.ndim not in (2, 3) or pred.shape != target.shape:
            raise ValueError("pred and target must match as [B,D] or [B,T,D]")
        with torch.autocast(device_type=pred.device.type, enabled=False):
            a, b = self._project(pred), self._project(target)
            if self.ctr_weight:
                if pred.ndim == 3:
                    a, b = a.transpose(0, 1), b.transpose(0, 1)
                d = self._distance(a, b, pairwise=True)
                pred_loss = d.diagonal(dim1=-2, dim2=-1).square().mean()
                logits = -d / self.temperature
                batch = pred.shape[0]
                labels = torch.arange(batch, device=pred.device).repeat(
                    pred.shape[1] if pred.ndim == 3 else 1)
                ctr = 0.5 * (
                    F.cross_entropy(logits.reshape(-1, batch), labels)
                    + F.cross_entropy(logits.transpose(-2, -1).reshape(-1, batch), labels)
                )
            else:
                pred_loss = self._distance(a, b).square().mean()
                ctr = pred_loss.new_zeros(())
            if parent is None and child is None and goal is None and direction is None:
                out = dict.fromkeys(("cone", "angle", "progress", "coverage"),
                                    pred_loss.new_zeros(()))
            else:
                if (parent is None or child is None or goal is None or
                        parent.shape != child.shape or parent.shape != goal.shape):
                    raise ValueError("parent, child and goal must have matching shapes")
                out = self._cone(self._project(parent), self._project(child),
                                 self._project(goal), direction)
            total = pred_loss + self.ctr_weight * ctr + self.cone_weight * out["cone"]
            return dict(loss=total, pred=pred_loss, ctr=ctr, **out)

    def planning_cost(self, pred, goal, beta_terminal=1.0, beta_best=0.35, beta_mean=0.15):
        """Eq. 23 on predicted [B,L,D] or [B,N,L,D] and goals [B,D]."""
        if pred.ndim not in (3, 4) or goal.shape != (pred.shape[0], pred.shape[-1]):
            raise ValueError("expected [B,L,D] or [B,N,L,D] and goals [B,D]")
        with torch.autocast(device_type=pred.device.type, enabled=False):
            g = self._project(goal)
            while g.ndim < pred.ndim:
                g = g.unsqueeze(1)
            d2 = self._distance(self._project(pred), g).square()
            return (beta_terminal * d2[..., -1] + beta_best * d2.amin(-1)
                    + beta_mean * d2.mean(-1))
