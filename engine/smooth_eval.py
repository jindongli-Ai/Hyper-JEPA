"""D06. CEM with stationary AR(1) noise across primitive action steps.

python engine/smooth_eval.py --rho 0.8 --self-test --device cpu
All other flags and the output layout follow plan_eval.py. Use a new --out.
"""
import argparse
from functools import partial
import math
from pathlib import Path
import sys

import torch

if __package__:
    from . import plan_eval as base
else:
    import plan_eval as base


def correlate_(noise, rho):
    """Filter standard normals in place, before elite scaling and clipping.

    Layout [env, candidate, horizon, BLOCK * act_dim] uses time-major blocks.
    The first step is already N(0,1). Each subsequent step has unit marginal
    variance and lag-k correlation rho**k, including across block boundaries.
    """
    if not 0 <= rho < 1 or noise.ndim != 4 or noise.size(-1) % base.BLOCK:
        raise ValueError("invalid rho or action block shape")
    if rho == 0:
        return noise
    b, n, h, d = noise.shape
    seq = noise.view(b, n, h * base.BLOCK, d // base.BLOCK)
    scale = math.sqrt(1 - rho * rho)
    for step in range(1, seq.size(2)):
        seq[:, :, step].mul_(scale).add_(seq[:, :, step - 1], alpha=rho)
    return noise


def smooth_cem(model, zh, ah, goal, low, high, generators, cfg, *, rho):
    """Mirror plan_eval._cem with only the noise transform added."""
    shape = (cfg.population, cfg.horizon, low.numel())
    mean = torch.zeros((len(zh), cfg.horizon, low.numel()), device=zh.device)
    std = torch.ones_like(mean)
    best = torch.full((len(zh),), torch.inf, device=zh.device)
    plan = mean
    finite = torch.ones((), device=zh.device, dtype=torch.bool)
    for _ in range(cfg.iterations):
        x = torch.stack([torch.randn(shape, generator=gen, device=zh.device)
                         for gen in generators])
        correlate_(x, rho)
        x[:, 0].zero_()
        x.mul_(std[:, None]).add_(mean[:, None]).clamp_(min=low, max=high)
        scores = base._scores(model, zh, ah, goal, x, cfg)
        finite = finite & torch.isfinite(scores).all()
        values, ids = scores.topk(cfg.elite, dim=1, largest=False, sorted=True)
        elite = x.gather(1, ids[..., None, None].expand(-1, -1, *x.shape[2:]))
        plan = torch.where((values[:, 0] < best)[:, None, None], elite[:, 0], plan)
        best = torch.minimum(best, values[:, 0])
        std, mean = torch.std_mean(elite, dim=1, unbiased=False)
        std = std.clamp_min(1e-4)
    if not finite.item():
        raise FloatingPointError("non-finite candidate cost; batch was not committed")
    return plan[:, :cfg.replan].contiguous(), best


def parse_extra(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--rho", type=float, default=0.8)
    extra, forwarded = parser.parse_known_args(argv)
    if not 0 <= extra.rho < 1:
        parser.error("--rho must be in [0, 1)")
    return extra.rho, forwarded


def self_test():
    """No simulator, model file or CUDA required."""
    assert parse_extra(["--task", "cube", "--rho", "0", "--count", "50"]) == (
        0.0, ["--task", "cube", "--count", "50"])
    assert parse_extra([]) == (0.8, [])
    eps = torch.randn(2, 4096, 5, base.BLOCK * 3, generator=torch.Generator().manual_seed(7))
    x = correlate_(eps.clone(), 0.8).view(-1, 5 * base.BLOCK, 3)
    assert torch.equal(x[:, 0], eps.view_as(x)[:, 0])
    assert abs(x.var().item() - 1) < 0.025
    assert abs((x[:, 1:] * x[:, :-1]).mean().item() - 0.8) < 0.025
    assert abs((x[:, base.BLOCK] * x[:, base.BLOCK - 1]).mean().item() - 0.8) < 0.04
    assert abs((x[:, :, 0] * x[:, :, 1]).mean().item()) < 0.025

    class Toy:
        def predict(self, z, a):
            return z[:, -1] + a[:, -1].view(len(a), base.BLOCK, 2).mean(1)

    cfg = argparse.Namespace(horizon=5, replan=5, population=30, iterations=4,
                             elite=4, chunk=19, cost="l2")
    dim = base.BLOCK * 2
    zh = torch.zeros(2, base.HISTORY, 2)
    ah = torch.zeros(2, base.HISTORY - 1, dim)
    goal = torch.tensor([[1.0, -0.2], [0.25, 1.0]])

    def sample(fn):
        generators = [torch.Generator().manual_seed(i) for i in (17, 19)]
        return fn(Toy(), zh, ah, goal, -torch.ones(dim), torch.ones(dim), generators, cfg)

    ref = sample(base._cem)
    zero = sample(partial(smooth_cem, rho=0.0))
    smooth = partial(smooth_cem, rho=0.8)
    first, repeat = sample(smooth), sample(smooth)
    assert all(torch.equal(a, b) for a, b in zip(ref, zero))
    assert all(torch.equal(a, b) for a, b in zip(first, repeat))
    assert not torch.equal(first[0], ref[0])
    print("D06 CPU checks passed: CLI, lag covariance, unit variance, rho=0 parity, determinism")


def main():
    rho, args = parse_extra(sys.argv[1:])
    if "--help" in args or "-h" in args:
        print("D06 extra option: --rho FLOAT in [0, 1), default 0.8; 0 recovers D01 noise.")
    if "--self-test" in args:
        torch.set_num_threads(1)
        self_test()

    # Keep the baseline CLI, manifest validation, atomic resume and simulator.
    # The CLI owns this process. Restore the original functions on every exit.
    original_run, original_cem, original_argv = base.run, base._cem, sys.argv

    def run(cfg):
        cfg.planner = "ar1"
        cfg.rho = rho
        cfg.smooth_script_sha256 = base._checkpoint_id(Path(__file__))
        return original_run(cfg)

    try:
        sys.argv = [original_argv[0], *args]
        base._cem = partial(smooth_cem, rho=rho)
        base.run = run
        base.main()
    finally:
        base.run, base._cem, sys.argv = original_run, original_cem, original_argv


if __name__ == "__main__":
    main()
