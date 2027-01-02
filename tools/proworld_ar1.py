"""P05. Correlate only the CEM proposal noise of one configured solver.

The pinned solver has no sampler callback. Give solve() a local torch proxy
instead of modifying torch, the installed solver, or other model RNG calls.
"""
from contextlib import contextmanager
import hashlib
import inspect
import math
from pathlib import Path
from types import FunctionType, MethodType

import torch


SOURCE_SHA = "d88c86dcd1bd1e6d89221ac22079a3efe296cc7566532de0d36605e2f1536050"


def correlate_(eps, rho):
    if not (0 <= rho < 1) or eps.ndim != 4 or eps.shape[2:] != (5, 25):
        raise ValueError("Expected five blocks of five 5D actions and 0 <= rho < 1")
    if rho:
        seq = eps.view(*eps.shape[:2], 25, 5)
        scale = math.sqrt(1 - rho * rho)
        for t in range(1, 25):
            seq[:, :, t].mul_(scale).add_(seq[:, :, t - 1], alpha=rho)
    return eps


class ProposalNoise:
    def __init__(self, solver, rho, transform=None):
        self.solver = solver
        self.rho = rho
        self.transform = transform
        self.draws = self.solves = 0
        self.source_sha = SOURCE_SHA

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *size, **kwargs):
        if size != (1, self.solver.num_samples, 5, 25) or kwargs.get("generator") is not self.solver.torch_gen:
            raise RuntimeError("Unexpected CEM random draw")
        self.draws += 1
        eps = torch.randn(*size, **kwargs)
        if self.transform is not None:
            return self.transform(eps)
        return correlate_(eps, self.rho)


@contextmanager
def correlated_sampling(solver, rho, *, transform=None):
    from stable_worldmodel.solver import CEMSolver

    if type(solver) is not CEMSolver or "solve" in vars(solver) or solver.batch_size != 1:
        raise ValueError("Expected unmodified stable-worldmodel CEMSolver, batch_size=1")
    if (solver._config.action_block, solver.horizon, solver.action_dim) != (5, 5, 25):
        raise ValueError("Unexpected action layout")
    original = inspect.unwrap(CEMSolver.solve)
    source = Path(inspect.getfile(original)).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("P05 requires the audited stable-worldmodel 0.0.6 solver")
    if transform is not None and rho != 0:
        raise ValueError("Do not combine AR1 and another proposal transform")
    noise = ProposalNoise(solver, rho, transform)
    local = FunctionType(original.__code__, dict(original.__globals__, torch=noise),
                         original.__name__, original.__defaults__, original.__closure__)

    @torch.inference_mode()
    def solve(self, *args, **kwargs):
        before = noise.draws
        result = local(self, *args, **kwargs)
        if noise.draws - before != self.n_envs * self.n_steps:
            raise RuntimeError("Unexpected candidate draw count")
        noise.solves += 1
        label = "AR1" if transform is None else "P22"
        print(label, noise.rho, "solves", noise.solves, "draws", noise.draws, flush=True)
        return result

    solver.solve = MethodType(solve, solver)
    try:
        yield noise
    finally:
        del solver.solve


def self_test():
    import gymnasium as gym
    from types import SimpleNamespace
    from stable_worldmodel.solver import CEMSolver

    class Cost:
        def get_cost(self, info, actions):
            return actions.square().mean(dim=(2, 3))

    def run(rho):
        solver = CEMSolver(Cost(), num_samples=36, topk=6, n_steps=4, seed=42)
        solver.configure(action_space=gym.spaces.Box(-1., 1., (2, 5)), n_envs=2,
                         config=SimpleNamespace(horizon=5, action_block=5))
        if rho is None:
            result = solver({})
        else:
            randn = torch.randn
            with correlated_sampling(solver, rho) as counter:
                result = solver({})
                assert torch.randn is randn and (counter.draws, counter.solves) == (8, 1)
            assert "solve" not in vars(solver)
        return result["actions"], result["var"][0], solver.torch_gen.get_state()

    base, zero, ar1, repeat = (run(rho) for rho in (None, 0, 0.8, 0.8))
    assert all(torch.equal(a, b) for a, b in zip(base, zero))
    assert all(torch.equal(a, b) for a, b in zip(ar1, repeat))
    assert torch.equal(base[2], ar1[2]) and not torch.equal(base[0], ar1[0])
    sample = torch.randn(1, 8192, 5, 25, generator=torch.Generator().manual_seed(42))
    seq = correlate_(sample, 0.8).view(-1, 25, 5)
    assert abs(seq.var().item() - 1) < 0.025
    assert abs((seq[:, 4] * seq[:, 5]).mean().item() - 0.8) < 0.03
    assert abs((seq[:, :, 0] * seq[:, :, 1]).mean().item()) < 0.03
    print("P05 parity, RNG, repeatability, variance and cross-block correlation passed")


if __name__ == "__main__":
    self_test()
