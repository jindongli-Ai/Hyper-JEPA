"""P12. Check frozen P11 heads on the first plan executed by P01.

Use a separate process per run. DOWNSTREAM files inside --out are private.
The P01 DONE flag alone does not certify P12. Look for shift.json.
"""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import hyper_caps as caps, proworld_cube as cube
else:
    import hyper_caps as caps
    import proworld_cube as cube


def measure(heads, x, error, hit, gap, radii):
    """Report all first plans and those without any hit in steps 1 through 25."""
    n = len(error)
    if (x.shape != (n, 5, 6) or error.shape != (n, 5) or hit.shape != (25, n)
            or hit.dtype != bool or radii.shape != error.shape or not 0 <= gap < 1e-4
            or not all(np.isfinite(t).all() for t in (x, error, radii))
            or np.any(error < 0) or np.any(error > np.pi)):
        raise ValueError("Invalid P12 replay or initial frame alignment")
    subset = ~hit.any(0)
    result = dict(n=n, gap=gap, mean_error=float(error.mean()), nonhit=int(subset.sum()),
                  on_shell=float((abs(radii - 4) < .001).mean()))
    for name in ("horizon", "conditional"):
        h = {key: np.array(value) for key, value in heads[name]["head"].items()}
        q = np.minimum(np.pi, h["scale"] * caps.predict(h, x))
        if not np.isfinite(q).all() or np.any(q < 0):
            raise ValueError("Invalid calibrated widths")
        good = (error <= q).all(1)
        result[name] = [int(good.sum()), int(good[subset].sum()),
                        float(q.mean()), (error <= q).sum(0).tolist()]
    return result


def verify(out, reference):
    """Record full and prefix reproducibility separately from physical validity."""
    report = {}
    with np.load(out / "cases.npz") as y, np.load(reference / "cases.npz") as z:
        for key in ("episodes", "starts", "goals", "initial"):
            np.testing.assert_allclose(y[key], z[key], atol=1e-10, rtol=0)
        n = len(y["episodes"])
        diff = abs(y["distances"] - z["distances"])
        cube.require(diff.shape == (50, n) and np.isfinite(diff).all(), "Reference mismatch")
        for limit in (25, 50):
            term = y["terminated"][:limit] != z["terminated"][:limit]
            delta = diff[:limit]
            report[f"reference_{limit}"] = dict(
                same=int(((delta <= 1e-6) & ~term).all(0).sum()), max_m=float(delta.max()),
                flags=int(term.sum()))
        if n == 2:
            cube.require(report["reference_25"]["same"] == n, "Unmatched smoke test prefix")
    return report


@contextmanager
def observer(ev, heads, n, out, state, *, sampling=None):
    import torch

    load, original = ev.load_policy_model, ev.evaluate_from_dataset_with_progress
    criterion = ev.HyperbolicJEPA.criterion
    starts, images, actions, hit = [], [], [], []

    def remember(cfg, *a, **kw):
        state["transform"] = ev.img_transform(cfg)
        state["model"] = load(cfg, *a, **kw)
        return state["model"]

    def score(model, info):
        if not actions and state["round"] % 30 == 0:
            starts.append(info["predicted_hyp_emb"][0, 0, 0, 1:].detach().cpu().numpy())
        state["round"] += 1
        if state["round"] % 300 == 0:
            print("P12_PROGRESS", state["round"], flush=True)
        return criterion(model, info)

    @torch.inference_mode()
    def check(dataset):
        model = state["model"]
        raw = dataset.get_col_data("action")
        scaler = ev.preprocessing.StandardScaler().fit(raw[~np.isnan(raw).any(1)])
        a = scaler.transform(np.stack(actions, 1).reshape(-1, 5)).reshape(n, 5, 25).astype("float32")
        cube.require(len(starts) == n and len(images) == 6 and np.isfinite(a).all(), "P12 inputs")
        obs = torch.stack([state["transform"](np.ascontiguousarray(v[i]))
                           for i in range(n) for v in images]).reshape(n, 6, 3, 224, 224).cuda()
        pred = model.rollout({"pixels": obs[:, None, :1]}, torch.from_numpy(a).cuda()[:, None])
        path = caps.directions(pred["predicted_hyp_emb"][:, 0, :, 1:].cpu().numpy())
        truth = model.encode({"pixels": obs})["hyp_emb"][:, 1:, 1:]
        target = caps.directions(truth.cpu().numpy())
        error = caps.angle(path[:, 1:], target)
        gap = float(caps.angle(path[:, 0], caps.directions(np.stack(starts))).max())
        k = model.manifold.curvature.double().sqrt()
        r = torch.asinh(k * truth.double().norm(dim=-1)) / k
        x = caps.features(path, a)
        state["result"] = measure(heads, x, error, np.stack(hit), gap, r.cpu().numpy())
        np.savez(out / "private.npz", features=x, error=error, nonhit=~np.stack(hit).any(0),
                 delta=(target - path[:, 1:]).astype(np.float32))
        print("P12_MEASURED", state["result"], flush=True)

    def run(world, dataset, **kw):
        step, move = world.step, world.envs.step
        state["round"] = 0

        def frame():
            images.append(np.asarray(world.infos["pixels"][:, -1]).copy())

        def act(action, *a, **kwargs):
            if len(actions) < 25:
                actions.append(np.array(action, copy=True).reshape(n, 5))
            return move(action, *a, **kwargs)

        def tick():
            if not hit:
                frame()
            step()
            if len(hit) < 25:
                hit.append(np.asarray(world.terminateds, dtype=bool).copy())
                cube.require(len(actions) == len(hit), "One action per environment step")
                if len(hit) % 5 == 0:
                    frame()

        world.step, world.envs.step = tick, act
        try:
            ctx = nullcontext() if sampling is None else sampling(world.policy.solver)
            with ctx:
                result = original(world, dataset, **kw)
            # No extra inference while CEM is still in the loop.
            check(dataset)
            return result
        finally:
            world.step, world.envs.step = step, move

    ev.load_policy_model, ev.HyperbolicJEPA.criterion = remember, score
    ev.evaluate_from_dataset_with_progress = run
    try:
        yield
    finally:
        ev.load_policy_model, ev.HyperbolicJEPA.criterion = load, criterion
        ev.evaluate_from_dataset_with_progress = original


def evaluate(args, *, sampling=None):
    """Run the same physical audit and P12 observations with optional sampling."""
    state = {}
    heads = json.loads(args.heads.read_text())
    argv, old_path = sys.argv, sys.path[:]
    try:
        sys.path.insert(0, str(args.src.resolve()))
        import eval_hyperbolic as ev

        file = Path(ev.swm.data.utils.get_cache_dir()) / "p01/public_state.ckpt"
        cube.require(heads["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
                     == "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612",
                     "P01 and P11 weights")
        sys.argv = [argv[0], "--src", str(args.src), "--seed", "42",
                    "--count", str(args.count), "--out", str(args.out)]
        with observer(ev, heads, args.count, args.out, state, sampling=sampling):
            cube.main()
    finally:
        sys.argv, sys.path[:] = argv, old_path
    cube.require(state["round"] == 60 * args.count, "CEM budget")
    state["result"].update(verify(args.out, args.reference))
    with (args.out / "shift.json").open("x") as f:
        json.dump(state["result"], f, allow_nan=False)
    return state["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("src", "out", "heads", "reference"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--count", type=int, required=True, choices=(2, 50))
    args = parser.parse_args()
    print("P12_COMPLETE", args.count, evaluate(args))


if __name__ == "__main__":
    main()
