"""P15. Observe the first P01 plan and replay raw and clipped model inputs.

Run in a separate P01 process with --src SRC --reference P12_EVAL50 --out NEW_DIR.
The two NPZ files and all per-case data are private. No clipping is applied to CEM.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import hyper_caps as caps, proworld_cube as cube
else:
    import hyper_caps as caps
    import proworld_cube as cube


class Done(Exception):
    """Stop before the second solve, after collecting the complete first plan."""


def collect(ev, cfg, ref):
    load, cost = ev.load_policy_model, ev.HyperbolicJEPA.get_cost
    evaluate = ev.evaluate_from_dataset_with_progress
    state = dict(rounds=0)
    origins, pools, scores, raw, obs, loc, vel, dist, hits = ([] for _ in range(9))

    def remember(*args, **kwargs):
        state["model"] = load(*args, **kwargs)
        return state["model"]

    def observe(model, info_dict, action_candidates):
        iteration = state["rounds"] % 30 + 1
        if iteration == 1:
            origins.append(info_dict["pixels"][0, 0, 0].detach().cpu().numpy().copy())
        result = cost(model, info_dict, action_candidates)
        cube.require(action_candidates.shape == (1, 300, 5, 25) and result.shape == (1, 300), "CEM shapes")
        if iteration in (1, 15, 30):
            pools.append(action_candidates[0].detach().cpu().numpy().copy())
            scores.append(result[0].detach().cpu().numpy().copy())
        state["rounds"] += 1
        return result

    def run(world, dataset, **kw):
        np.testing.assert_array_equal(kw["episodes_idx"], ref["episodes"])
        np.testing.assert_array_equal(kw["start_steps"], ref["starts"])
        state["dataset"] = dataset
        envs = [e.unwrapped for e in ev._get_unwrapped_envs(world)]
        cube.require(len(envs) == world.num_envs == kw["eval_budget"] == 50 and kw["goal_offset_steps"] == 25, "P01")
        step, move = world.step, world.envs.step

        def capture():
            obs.append(np.asarray(world.infos["pixels"][:, -1]).copy())
            loc.append(np.stack([e._data.qpos for e in envs]))
            vel.append(np.stack([e._data.qvel for e in envs]))

        def act(action, *args, **kwargs):
            raw.append(np.array(action, copy=True).reshape(50, 5))
            return move(action, *args, **kwargs)

        def tick():
            if not hits:
                state["goals"] = np.stack([cube.binding(e, world.infos, i) for i, e in enumerate(envs)])
                np.testing.assert_allclose(state["goals"], ref["goals"], rtol=0, atol=1e-10)
                capture()
            step()
            dist.append(cube.distances(envs, state["goals"]))
            hits.append(np.asarray(world.terminateds, dtype=bool).copy())
            cube.require(len(raw) == len(hits), "Expected one command per step")
            if len(hits) % 5 == 0:
                capture()
            if len(hits) == 25:
                raise Done

        world.step, world.envs.step = tick, act
        try:
            return evaluate(world, dataset, **kw)
        finally:
            world.step, world.envs.step = step, move

    ev.load_policy_model, ev.HyperbolicJEPA.get_cost, ev.evaluate_from_dataset_with_progress = remember, observe, run
    try:
        ev.run.__wrapped__(cfg)
    except Done:
        pass
    finally:
        ev.load_policy_model, ev.HyperbolicJEPA.get_cost, ev.evaluate_from_dataset_with_progress = load, cost, evaluate
    cube.require(state["rounds"] == 1500 and len(hits) == 25, "Incomplete P15 plan")
    data = dict(raw=np.stack(raw, 1), obs=np.stack(obs, 1), loc=np.stack(loc, 1), vel=np.stack(vel, 1),
                dist=np.stack(dist), hits=np.stack(hits), origins=np.stack(origins),
                pools=np.stack(pools).reshape(50, 3, 300, 5, 25), scores=np.stack(scores).reshape(50, 3, 300))
    cube.require(data["obs"].shape == (50, 6, 224, 224, 3) and data["origins"].shape == (50, 3, 224, 224)
                 and all(np.isfinite(v).all() for v in data.values()), "Invalid P15 inputs")
    np.testing.assert_array_equal(data["hits"], data["dist"] <= .04)
    delta = abs(data["dist"] - ref["distances"][:25])
    flags = data["hits"] != ref["terminated"][:25]
    print("P12 matched, max meters, flags", ((delta <= 1e-6) & ~flags).all(0).sum(), delta.max(), flags.sum())
    return data, state["model"], state["dataset"]


def replay(ev, cfg, data, model, dataset, reference):
    import torch

    raw = data["raw"]
    col = dataset.get_col_data("action")
    scaler = ev.preprocessing.StandardScaler().fit(col[~np.isnan(col).any(1)])
    transform = ev.img_transform(cfg)
    obs = torch.stack([transform(np.ascontiguousarray(im)) for row in data["obs"] for im in row])
    obs = obs.reshape(50, 6, 3, 224, 224).cuda()
    print("max initial pixel gap", abs(obs[:, 0].cpu().numpy() - data["origins"]).max())
    pool, costs = (torch.from_numpy(data[key][:, -1]).cuda() for key in ("pools", "scores"))
    elite = torch.topk(costs, 30, largest=False).indices
    mean = pool[torch.arange(50, device=pool.device)[:, None], elite].cpu().numpy().mean(1)
    truth = model.encode({"pixels": obs})["hyp_emb"][:, 1:, 1:]
    result = dict(Y=caps.directions(truth.cpu().numpy()))
    for key, commands in (("T", raw), ("C", raw.clip(-1, 1))):
        a = scaler.transform(commands.reshape(-1, 5)).reshape(50, 5, 25).astype("float32")
        pred = model.rollout({"pixels": obs[:, None, :1]}, torch.from_numpy(a).cuda()[:, None])
        result[key] = caps.directions(pred["predicted_hyp_emb"][:, 0, 1:, 1:].cpu().numpy())
        error = caps.angle(result[key], result["Y"])
        print(key, "max elite mean gap", abs(mean - a).max(), "mean angle", error.mean(), error.mean(0))
        if key == "T":
            cube.require(error.shape == reference.shape == (50, 5), "P12 error shape")
            print("P12 max angle gap", abs(reference - error).max())
    cube.require(all(v.shape == (50, 5, 192) and np.isfinite(v).all() for v in result.values()), "P15 directions")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("src", "out", "reference"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.src.resolve()))
    import hydra
    import torch
    import eval_hyperbolic as ev

    checkpoint = Path(ev.swm.data.utils.get_cache_dir()) / "p01/public_state.ckpt"
    cube.require(hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                 == "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612",
                 "Expected P01 public model")
    with hydra.initialize_config_dir(version_base=None, config_dir=str(args.src.resolve() / "config/eval")):
        cfg = hydra.compose(config_name="hyperbolic_cube", overrides=[
            "policy=p01/public", "solver.device=cuda", "seed=42", "eval.num_eval=50"])
    s, p = cfg.solver, cfg.plan_config
    cube.require(cfg.checkpoint.strict and cfg.checkpoint.force_rebuild
                 and cfg.eval.dataset_name == "ogbench/cube_single_expert", "P01 checkpoint or dataset")
    cube.require((s.batch_size, s.num_samples, s.n_steps, s.topk, s.seed) == (1, 300, 30, 30, 42)
                 and (p.horizon, p.receding_horizon, p.action_block) == (5, 5, 5), "P01 budget")
    cfg.output.filename = str(args.out.resolve() / "author.txt")
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.reference / "cases.npz", allow_pickle=False) as ref:
        data, model, dataset = collect(ev, cfg, ref)
    np.savez(args.out / "inputs.npz", **data)
    with np.load(args.reference / "private.npz", allow_pickle=False) as ref, torch.inference_mode():
        np.savez(args.out / "pred.npz", **replay(ev, cfg, data, model, dataset, ref["error"]))


if __name__ == "__main__":
    main()
