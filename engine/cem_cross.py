"""D04. Cross-score four models' first CEM plans on the same dev windows.

Run from the project root after D01, in the simulation environment:
python engine/cem_cross.py --task cube --seed 42 --data data/visual-cube-single-play-v0.npz \
    --cache-dir cache --out eval/d04_cube42
python engine/cem_cross.py --self-test

One open-loop 25-step rollout per unique candidate, no demonstration or simulator
state supplied to a model. Success requires reaching the final task goal even
on Scene (50-step goal offset). This is not a full closed-loop success rate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

if __package__:
    from . import plan_eval as pe
    from .env_eval import ReplayEnv
    from .ogdata import OGDataset
else:
    import plan_eval as pe
    from env_eval import ReplayEnv
    from ogdata import OGDataset

ARMS = ("euc_time", "euc_graph", "hyp_time", "hyp_graph")
OPTIONS = dict(population=100, iterations=10, elite=10, horizon=5, chunk=512,
               cost="trajectory", replan=5)
EARLY = 3  # one-based CEM iteration
COUNT = 12


def sha(data):
    return hashlib.sha256(data).hexdigest()


def protocol(args):
    """Verify D01 control files and select without reading outcome labels."""
    offset = 25 if args.task == "cube" else 50
    ds = OGDataset(args.data, split="dev", seed=42, cache_dir=args.cache_dir,
                   goal_offset=offset)
    manifest = ds.windows(50, 20261230)
    with zipfile.ZipFile(args.data) as z:
        files = {m.filename: [m.file_size, m.CRC] for m in z.infolist()}
    expected = dict(**OPTIONS, count=50, split="dev", split_seed=42, window_seed=20261230,
                    task=args.task, goal_offset=offset, preset="dev", bf16=True, budget=2*offset)
    hashes, configs, initial = {}, {}, {}
    for arm in ARMS:
        name = f"{args.task}{args.seed}_{arm}"
        root = Path("eval", name)
        raw = (root/"windows.jsonl").read_bytes()
        cfg = json.loads((root/"config.json").read_text())
        summary = json.loads((root/"summary.json").read_text())
        if (cfg["arm"] != arm or cfg["training_seed"] != args.seed or cfg["files"] != files
                or cfg["block"] != pe.BLOCK or cfg["history"] != pe.HISTORY
                or any(cfg["options"][k] != v for k, v in expected.items())
                or sha(raw) != cfg["manifest_sha256"]
                or [json.loads(line) for line in raw.splitlines()] != manifest
                or not summary["complete"] or summary["evaluated"] != 50):
            raise ValueError(f"Inconsistent D01 data or protocol for {name}")
        records = [json.loads(s) for s in (root/"results.jsonl").read_text().splitlines()]
        if len(records) != len(manifest) or any(
                type(r["initial_success"]) is not bool or any(r[k] != v for k, v in w.items())
                for r, w in zip(records, manifest)):
            raise ValueError(f"Inconsistent D01 window records for {name}")
        initial[arm] = [r["initial_success"] for r in records]
        hashes[arm] = cfg["checkpoint_sha256"]
        configs[arm] = pe._checkpoint_id(root/"config.json")
    flags = initial["hyp_time"]
    if any(values != flags for values in initial.values()):
        raise ValueError("D01 arms disagree on initial success")
    ids = [i for i, flag in enumerate(flags) if not flag][:COUNT]
    if len(ids) != COUNT:
        raise ValueError("Need 12 initially unsolved D01 windows")
    config = dict(experiment="D04", task=args.task, seed=args.seed, d01=expected,
                  d01_config_sha256=configs, checkpoint_sha256=hashes, indices=ids,
                  manifest_sha256=sha(pe._json(manifest).encode()), block=pe.BLOCK,
                  history=pe.HISTORY, sources=list(ARMS), early_iteration=EARLY,
                  execution_limit=25, tied_cost_order="shared seeded permutation",
                  script_sha256=pe._checkpoint_id(Path(__file__)),
                  planner_sha256=pe._checkpoint_id(Path(pe.__file__)),
                  torch_version=str(torch.__version__))
    return ds, [manifest[i] for i in ids], config


def load(args, arm, digest, dim):
    if __package__:
        from .train import load_model
    else:
        from train import load_model
    path = Path("run", f"{args.task}{args.seed}_{arm}", "last.pt")
    if pe._checkpoint_id(path) != digest:
        raise ValueError(f"Wrong checkpoint for {arm}")
    model, meta = load_model(path, "cuda")
    if (meta["task"] != args.task or meta["arm"] != arm or meta["seed"] != args.seed
            or meta["adim"] != dim or pe._checkpoint_id(path) != digest):
        raise ValueError(f"Incompatible checkpoint for {arm}")
    return model


def propose(model, context, low, high, seed, cfg):
    """Same updates as plan_eval._cem. Retain final and earlier elites too."""
    zh, ah, goal = context
    gen = torch.Generator(device=zh.device).manual_seed(seed)
    shape = (cfg.population, cfg.horizon, low.numel())
    mean = torch.zeros((1, cfg.horizon, low.numel()), device=zh.device)
    std = torch.ones_like(mean)
    best = torch.full((1,), torch.inf, device=zh.device)
    plan = mean
    finite = torch.ones((), device=zh.device, dtype=torch.bool)
    for i in range(1, cfg.iterations+1):
        x = torch.randn(shape, generator=gen, device=zh.device)[None]
        x[:, 0].zero_()
        x.mul_(std[:, None]).add_(mean[:, None]).clamp_(min=low, max=high)
        scores = pe._scores(model, zh, ah, goal, x, cfg)
        finite = finite & torch.isfinite(scores).all()
        values, ids = scores.topk(cfg.elite, dim=1, largest=False, sorted=True)
        elite = x.gather(1, ids[..., None, None].expand(-1, -1, *x.shape[2:]))
        plan = torch.where((values[:, 0] < best)[:, None, None], elite[:, 0], plan)
        best = torch.minimum(best, values[:, 0])
        std, mean = torch.std_mean(elite, dim=1, unbiased=False)
        std = std.clamp_min(1e-4)
        if i == EARLY:
            early = elite
    if not finite.item():
        raise FloatingPointError("Non-finite CEM cost")
    return plan[0], elite[0], early[0]


def merge(groups):
    """Keep up to three distinct plans per arm and all ownership after dedup."""
    pool, owners, locations = [], {}, {}
    for arm, (best, final, early) in groups.items():
        sources = owners[arm] = {}
        for kind, candidates in (("best", best[None]), ("final", final), ("early", early)):
            for x in candidates:
                key = np.where(x == 0, 0., x).tobytes()
                if key not in locations:
                    locations[key] = len(pool)
                    pool.append(x)
                idx = locations[key]
                if idx not in sources.values():
                    sources[kind] = idx
                    break
    return np.stack(pool), owners


@torch.inference_mode()
def proposals_and_scores(models, frame, goal, bounds, seed, device):
    """This boundary only passes RGB, bounds and planner seed, never simulator state."""
    cfg = argparse.Namespace(**OPTIONS)
    low, high = [torch.as_tensor(x, device=device, dtype=torch.float32).repeat(pe.BLOCK)
                 for x in bounds]
    contexts, proposals = {}, {}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda"):
        for arm, model in models.items():
            start, target = pe._encode(model, [frame, goal], device).chunk(2)
            ctx = contexts[arm] = (start[:, None].repeat(1, pe.HISTORY, 1),
                                   start.new_zeros(1, pe.HISTORY-1, low.numel()), target)
            proposals[arm] = tuple(x.cpu().numpy() for x in propose(
                model, ctx, low, high, seed, cfg))
        pool, owners = merge(proposals)
        plans = torch.from_numpy(pool)[None].to(device)
        costs = {arm: pe._scores(model, *contexts[arm], plans, cfg)[0].cpu().numpy()
                 for arm, model in models.items()}
    if not all(np.isfinite(x).all() for x in costs.values()):
        raise FloatingPointError("Non-finite rescoring cost")
    # Break ties independently of source order, using the same order across scorers.
    tie = np.random.default_rng(seed).permutation(len(pool))
    rank = {arm: np.lexsort((tie, score)).tolist() for arm, score in costs.items()}
    return pool.reshape(len(pool), -1, len(bounds[0])), owners, rank, {
        arm: score.tolist() for arm, score in costs.items()}


def physics(sim):
    d = sim._base._data
    state = [d.qpos, d.qvel, d.act, d.ctrl, d.qacc_warmstart, d.mocap_pos, d.mocap_quat]
    if sim.task == "scene":
        state.append(sim._base._cur_button_states)
    return sha(b"".join(np.asarray(x).tobytes() for x in state))


def evaluate(sim, row, models):
    frame, goal = sim.reset(row)
    reference = physics(sim)
    if sim.initial_success:
        raise RuntimeError("D01 initially unsolved window is already solved")
    bounds = sim.action_low, sim.action_high
    actions, owners, rank, scores = proposals_and_scores(
        models, frame, goal, bounds, row["planner_seed"], torch.device("cuda"))
    if (actions.shape[1:] != (25, sim.action_dim) or not np.isfinite(actions).all()
            or (actions < bounds[0]).any() or (actions > bounds[1]).any()):
        raise ValueError("Malformed candidate")
    hits, drift = [], []
    for plan in actions:
        obs, target = sim.reset(row)
        delta = np.abs(obs.astype(np.int16)-frame)
        if (sim.initial_success or physics(sim) != reference or not np.array_equal(target, goal)
                or delta.mean() > .05 or delta.max() > 3):
            raise RuntimeError("Inconsistent candidate start")
        drift.append(float(delta.mean()))
        hit = None
        for t, action in enumerate(plan, 1):
            _, success, timeout, _ = sim.step(action.copy())
            if timeout:
                raise RuntimeError("Unexpected simulation timeout")
            if success:
                hit = t
                break
        hits.append(hit)
    return dict(window=row, initial_success=False, initial_physics_sha256=reference,
                reset_rgb_mae=drift, owners=owners, rank=rank, scores=scores,
                actions=actions.tolist(), first_success_step=hits)


def summarize(records):
    """Compare scorers on the shared pool and each provider's subset."""
    counts = [len(r["first_success_step"]) for r in records]
    result = dict(windows=len(records), unique_per_window=counts, simulations=sum(counts),
                  pools={})
    for provider in ("all", *ARMS):
        n = covered = uniform = best = 0
        won = dict.fromkeys(ARMS, 0)
        no_solution = []
        for r in records:
            hit = r["first_success_step"]
            ids = set(range(len(hit))) if provider == "all" else set(r["owners"][provider].values())
            feasible = {i for i in ids if hit[i] is not None}
            n += len(ids)
            uniform += len(feasible)/len(ids)
            covered += int(bool(feasible))
            if not feasible:
                no_solution.append(r["window"]["start"])
            if provider != "all":
                best += int(r["owners"][provider]["best"] in feasible)
            for scorer in ARMS:
                pick = next(i for i in r["rank"][scorer] if i in ids)
                won[scorer] += int(pick in feasible)
        item = dict(candidates=n, covered=covered, no_solution_starts=no_solution,
                    uniform_expected_wins=uniform, selected_wins=won,
                    solved_given_feasible={k: v/covered if covered else None for k, v in won.items()})
        if provider != "all":
            item["original_best_wins"] = best
        result["pools"][provider] = item
    return result


def run(args):
    if args.out.exists():
        raise FileExistsError("D04 output exists; use a new directory")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("D04 requires a CUDA device with bf16")
    ds, rows, cfg = protocol(args)
    models = {a: load(args, a, digest, ds.action_dim)
              for a, digest in cfg["checkpoint_sha256"].items()}
    args.out.mkdir(parents=True, exist_ok=False)
    pe._atomic(args.out/"config.json", pe._json(cfg)+"\n")
    sim = ReplayEnv(args.data, task=args.task, cache_dir=args.cache_dir, dataset=ds)
    records = []
    try:
        for i, row in enumerate(rows):
            record = evaluate(sim, row, models)
            pe._atomic(args.out/f"window_{i:02d}.json", pe._json(record)+"\n")
            records.append(record)
            report = summarize(records)
            report.update(complete=len(records) == COUNT, task=args.task, seed=args.seed,
                          config_sha256=pe._checkpoint_id(args.out/"config.json"))
            pe._atomic(args.out/"summary.json", pe._json(report)+"\n")
            print(pe._json(dict(windows=i+1, candidates=report["unique_per_window"][-1],
                                covered=report["pools"]["all"]["covered"])), flush=True)
    finally:
        sim.close()
    print(pe._json(report), flush=True)


def self_test():
    class Toy:
        def __init__(self):
            self.crit = self

        def encode(self, rgb):
            return rgb[:, 0, 0, :1].float()

        def predict(self, z, a):
            return z[:, -1] + a[:, -1].sum(-1, keepdim=True)

        def planning_cost(self, pred, goal):
            return (pred[:, -1]-goal).square().sum(-1)

    models = {arm: Toy() for arm in ARMS}
    cfg = argparse.Namespace(**OPTIONS)
    zero = np.zeros((2, 2, 3), np.uint8)
    raw = proposals_and_scores(models, zero, zero+4, (np.array([-1.]), np.array([1.])),
                               789, torch.device("cpu"))
    pool, owners, rank, costs = raw
    assert len(pool) == 3 and all(d == owners[ARMS[0]] for d in owners.values())
    ctx = torch.zeros(1, 3, 1), torch.zeros(1, 2, 5), torch.full((1, 1), 4.)
    plan, _ = pe._cem(Toy(), *ctx, -torch.ones(5), torch.ones(5),
                      [torch.Generator().manual_seed(789)], cfg)
    np.testing.assert_array_equal(pool[0], plan.numpy().reshape(25, 1))
    r = dict(window={"start": 8}, owners=owners, rank=rank, scores=costs,
             first_success_step=[1, None, None])
    empty = dict(r, first_success_step=[None]*3, window={"start": 11})
    stats = summarize([r, empty])
    assert stats["simulations"] == 6 and stats["pools"]["all"]["covered"] == 1
    assert stats["pools"]["all"]["no_solution_starts"] == [11]
    assert stats["pools"]["hyp_time"]["original_best_wins"] == 1
    assert summarize([empty])["pools"]["all"]["solved_given_feasible"]["hyp_graph"] is None
    print("D04 self-test passed: D01 CEM best, source deduplication and coverage")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("cube", "scene"))
    p.add_argument("--seed", type=int, default=42, choices=(42, 1337, 3407))
    p.add_argument("--data", type=Path)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.self_test:
        return self_test()
    if not all((args.task, args.data, args.cache_dir, args.out)):
        p.error("--task, --data, --cache-dir and --out are required")
    run(args)


if __name__ == "__main__":
    main()
