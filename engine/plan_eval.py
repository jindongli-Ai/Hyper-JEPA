"""Batched latent CEM for held-out OGBench play episodes. No training is run here.

python engine/plan_eval.py --ckpt cube.pt --data visual-cube-single-play-v0.npz \
    --cache-dir cache --out eval/cube --task cube --split dev --preset dev --count 50
python engine/plan_eval.py --self-test --device cpu

The evaluator uses only RGB and executed actions for planning. It saves the
test windows before starting, commits batches atomically, and resumes only if
the checkpoint, manifest, data and evaluation parameters still match.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch


BLOCK, HISTORY = 5, 3


def _encode(model, frames, device):
    pixels = torch.from_numpy(np.stack(frames)).to(device)
    if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.size(-1) != 3:
        raise ValueError("expected uint8 NHWC images")
    z = model.encode(pixels)
    if z.ndim != 2 or z.shape[0] != len(frames):
        raise ValueError(f"expected [B,D] encoder output, got {z.shape}")
    return z.float()


def _scores(model, zh, ah, goal, samples, cfg):
    """Score independent candidates in chunks without copying their images."""
    b, n, horizon, action_dim = samples.shape
    actions = samples.reshape(-1, horizon, action_dim)
    scores = []
    for start in range(0, b*n, cfg.chunk):
        u = actions[start:start+cfg.chunk]
        env = torch.arange(start, start+len(u), device=u.device) // n
        z, a = zh.index_select(0, env), ah.index_select(0, env)
        g = goal.index_select(0, env)
        predicted = []
        for t in range(horizon):
            hist = torch.cat((a, u[:, t:t+1]), dim=1)
            nxt = model.predict(z, hist).float()
            if nxt.shape != g.shape:
                raise ValueError(f"expected [B,D] next state, got {nxt.shape}")
            predicted.append(nxt)
            z, a = torch.cat((z[:, 1:], nxt[:, None]), 1), hist[:, 1:]
        pred = torch.stack(predicted, dim=1)
        if cfg.cost == "trajectory":
            cost = model.crit.planning_cost(pred, g)
        elif cfg.cost == "terminal":
            cost = model.crit.distance(pred[:, -1], g).square()
        else:
            cost = (pred[:, -1]-g).square().sum(-1)
        scores.append(cost.float())
    return torch.cat(scores).reshape(b, n)


def _cem(model, zh, ah, goal, low, high, generators, cfg):
    """Fresh CEM at every replan. Each environment has its own RNG stream."""
    shape = (cfg.population, cfg.horizon, low.numel())
    mean = torch.zeros((len(zh), cfg.horizon, low.numel()), device=zh.device)
    std = torch.ones_like(mean)
    best = torch.full((len(zh),), torch.inf, device=zh.device)
    plan = mean
    finite = torch.ones((), device=zh.device, dtype=torch.bool)
    for _ in range(cfg.iterations):
        x = torch.stack([torch.randn(shape, generator=gen, device=zh.device)
                         for gen in generators])
        x[:, 0].zero_()  # include the current mean; budget stays fixed
        x.mul_(std[:, None]).add_(mean[:, None]).clamp_(min=low, max=high)
        scores = _scores(model, zh, ah, goal, x, cfg)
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


@torch.inference_mode()
def evaluate_batch(model, sims, rows, cfg):
    """Step simulators sequentially and batch active episodes on one GPU."""
    device = torch.device(cfg.device)
    dim = int(sims[0].action_dim)
    low, high = [torch.as_tensor(np.asarray(bound), device=device,
                                 dtype=torch.float32).reshape(-1).repeat(BLOCK)
                 for bound in (sims[0].action_low, sims[0].action_high)]
    if low.numel() != dim*BLOCK or high.numel() != dim*BLOCK:
        raise ValueError("action bounds do not match action dimensionality")
    generators = [torch.Generator(device=device).manual_seed(int(r["planner_seed"])) for r in rows]
    b = len(rows)
    frames, goals, results = [], [], []
    for sim, row in zip(sims, rows):
        frame, goal = sim.reset(row)
        frames.append(np.array(frame, copy=True))
        goals.append(np.array(goal, copy=True))
        results.append(dict(row, success=False, truncated=False, steps=0, replans=0,
                            initial_success=bool(sim.initial_success),
                            reset_mae=float(sim.reset_mae), plan_costs=[]))
    with torch.autocast(device_type=device.type, enabled=cfg.bf16, dtype=torch.bfloat16):
        start, target = _encode(model, frames+goals, device).chunk(2)
        zhist = start[:, None].repeat(1, HISTORY, 1)
        ahist = torch.zeros((b, HISTORY-1, dim*BLOCK), device=device)
        active = list(range(b))
        while active:
            moves, values = _cem(model, zhist, ahist, target, low, high,
                                  [generators[i] for i in active], cfg)
            raw = moves.reshape(len(active), cfg.replan, BLOCK, dim).cpu().numpy()
            costs = values.cpu().tolist()
            alive, keep, history = [], [], []
            for j, i in enumerate(active):
                sim, record = sims[i], results[i]
                record["replans"] += 1
                record["plan_costs"].append(costs[j])
                observed = []
                done = False
                for block in raw[j]:
                    for action in block:
                        image, success, truncated, _ = sim.step(action.copy())
                        record["steps"] += 1
                        if success or truncated or record["steps"] >= cfg.budget:
                            record["success"] = bool(success)
                            record["truncated"] = bool(truncated)
                            done = True
                            break
                    if done:
                        break
                    observed.append(np.array(image, copy=True))
                if not done:
                    alive.append(i)
                    keep.append(j)
                    history.extend(observed[-HISTORY:])
            if not alive:
                break
            # Use real block-boundary observations, never the imagined states,
            # to initialize the next CEM call.
            ids = torch.tensor(keep, device=device, dtype=torch.long)
            encoded = _encode(model, history, device).reshape(len(alive), -1, target.size(-1))
            zhist = torch.cat((zhist[ids], encoded), 1)[:, -HISTORY:]
            ahist = torch.cat((ahist[ids], moves[ids]), 1)[:, -(HISTORY-1):]
            target = target[ids]
            active = alive
    for record in results:
        record["candidate_block_predictions"] = (record["replans"] * cfg.horizon *
                                                  cfg.population * cfg.iterations)
    return results


def _json(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, ensure_ascii=False)


def _atomic(path, text):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w", encoding="utf8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _checkpoint_id(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _windows(ds, cfg):
    if cfg.manifest is None:
        return ds.windows(cfg.count, cfg.window_seed)
    rows = [json.loads(s) for s in cfg.manifest.read_text(encoding="utf8").splitlines()
            if s.strip()]
    if len(rows) != cfg.count:
        raise ValueError("manifest length must match --count")
    seen = set()
    for r in rows:
        t = int(r["start"])
        k = np.searchsorted(ds.starts, t)
        if (k >= len(ds.starts) or ds.starts[k] != t or t in seen or
                r["dataset"] != ds.path.name or r["split"] != ds.split or
                r["split_seed"] != ds.seed or r["goal"] != t+ds.goal_offset or
                r["goal_offset"] != ds.goal_offset or r["episode"] != ds.episode[t]
                or r["step"] != ds.step[t]):
            raise ValueError(f"duplicate or incompatible manifest window at row {t}")
        seen.add(t)
    return rows


def _summary(cfg, done, elapsed):
    total = len(done)
    hard = [r for r in done if not r["initial_success"]]
    wins = sum(int(r["success"]) for r in done)
    return dict(evaluated=total, planned=cfg.count, complete=(total == cfg.count),
                successes=wins, success_rate=wins/total, initial_successes=total-len(hard),
                nontrivial_success_rate=(sum(r["success"] for r in hard)/len(hard) if hard else None),
                mean_steps=sum(r["steps"] for r in done)/total,
                truncations=sum(r["truncated"] for r in done),
                source_episodes=len({r["episode"] for r in done}),
                max_reset_mae=max(r["reset_mae"] for r in done),
                candidate_block_predictions=sum(r["candidate_block_predictions"] for r in done),
                evaluation_seconds=elapsed, episodes_per_second=total/max(elapsed, 1e-8))


def run(cfg):
    if __package__:
        from .train import load_model
        from .ogdata import OGDataset
        from .env_eval import ReplayEnv
    else:
        from train import load_model
        from ogdata import OGDataset
        from env_eval import ReplayEnv
    cfg.out.mkdir(exist_ok=True, parents=True)
    with contextlib.ExitStack() as stack:
        lock = stack.enter_context((cfg.out/"eval.lock").open("a+b"))
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = _checkpoint_id(cfg.ckpt)
        model, meta = load_model(cfg.ckpt, cfg.device)
        model.eval()
        if _checkpoint_id(cfg.ckpt) != digest:
            raise RuntimeError("checkpoint changed during model loading")
        task = meta["task"]
        if task not in ("cube", "scene") or (cfg.task and cfg.task != task):
            raise ValueError("wrong task for checkpoint")
        cfg.task = task
        cfg.goal_offset = cfg.goal_offset or (25 if task == "cube" else 50)
        cfg.budget = cfg.budget or (50 if task == "cube" else 100)
        ds = OGDataset(cfg.data, split=cfg.split, goal_offset=cfg.goal_offset,
                       seed=cfg.split_seed, cache_dir=cfg.cache_dir)
        rows = _windows(ds, cfg)
        manifest = "".join(_json(r)+"\n" for r in rows)
        options = {k: v for k, v in vars(cfg).items() if not isinstance(v, Path)}
        with zipfile.ZipFile(cfg.data) as z:
            data_id = {m.filename: [m.file_size, m.CRC] for m in z.infolist()}
        config = dict(options=options, files=data_id, checkpoint_sha256=digest,
                      training_seed=int(meta["seed"]), arm=str(meta["arm"]),
                      manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                      torch_version=str(torch.__version__), block=BLOCK, history=HISTORY,
                      script_sha256=_checkpoint_id(Path(__file__)))
        config_path = cfg.out/"config.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf8")) != config:
                raise ValueError("evaluation settings changed; use another --out directory")
        else:
            if (cfg.out/"results.jsonl").exists():
                raise ValueError("untracked results in output directory")
            _atomic(config_path, _json(config)+"\n")
        _atomic(cfg.out/"windows.jsonl", manifest)
        done, elapsed = [], 0.0
        committed = cfg.out/"batches"
        committed.mkdir(exist_ok=True)
        sims = []
        for start in range(0, cfg.count, cfg.env_batch):
            batch = rows[start:start+cfg.env_batch]
            dest = committed/f"{start:06}.json"
            if not dest.exists():
                while len(sims) < len(batch):
                    sim = (ReplayEnv(cfg.data, shared=sims[0]) if sims else
                           ReplayEnv(cfg.data, dataset=ds, task=task, cache_dir=cfg.cache_dir,
                                     split=cfg.split, split_seed=cfg.split_seed,
                                     goal_offset=cfg.goal_offset))
                    sims.append(sim)
                    stack.callback(sim.close)
                t0 = time.perf_counter()
                result = evaluate_batch(model, sims[:len(batch)], batch, cfg)
                entry = dict(rows=result, seconds=time.perf_counter()-t0)
                _atomic(dest, _json(entry)+"\n")
            else:
                entry = json.loads(dest.read_text(encoding="utf8"))
            if len(entry["rows"]) != len(batch) or any(
                    any(record[k] != v for k, v in row.items())
                    for row, record in zip(batch, entry["rows"])):
                raise ValueError(f"invalid batch {dest}")
            done.extend(entry["rows"])
            elapsed += entry["seconds"]
            stats = _summary(cfg, done, elapsed)
            _atomic(cfg.out/"results.jsonl", "".join(_json(r)+"\n" for r in done))
            _atomic(cfg.out/"summary.json", _json(stats)+"\n")
            print(_json(stats), flush=True)


def self_test(device):
    """No simulator, checkpoint or external data needed."""
    class ToyModel:
        def __init__(self):
            self.crit = self

        def encode(self, rgb):
            return rgb[:, 0, 0, :1].float()

        def predict(self, z, a):
            assert z.shape[1:] == (HISTORY, 1) and a.shape[1:] == (HISTORY, BLOCK)
            return z[:, -1] + a[:, -1].sum(-1, keepdim=True)

        def planning_cost(self, pred, goal):
            return (pred[:, -1] - goal).square().sum(-1)

    class ToyEnv:
        action_dim = 1
        action_low, action_high = np.array([-1.]), np.array([1.])
        initial_success = False
        reset_mae = 0.0

        def reset(self, row):
            self.steps = 0
            self.episode = row["episode"]
            self.controls = []
            return np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 4, np.uint8)

        def step(self, action):
            assert action.shape == (1,) and abs(action[0]) <= 1
            self.steps += 1
            self.controls.append(float(action[0]))
            return (np.full((4, 4, 3), self.steps, np.uint8),
                    self.episode == 0 and self.steps == 2,
                    self.episode == 1 and self.steps == 8, {})

    cfg = argparse.Namespace(device=device, count=3, chunk=13, bf16=False, cost="trajectory",
                             population=20, iterations=4, elite=4, horizon=3,
                             replan=1, budget=12)
    model = ToyModel()
    rows = [dict(episode=i, planner_seed=100+i) for i in range(3)]
    sims = [ToyEnv() for _ in rows]
    first = evaluate_batch(model, sims, rows, cfg)
    assert [x["steps"] for x in first] == [2, 8, 12]
    assert [x["replans"] for x in first] == [1, 2, 3]
    assert _summary(cfg, first, 1.)["successes"] == 1
    assert first[1]["truncated"] and not first[2]["truncated"]
    cfg.chunk = 256
    for sim, row, expected in zip(sims, rows, first):
        repeat = ToyEnv()
        result = evaluate_batch(model, [repeat], [row], cfg)
        np.testing.assert_allclose(repeat.controls, sim.controls, atol=1e-5)
        np.testing.assert_allclose(result[0]["plan_costs"], expected["plan_costs"], atol=1e-5)
    print("CEM self-test passed including per-window RNG, chunking, early success, timeout and budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task", choices=["cube", "scene"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--preset", choices=["dev", "full"], default="dev")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--window-seed", type=int, default=20261230)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--env-batch", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--goal-offset", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--replan", type=int, default=5, help="action blocks between replans")
    parser.add_argument("--cost", choices=["trajectory", "terminal", "l2"], default="trajectory")
    parser.add_argument("--population", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--elite", type=int)
    cfg = parser.parse_args()
    torch.set_num_threads(1)
    if cfg.self_test:
        return self_test(cfg.device)
    if not (cfg.ckpt and cfg.data and cfg.out):
        parser.error("--ckpt, --data and --out are required")
    if cfg.count is None:
        cfg.count = 50 if cfg.split == "dev" else 250
    size = 1 if cfg.preset == "dev" else 3
    for field, base in (("population", 100), ("iterations", 10), ("elite", 10)):
        if getattr(cfg, field) is None:
            setattr(cfg, field, base * size)
    if (min(cfg.count, cfg.chunk, cfg.env_batch, cfg.iterations, cfg.replan) < 1
            or not 2 <= cfg.elite <= cfg.population or cfg.replan > cfg.horizon
            or (cfg.budget is not None and cfg.budget < 1)):
        parser.error("invalid dimensions, budget, elite count or replan interval")
    if cfg.cache_dir is None:
        cfg.cache_dir = cfg.out.parent/"eval_cache"
    device = torch.device(cfg.device)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        os.environ.setdefault("MUJOCO_GL", "egl")
    cfg.bf16 = (cfg.precision == "bf16" or
                (cfg.precision == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported()))
    run(cfg)


if __name__ == "__main__":
    main()
