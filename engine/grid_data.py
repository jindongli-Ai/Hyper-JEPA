"""Paired RGB maze controls, independent of OGBench and the JEPA training code.

python -u grid_data.py --out-dir data/grid --seed 42 --episodes 1000 --steps 100

Each episode has steps+1 rows. At t divisible by 5 the agent is at a cell
center. A five-step action block traverses one open edge at continuous speeds.
Actions are (dx,dy) in cells, +x right, +y down. Goal images come from the
future trajectory. No goal, arrow or action annotation appears in RGB.
Only observations and actions are model inputs. grid_* is diagnostic truth.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
from random import Random
import tempfile
import time
import zipfile

import numpy as np


def grid(seed, n=12):
    """Same randomized spanning tree and extra doors as progress_pilot.py."""
    rng = Random(seed)
    edges = [(u, v) for u in range(n*n) for v in (u+1, u+n)
             if v < n*n and (v != u+1 or v % n)]
    rng.shuffle(edges)
    parent = list(range(n*n))
    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    neighbors = [set() for _ in parent]
    for u, v in edges:
        a, b = root(u), root(v)
        if a != b or rng.random() < 0.28:
            parent[a] = b
            neighbors[u].add(v)
            neighbors[v].add(u)
    return [tuple(sorted(x)) for x in neighbors]


def distances(graph):
    table = np.full((len(graph), len(graph)), -1, dtype=np.int16)
    for g, row in enumerate(table):
        row[g] = 0
        queue = deque([g])
        while queue:
            node = queue.popleft()
            for v in graph[node]:
                if row[v] < 0:
                    row[v] = row[node] + 1
                    queue.append(v)
    return table


def background(graph, n=12):
    canvas = np.empty((64, 64, 3), dtype=np.uint8)
    canvas[:] = (9, 19, 32)
    canvas[1:62, 1:62] = (131, 172, 202)
    for i, adj in enumerate(graph):
        x, y = 2+5*(i % n), 2+5*(i // n)
        canvas[y:y+4+(i+n in adj), x:x+4] = (19, 41, 59)
        if i+1 in adj:
            canvas[y:y+4, x+4] = (19, 41, 59)
    return canvas


def render(canvas, xy):
    """Small antialiased amber agent on a fixed high-contrast map."""
    out = np.repeat(canvas[None, ...], len(xy), axis=0)
    center = 3.5 + 5*xy
    offsets = np.arange(-2, 3)
    xx = np.rint(center[:, 0]).astype(int)[:, None, None] + offsets[None, None, :]
    yy = np.rint(center[:, 1]).astype(int)[:, None, None] + offsets[None, :, None]
    radius = np.sqrt((xx-center[:, 0, None, None])**2 + (yy-center[:, 1, None, None])**2)
    alpha = np.clip(2.45-radius, 0, 1)[..., None]
    color = np.where(radius[..., None] < 1.35, [255, 246, 137], [255, 111, 12])
    patch = (np.arange(len(xy))[:, None, None], yy, xx)
    out[patch] = np.rint(out[patch]*(1-alpha) + color*alpha).astype(np.uint8)
    return out


def sample(graph, table, seed, episodes, steps, epsilon):
    blocks = steps//5
    pairs = np.argwhere(table >= blocks)
    if not len(pairs):
        raise ValueError("trajectory longer than maze diameter; reduce --steps")
    rng = np.random.default_rng(seed)
    # Both conditions use identical start/intended goal, random draws and speeds.
    start_goal = pairs[rng.integers(len(pairs), size=episodes)]
    noisy = rng.random((episodes, blocks)) < epsilon
    choice = rng.random((episodes, blocks))
    speed = rng.uniform(.55, 1., (episodes, blocks, 5))
    speed /= speed.sum(axis=-1, keepdims=True)
    cells = np.empty((episodes, blocks+1), dtype=np.int32)
    for i, (start, target) in enumerate(start_goal):
        s = cells[i, 0] = int(start)
        for b in range(blocks):
            options = graph[s]
            if not noisy[i, b]:
                options = [v for v in options if table[v, target] < table[s, target]]
            s = cells[i, b+1] = options[int(choice[i, b]*len(options))]
    centers = np.stack([cells % 12, cells // 12], axis=-1)
    delta = np.diff(centers, axis=1)
    elapsed = np.cumsum(speed, axis=2)
    elapsed[:, :, -1] = 1.
    coords = centers[:, :-1, None, :] + delta[:, :, None, :]*elapsed[..., None]
    coords = np.concatenate((centers[:, :1], coords.reshape(episodes, steps, 2)), axis=1)
    coords = coords.astype(np.float32)
    actions = np.zeros_like(coords)
    actions[:, :-1] = np.diff(coords, axis=1)
    terminals = np.zeros((episodes, steps+1), dtype=np.uint8)
    terminals[:, -1] = 1
    # Exact hindsight progress audit at delta=10 and goal_offset=25.
    a, b, g = cells[:, 2:-5], cells[:, 4:-3], cells[:, 7:]
    progress = table[a, g]-table[b, g]
    diagnostics = dict(triples=int(progress.size),
                       ties=int((progress == 0).sum()), reverse=int((progress < 0).sum()))
    if epsilon == 0 and not np.all(progress == 2):
        raise AssertionError("clean segments must lie on shortest paths")
    return dict(actions=actions.reshape(-1, 2), terminals=terminals.ravel(),
                grid_xy=coords.reshape(-1, 2), grid_distances=table,
                grid_behavior_goal=start_goal[:, 1], grid_seed=np.int64(seed),
                grid_epsilon=np.float64(epsilon)), diagnostics


def write(path, canvas, data):
    """Stream RGB into an NPZ to avoid materializing both 1.2GB frame arrays."""
    if path.exists():
        raise FileExistsError(path)
    f = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
    try:
        with f, zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for key, arr in data.items():
                with z.open(key+".npy", "w", force_zip64=True) as out:
                    np.lib.format.write_array(out, np.asarray(arr), allow_pickle=False)
            xy = data["grid_xy"]
            with z.open("observations.npy", "w", force_zip64=True) as out:
                np.lib.format.write_array_header_1_0(
                    out, dict(descr="|u1", fortran_order=False, shape=(len(xy), 64, 64, 3)))
                for i in range(0, len(xy), 512):
                    out.write(render(canvas, xy[i:i+512]).tobytes())
        if path.exists():
            raise FileExistsError(path)
        os.rename(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("data/grid"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--epsilon", type=float, default=.50)
    p.add_argument("--condition", choices=("clean", "noisy", "both"), default="both")
    args = p.parse_args()
    if args.steps < 35 or args.steps % 5 or not 0 < args.epsilon <= 1 or args.episodes < 5:
        p.error("--steps must be a multiple of five >=35, epsilon in (0,1], episodes >=5")
    args.out_dir.mkdir(exist_ok=True, parents=True)
    graph = grid(args.seed)
    table = distances(graph)
    canvas = background(graph)
    for tag, eps in [("clean", 0.), ("noisy", args.epsilon)]:
        if args.condition not in ("both", tag):
            continue
        start = time.monotonic()
        path = args.out_dir / (tag+".npz")
        data, stats = sample(graph, table, args.seed, args.episodes, args.steps, eps)
        print(json.dumps(dict(stage="render", file=str(path), epsilon=eps,
                              rows=len(data["actions"]), **stats)), flush=True)
        write(path, canvas, data)
        print(json.dumps(dict(stage="ready", file=str(path), bytes=path.stat().st_size,
                              seconds=round(time.monotonic()-start, 2))), flush=True)


if __name__ == "__main__":
    main()
