"""Offline direction labels for goal-conditioned JEPA. No simulator or GPU.

Input npz keys: x[N,D] (e.g. frozen 3-frame history), episode[N], step[N]
and triples[M,3] (A, B, hindsight goal, zero-based row indices).
Optional goal_x[N,Dg] contains current-frame-only features. Optional
response[N,K,Dp] uses the SAME K action probes at every state. Use only
training trajectories. Never encode future frames in a retrieval key.

python vote_graph.py --input train.npz --output votes.npz --block-size 5

Costs use absolute step deltas divided by block_size. Missing intermediate
rows are assumed to be a deliberate subsample of a continuous trajectory.
Give disconnected fragments different episode identifiers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra


def _features(x, n, name):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim < 2 or len(x) != n or not x.size:
        raise ValueError(f"{name} must have N rows of nonempty features")
    for start in range(0, n, 4096):
        if not np.isfinite(x[start:start + 4096]).all():
            raise ValueError(f"nonfinite entries in {name}")
    return x.reshape(n, -1)


def _neighbors(x, query, ref, k, chunk, *, exclude=None, progress=None):
    """Blocked exact L2 retrieval. Invalid candidates have infinite cost."""
    r = np.ascontiguousarray(x[ref])
    r2 = np.einsum("ij,ij->i", r, r)
    k = min(k, len(ref))
    indices = np.empty((len(query), k), dtype=np.int32)
    dist = np.empty((len(query), k), dtype=np.float32)
    for start in range(0, len(query), chunk):
        sl = slice(start, start + chunk)
        qr = query[sl]
        q = x[qr]
        sq = q @ r.T
        sq *= -2
        sq += r2[None, :]
        sq += np.einsum("ij,ij->i", q, q)[:, None]
        if exclude is not None:
            sq[exclude[qr, None] == exclude[ref][None, :]] = np.inf
        idx = np.argpartition(sq, k - 1, axis=1)[:, :k]
        raw = np.take_along_axis(sq, idx, axis=1)
        # Recompute the few returned distances without Gram cancellation.
        for j in range(k):
            good = np.isfinite(raw[:, j])
            raw[good, j] = np.linalg.norm(q[good] - r[idx[good, j]], axis=1)
        order = np.argsort(raw, axis=1, kind="stable")
        indices[sl] = np.take_along_axis(idx, order, axis=1)
        dist[sl] = np.take_along_axis(raw, order, axis=1)
        if progress is not None:
            progress(min(start+chunk, len(query)), len(query))
    return indices, dist


def _radius(x, ref, ep, chunk, q, override, progress=None):
    if override is not None:
        return float(override)
    # Single-episode toy folds have no cross-episode calibration pairs.
    exclude = ep if np.unique(ep[ref]).size > 1 else np.arange(len(ep))
    _, ds = _neighbors(x, ref, ref, 1, chunk, exclude=exclude, progress=progress)
    ds = ds[np.isfinite(ds)]
    return float(np.quantile(ds, q)) if ds.size else 0.0


def _response_distance(response, a, b, chunk):
    out = np.empty(len(a), dtype=np.float32)
    for i in range(0, len(a), chunk):
        sl = slice(i, i + chunk)
        out[sl] = np.linalg.norm(response[a[sl]] - response[b[sl]], axis=1)
    return out


def _build(x, ep, step, ref, block_size, k, chunk, q, max_distance,
           bridge_cost, response, max_response_distance, progress=None):
    """Build a reversed two-layer graph. One bridge advances the layer."""
    n = len(ref)
    t = np.flatnonzero(ep[ref[1:]] == ep[ref[:-1]])
    duration = (step[ref[t + 1]] - step[ref[t]]) / block_size
    nn, ds = _neighbors(x, ref, ref, k, chunk, exclude=ep, progress=progress)
    good_first = np.isfinite(ds[:, 0])
    if max_distance is not None:
        radius = float(max_distance)
    elif good_first.any():
        radius = float(np.quantile(ds[good_first, 0], q))
    else:
        radius = _radius(x, ref, ep, chunk, q, None)
    row, col = np.nonzero(np.isfinite(ds) & (ds <= radius))
    knn = sparse.csr_matrix((np.ones(len(row), dtype=np.bool_),
                             (row, nn[row, col])), shape=(n, n))
    u, v = sparse.triu(knn.multiply(knn.T), k=1, format="coo").nonzero()
    mutual_count = len(u)
    response_radius = None
    if response is not None:
        if max_response_distance is not None:
            response_radius = float(max_response_distance)
        elif good_first.any():
            first = _response_distance(response, ref[good_first],
                                       ref[nn[good_first, 0]], chunk)
            response_radius = float(np.quantile(first, q))
        else:
            response_radius = _radius(response, ref, ep, chunk, q, None)
        keep = _response_distance(response, ref[u], ref[v], chunk) <= response_radius
        u, v = u[keep], v[keep]
    # Original temporal edges go strictly forward. Reverse them for a search
    # FROM a goal. A bridge can be used in either direction but only once.
    rows = np.r_[t + 1, n + t + 1, u, v]
    cols = np.r_[t, n + t, n + v, n + u]
    cost = np.r_[duration, duration, np.full(2*len(u), bridge_cost)]
    graph = sparse.csr_matrix((cost, (rows, cols)), shape=(2*n, 2*n))
    meta = dict(reference_rows=n, reference_episodes=int(np.unique(ep[ref]).size),
                time_edges=len(t), mutual_pairs=mutual_count, bridges=len(u),
                radius=radius, response_radius=response_radius)
    return graph, meta, np.column_stack((ref[u], ref[v]))


def _attach(x, rows, ref, k, chunk, radius, response=None, response_radius=None, progress=None):
    nn, ds = _neighbors(x, rows, ref, k, chunk, progress=progress)
    good = np.isfinite(ds) & (ds <= radius)
    if response is not None:
        ii, jj = np.nonzero(good)
        rr = _response_distance(response, rows[ii], ref[nn[ii, jj]], chunk)
        good[ii, jj] &= rr <= response_radius
    # Each endpoint pays at most one action block, proportional to mismatch.
    cost = np.where(good, ds / max(radius, 1e-12), np.inf)
    return nn, cost


def _scores(graph, starts, goals, start_index, goal_index, batch, progress=None):
    """Batched multi-source shortest paths, sharing repeated goal searches."""
    n = graph.shape[0] // 2
    src, start_cost = starts
    dst, goal_cost = goals
    order = np.argsort(goal_index, kind="stable")
    pointers = np.searchsorted(goal_index[order], np.arange(len(dst)+1))
    out = np.full(start_index.shape, np.inf, dtype=np.float64)
    for first in range(0, len(dst), batch):
        if progress is not None:
            progress(first, len(dst))
        last = min(first + batch, len(dst))
        idx = order[pointers[first]:pointers[last]]
        ii, jj = np.nonzero(np.isfinite(goal_cost[first:last]))
        if not ii.size:
            continue
        # Virtual sources have only outgoing links into the goal layer.
        links = sparse.csr_matrix((goal_cost[first+ii, jj].astype(float)+1e-9,
                                   (ii, dst[first+ii, jj])), shape=(last-first, 2*n))
        joined = sparse.bmat([[graph, None], [links, sparse.csr_matrix(
            (last-first, last-first))]], format="csr")
        cost = dijkstra(joined, indices=np.arange(2*n, 2*n + last-first),
                        directed=True, return_predecessors=False)
        cost = np.minimum(cost[:, :n], cost[:, n:2*n])
        si = start_index[idx]
        result = cost[(goal_index[idx]-first)[:, None, None], src[si]] + start_cost[si]
        out[idx] = np.maximum(0., result.min(axis=-1) - 1e-9)
    if progress is not None:
        progress(len(dst), len(dst))
    return out


def reference_rows(episode, step, *, max_nodes=20000, seed=42):
    """Sample contiguous reference trajectories before extracting RGB features.

    Time-decimating every episode would destroy two-block comparisons.
    Reserve the same four folds for both the preselection and the final vote.
    """
    _, ep = np.unique(episode, return_inverse=True)
    ep = ep.reshape(-1)
    ne = int(ep.max())+1
    fold = np.random.default_rng(seed).permutation(ne) % 4
    ordered = np.lexsort((step, ep))
    groups = np.split(ordered, np.flatnonzero(np.diff(ep[ordered]))+1)
    rows = []
    for f in range(4):
        rng = np.random.default_rng([seed, f, 1729])
        left = max_nodes
        for e in rng.permutation(np.flatnonzero(fold == f)):
            part = groups[e]
            if len(part) > left:
                start = int(rng.integers(len(part)-left+1))
                part = part[start:start+left]
            rows.append(part)
            left -= len(part)
            if left == 0:
                break
    return np.sort(np.concatenate(rows))


def vote_graph(x, episode, step, triples, *, block_size=1, seed=42, k=10,
               max_nodes=20000, chunk=512, threshold=0.5, response=None,
               goal_x=None, return_details=False, verbose=True,
               match_k=3, quantile=.90, bridge_cost=1., max_distance=None,
               max_response_distance=None, max_goal_distance=None, goal_batch=32,
               progress_seconds=15., reference_mask=None, fold_ids=None):
    """Return int8 labels [M]: +1 forward, -1 reversed distance, 0 abstain.

    A balanced random partition over episodes creates four disjoint shards.
    Each query uses the other three as voters. max_nodes caps each shard.
    max_distance and response thresholds are raw L2 feature distances;
    default radii are calibrated exclusively on each voter's reference set.
    A missing vote vetoes consensus. If return_details=True, also return
    distances [M,3,2] in (A,B) order and voter_fold[M,3] with zero-based IDs.
    """
    started = time.monotonic()
    def log(data):
        if verbose:
            print(json.dumps(dict(data, seconds=round(time.monotonic()-started, 3)),
                             sort_keys=True), file=sys.stderr, flush=True)
    def ticker(fold_id, stage):
        last = t0 = time.monotonic()
        def tick(done, total):
            nonlocal last
            now = time.monotonic()
            if done == total or now-last >= progress_seconds:
                eta = round((now-t0)*(total-done)/done, 1) if done else None
                log(dict(fold=fold_id, stage=stage, done=done, total=total,
                         stage_eta_seconds=eta))
                last = now
        return tick if verbose and progress_seconds > 0 else None
    log(dict(stage="validate", rows=len(x), queries=len(triples)))
    episode, step = np.asarray(episode), np.asarray(step, dtype=np.float64)
    triples = np.asarray(triples)
    if episode.ndim != 1 or step.shape != episode.shape or not np.isfinite(step).all():
        raise ValueError("episode and finite step must be parallel 1-D arrays")
    if episode.dtype.kind in "fc" and not np.isfinite(episode).all():
        raise ValueError("nonfinite episode ID")
    if (triples.ndim != 2 or triples.shape[1] != 3 or triples.dtype.kind not in "iu"
            or (triples.size and (triples.min() < 0 or triples.max() >= len(step)))):
        raise ValueError("triples must contain valid integer row indices [M,3]")
    if min(k, match_k, chunk, goal_batch, max_nodes) < 1:
        raise ValueError("node, batch and neighbor counts must be positive")
    if not (0 < block_size < np.inf and 0 < bridge_cost < np.inf
            and 0 <= threshold < np.inf and 0 < quantile <= 1):
        raise ValueError("invalid block_size, bridge_cost, threshold or quantile")
    for limit in (max_distance, max_goal_distance, max_response_distance):
        if limit is not None and not (0 <= limit < np.inf):
            raise ValueError("distance thresholds must be finite and nonnegative")
    n, m = len(step), len(triples)
    x = _features(x, n, "x")
    if goal_x is not None:
        goal_x = _features(goal_x, n, "goal_x")
    if response is not None:
        response = _features(response, n, "response")
    elif max_response_distance is not None:
        raise ValueError("max_response_distance requires response")
    _, ep = np.unique(episode, return_inverse=True)
    ep = ep.reshape(-1)
    ne = int(ep.max()) + 1
    if ne < 4:
        raise ValueError("need at least four independent episodes")
    if not np.all(ep[triples] == ep[triples[:, :1]]):
        raise ValueError("all triple members must belong to one episode")
    ordered = np.lexsort((step, ep))
    if np.any((np.diff(ep[ordered]) == 0) & (np.diff(step[ordered]) == 0)):
        raise ValueError("duplicate episode/step row")
    if fold_ids is None:
        fold = (np.random.default_rng(seed).permutation(ne) % 4).astype(np.int8)[ep]
    else:
        fold = np.asarray(fold_ids)
        if (fold.shape != ep.shape or not np.isin(fold, np.arange(4)).all()
                or np.any((np.diff(fold[ordered]) != 0) & (np.diff(ep[ordered]) == 0))):
            raise ValueError("each episode needs one fold ID in [0, 3]")
        fold = fold.astype(np.int8)
    if reference_mask is not None:
        mask = np.asarray(reference_mask, dtype=bool)
        if mask.shape != ep.shape:
            raise ValueError("reference_mask must be parallel to episode")
        ordered = ordered[mask[ordered]]
    elif fold_ids is None and np.bincount(fold).max() > max_nodes:
        sampled = reference_rows(ep, step, max_nodes=max_nodes, seed=seed)
        ordered = sampled[np.lexsort((step[sampled], ep[sampled]))]
    qfold = fold[triples[:, 0]]
    voter = ((qfold[:, None]+np.arange(1, 4)) % 4).astype(np.int8)
    distances = np.full((m, 3, 2), np.inf)
    reports, bridges = [], []
    for f in range(4):
        q, slot = np.nonzero(voter == f)
        if not q.size:
            continue
        ref = ordered[fold[ordered] == f]
        if not 0 < len(ref) <= max_nodes:
            raise ValueError("each reference fold must have 1..max_nodes rows")
        log(dict(stage="build", fold=f, queries=len(q), reference_rows=len(ref)))
        graph, meta, edges = _build(x, ep, step, ref, block_size, k, chunk,
                                    quantile, max_distance, bridge_cost, response,
                                    max_response_distance, ticker(f, "neighbors"))
        bridges.append(edges)
        ga = goal_x if goal_x is not None else x
        gr = (meta["radius"] if goal_x is None and max_goal_distance is None else
              _radius(ga, ref, ep, chunk, quantile, max_goal_distance, ticker(f, "goal_calibration")))
        src_rows, si = np.unique(triples[q, :2].ravel(), return_inverse=True)
        dst_rows, gi = np.unique(triples[q, 2], return_inverse=True)
        starts = _attach(x, src_rows, ref, match_k, chunk, meta["radius"],
                         response, meta["response_radius"], ticker(f, "attach_starts"))
        goals = _attach(ga, dst_rows, ref, match_k, chunk, gr, progress=ticker(f, "attach_goals"))
        d = _scores(graph, starts, goals, si.reshape(-1, 2), gi.reshape(-1), goal_batch,
                    ticker(f, "shortest_paths"))
        distances[q, slot] = d
        meta.update(fold=f, queries=len(q), goal_radius=gr,
                    reachable_pairs=int(np.isfinite(d).all(axis=-1).sum()),
                    connected_starts=int(np.isfinite(starts[1]).any(axis=1).sum()),
                    distinct_starts=len(src_rows), distinct_goals=len(dst_rows),
                    connected_goals=int(np.isfinite(goals[1]).any(axis=1).sum()))
        reports.append(meta)
        log(meta)
    valid = np.isfinite(distances).all(axis=2)
    delta = np.zeros((m, 3), dtype=float)
    np.subtract(distances[:, :, 0], distances[:, :, 1], out=delta, where=valid)
    votes = np.where(delta > threshold, 1, np.where(delta < -threshold, -1, 0)).astype(np.int8)
    labels = np.where(np.all(votes == votes[:, :1], axis=1), votes[:, 0], 0).astype(np.int8)
    possible = valid.all(axis=1)
    tied = possible & (votes == 0).any(axis=1)
    stats = dict(queries=m, coverage=float(np.count_nonzero(labels) / max(1, m)),
                 forward=int((labels == 1).sum()), reversed=int((labels == -1).sum()),
                 unreachable=int((~possible).sum()), uncertain=int(tied.sum()),
                 disagree=int((possible & ~tied & (labels == 0)).sum()),
                 seed=int(seed), response_filter=response is not None,
                 distinct_goal_features=goal_x is not None, folds=reports)
    log(stats)
    if not return_details:
        return labels
    return dict(labels=labels, votes=votes, distances=distances, fold=fold,
                voter_fold=voter, triples=triples, stats=stats,
                bridges=np.concatenate(bridges) if bridges else np.empty((0, 2), dtype=np.int64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name, default in dict(seed=42, k=10, match_k=3, max_nodes=20000,
                              chunk=512, goal_batch=32).items():
        parser.add_argument("--"+name.replace("_", "-"), type=int, default=default)
    for name, default in dict(threshold=.5, block_size=1., quantile=.9,
                              max_distance=None, max_goal_distance=None,
                              max_response_distance=None, bridge_cost=1.,
                              progress_seconds=15.).items():
        parser.add_argument("--"+name.replace("_", "-"), type=float, default=default)
    args = vars(parser.parse_args())
    src, dst = args.pop("input"), args.pop("output")
    if dst.exists():
        parser.error("output already exists, use a distinct output path")
    print(json.dumps(dict(stage="load", input=str(src))), file=sys.stderr, flush=True)
    with np.load(src, allow_pickle=False) as data:
        features = {key: data[key] for key in ("x", "episode", "step", "triples")}
        features.update({key: data[key] for key in ("goal_x", "response") if key in data})
    out = vote_graph(**features, **args, return_details=True)
    out["stats"] = json.dumps(out["stats"], sort_keys=True)
    out["config"] = json.dumps(args, sort_keys=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as target:
        np.savez_compressed(target, **out)


if __name__ == "__main__":
    main()
