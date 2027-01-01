"""Check P01 case selection, physical replay or completed evaluation records."""
import argparse
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  Register compression filters.
import numpy as np


def require(ok, description):
    if not ok:
        raise ValueError(description)


def choose(h5, seed):
    lengths = h5["ep_len"][:].astype(np.int64)
    offsets = h5["ep_offset"][:].astype(np.int64)
    require(len(lengths) == 10000 and np.all(lengths == 201), "episode lengths")
    np.testing.assert_array_equal(offsets, np.arange(10000) * 201)
    candidates = (offsets[:, None] + np.arange(201 - 25)).ravel()
    selected = np.sort(np.random.default_rng(seed).permutation(candidates)[:50])
    np.testing.assert_array_equal(h5["ep_idx"][selected], selected // 201)
    np.testing.assert_array_equal(h5["step_idx"][selected], selected % 201)
    return selected


def split_check(h5):
    """Reconstruct P02 membership only. The public weight's split is unknown."""
    import torch
    from stable_pretraining.data.utils import random_split

    n = 10000 * 172
    train_set, val_set = random_split(range(n), [0.9, 1 - 0.9],
                                      generator=torch.Generator().manual_seed(42))
    mask = np.zeros(n, dtype=bool)
    mask[train_set.indices] = True
    train = mask.reshape(10000, 172)
    print("P02 train / val", len(train_set), len(val_set),
          "shared episodes", int((train.any(1) & (~train).any(1)).sum()))
    # The six encoded frames are 0, 5, ..., 25 steps from a window start.
    frames = np.arange(172)[:, None] + np.arange(6)[None, :] * 5
    for seed in (42, 1337, 3407):
        episodes, t = np.divmod(choose(h5, seed), 201)
        rows = train[episodes]
        same_start = (t < 172) & train[episodes, np.minimum(t, 171)]
        start = ((frames[None] == t[:, None, None]).any(-1) & rows).any(1)
        goal = ((frames[None] == (t + 24)[:, None, None]).any(-1) & rows).any(1)
        print(seed, "same start", int(same_start.sum()), "initial frame", int(start.sum()),
              "goal frame", int(goal.sum()), "both frames", int((start & goal).sum()))


def replay(h5, indices, seed):
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224,
                  height=224, visualize_info=False, terminate_at_goal=True)
    hits = []
    try:
        for j, row in enumerate(indices):
            env.reset(seed=seed + j)
            env.set_state(qpos=h5["qpos"][row], qvel=h5["qvel"][row])
            goal = h5["privileged_block_0_pos"][row + 24]
            env.set_target_pos(cube_id=0, target_pos=goal,
                               target_quat=h5["privileged_block_0_quat"][row + 24])
            actions = h5["action"][row:row + 24]
            require(actions.shape == (24, 5) and np.isfinite(actions).all(), "actions")
            for action in actions:
                _, _, hit, truncated, _ = env.step(action)
                d = np.linalg.norm(env._data.joint("object_joint_0").qpos[:3] - goal)
                require(not truncated and hit == (d <= 0.04), "native success check")
                if hit:
                    break
            hits.append(hit)
    finally:
        env.close()
    return np.asarray(hits, dtype=bool)


def verify(h5, indices, seed, root, initial):
    folder = root / f"eval{seed}"
    require((folder / "DONE").is_file(), "evaluation not finished")
    log = (folder / "author.txt").read_text()
    summary = json.loads((folder / "audit.json").read_text())
    require(summary["weight"] == "public", "P01 requires the public weight")
    require(summary["seed"] == seed and summary["count"] == len(indices), "run metadata")
    with np.load(folder / "cases.npz", allow_pickle=False) as records:
        np.testing.assert_array_equal(records["episodes"], indices // 201)
        np.testing.assert_array_equal(records["starts"], indices % 201)
        np.testing.assert_allclose(records["initial"], initial, atol=1e-6, rtol=0)
        np.testing.assert_allclose(records["goals"], h5["privileged_block_0_pos"][indices + 24],
                                   atol=1e-6, rtol=0)
        dist = records["distances"]
        require(dist.shape == (50, 50) and np.isfinite(dist).all(), "rollout shape")
        hit = dist <= 0.04
        np.testing.assert_array_equal(records["terminated"], hit)
        success = hit.any(axis=0)
        np.testing.assert_array_equal(records["first"], np.where(success, hit.argmax(axis=0) + 1, -1))
    require(summary["successes"] == int(success.sum()), "total hits")
    require(summary["successes_from_far"] == int(success[initial > 0.04].sum()), "subset")
    require(summary["initial_hits"] == int((initial <= 0.04).sum()), "initial")
    require("'success_rate': " in log, "author output")
    rate = float(log.split("'success_rate': ")[1].split(",")[0])
    require(np.isclose(rate, 100 * success.mean()), "author rate")
    return success


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--replay", action="store_true")
    group.add_argument("--split", action="store_true")
    group.add_argument("--results", type=Path)
    args = p.parse_args()
    selected, outcomes, subsets = [], [], []
    with h5py.File(args.h5, "r") as h5:
        if args.split:
            return split_check(h5)
        for seed in (42, 1337, 3407):
            indices = choose(h5, seed)
            selected.extend(indices.tolist())
            xyz = h5["privileged_block_0_pos"]
            initial = np.linalg.norm(xyz[indices] - xyz[indices + 24], axis=1)
            require(np.isfinite(initial).all(), "initial distances")
            far = initial > 0.04
            hits = (replay(h5, indices, seed) if args.replay else
                    verify(h5, indices, seed, args.results, initial))
            print(seed, "all", int(hits.sum()), len(hits), "far", int(hits[far].sum()),
                  int(far.sum()), flush=True)
            outcomes.extend(hits)
            subsets.extend(hits[far])
    require(len(set(selected)) == 150, "repeated evaluation row")
    print("ALL", int(sum(outcomes)), len(outcomes), "FAR", int(sum(subsets)), len(subsets))


if __name__ == "__main__":
    main()
