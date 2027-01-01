"""P21. Replay the incumbent and two elite means from each fixed P17 pool.

Set STABLEWM_HOME, P12_DIR, P15_DIR, P17_DIR and MUJOCO_GL=egl if headless.
Use --src PROWORLD --out NEW_FILE.npz. Realized costs are diagnostic only.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .hyper_caps import angle, energy
else:
    from hyper_caps import angle, energy


def plans(pool, scores, saved, j, stage):
    """Order is incumbent, stored-score mean, realized-score mean."""
    a, s = saved["a"], saved["score"]
    if (int(saved["j"]) != j or int(saved["stage"]) != stage
            or pool.shape != (300, 5, 25) or scores.shape != (300,)
            or not np.isfinite(pool).all() or not np.isfinite(scores).all()):
        raise ValueError("P15/P17 alignment")
    np.testing.assert_array_equal(a, pool[1:33])
    np.testing.assert_array_equal(s, scores[1:33])
    y, g = saved["Y"], saved["G"]
    if y.shape != (32, 5, 192) or g.shape != (192,):
        raise ValueError("P17 direction shapes")
    for x in (y, g):
        np.testing.assert_allclose(np.linalg.norm(x, axis=-1), 1., atol=1e-6, rtol=0)
    realized = energy(angle(y, g), float(saved["k"]))
    u = pool[0]
    p = a[np.argsort(s, kind="stable")[:3]].mean(0)
    t = a[np.argsort(realized, kind="stable")[:3]].mean(0)
    v, w = (p - u).astype(float), (t - u).astype(float)
    scale = np.linalg.norm(v) * np.linalg.norm(w)
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Undefined update direction")
    return (u, p, t), np.sum(v * w) / scale


def summarize(dist, cosine):
    if (dist.shape != (16, 3, 3, 25) or cosine.shape != (16, 3)
            or not np.isfinite(dist).all() or not np.isfinite(cosine).all() or (dist < 0).any()):
        raise ValueError("Expected 16 starts, 3 rounds and 3 plans per round")
    hit = (dist <= .04).any(-1)
    p, t = hit[:, :, 1], hit[:, :, 2]
    return dict(hits=hit.sum(0).tolist(), median=np.median(cosine, 0).tolist(),
                negative=(cosine < 0).sum(0).tolist(), gain=(t & ~p).sum(0).tolist(),
                loss=(p & ~t).sum(0).tolist())


def collect(h5, env):
    from sklearn.preprocessing import StandardScaler
    from proworld_controls import restore
    from proworld_domain import read_cases
    from proworld_pool import select

    p12, p15, p17 = (Path(os.environ[k]) for k in ("P12_DIR", "P15_DIR", "P17_DIR"))
    if not (p17 / "DONE").is_file():
        raise ValueError("P17 incomplete")
    rows, _ = read_cases(h5, p12)
    with np.load(p12 / "cases.npz") as ref:
        selected = select(ref["episodes"], ref["initial"])
    with np.load(p15 / "inputs.npz") as data:
        pools, scores = data["pools"], data["scores"]
        np.testing.assert_allclose(data["loc"][:, 0], h5["qpos"][rows], atol=1e-6, rtol=0)
    table = h5["action"][:]
    scaler = StandardScaler().fit(table[np.isfinite(table).all(1)])
    dist, cosine = np.empty((16, 3, 3, 25)), np.empty((16, 3))
    for i, j in enumerate(selected):
        row = rows[j]
        goal = h5["privileged_block_0_pos"][row + 24]
        state = (h5["qpos"][row], h5["qvel"][row], goal, h5["privileged_block_0_quat"][row + 24])
        for b, stage in enumerate((1, 15, 30)):
            with np.load(p17 / f"g{3*i+b:02d}.npz") as saved:
                trial, cosine[i, b] = plans(pools[j, b], scores[j, b], saved, j, stage)
            for c, plan in enumerate(trial):
                env.reset(seed=42 + j)
                restore(env, *state)
                for step, action in enumerate(scaler.inverse_transform(plan.reshape(25, 5))):
                    _, _, hit, truncated, _ = env.step(action.copy())
                    d = np.linalg.norm(env._data.joint("object_joint_0").qpos[:3] - goal)
                    if truncated or not np.isfinite(d) or hit != (d <= .04):
                        raise ValueError("Cube success check")
                    dist[i, b, c, step] = d
    return dict(dist=dist, cosine=cosine, j=np.repeat(selected, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0, str(args.src.resolve()))
    import h5py
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224,
                  height=224, visualize_info=False, terminate_at_goal=True)
    try:
        with h5py.File(Path(os.environ["STABLEWM_HOME"]) / "ogbench/cube_single_expert.h5", "r") as h5:
            result = collect(h5, env)
    finally:
        env.close()
    summary = summarize(result["dist"], result["cosine"])
    with args.out.open("xb") as f:
        np.savez(f, **result)
    print("P21_COMPLETE", summary)


if __name__ == "__main__":
    main()
