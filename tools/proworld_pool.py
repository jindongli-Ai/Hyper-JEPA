"""P17. Replay fixed P15 candidate pools on 16 distinct Cube episodes.

Set STABLEWM_HOME, P12_DIR, P15_DIR and MUJOCO_GL=egl for headless use.
Pass --src PROWORLD --out NEW_PRIVATE_DIRECTORY. These labels are for
diagnostics only. A complete run contains g00.npz through g47.npz and DONE.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from hyper_caps import directions
from proworld_controls import encode, execute, pixels
from proworld_domain import read_cases
from proworld_precision import setup
from proworld_verify import require


def select(episodes, initial):
    require(episodes.shape == initial.shape == (50,) and np.isfinite(initial).all(),
            "Expected 50 P12 windows")
    far = np.flatnonzero(initial > .04)
    require(len(far) == 35, "P12 initial distance subset")
    picked, seen = [], set()
    for j in np.random.default_rng(42).permutation(far):
        if episodes[j] not in seen:
            seen.add(episodes[j])
            picked.append(int(j))
            if len(picked) == 16:
                return picked
    raise ValueError("Expected 16 distinct source episodes")


def replay(env, j, state, a, scaler, model, transform, first):
    # Only physical execution uses inverse scaling. Predict on the original pool.
    raw = scaler.inverse_transform(a.reshape(-1, 5)).reshape(32, 25, 5)
    require(np.isfinite(raw).all(), "Non-finite physical commands")
    trials = [execute(env, j, action, *state) for action in raw]
    frames = np.stack([trial[0] for trial in trials])
    dist = np.stack([trial[1] for trial in trials])
    truth = encode(model, transform, frames)
    commands = torch.from_numpy(a.astype(np.float32)).cuda()[:, None]
    pred = model.rollout({"pixels": first.expand(32, 1, 1, 3, 224, 224).contiguous()}, commands)
    path = directions(pred["predicted_hyp_emb"][:, 0, 1:, 1:].cpu().numpy())
    require(truth.shape == path.shape == (32, 5, 192) and dist.shape == (32, 25)
            and np.isfinite(dist).all(), "P17 pool alignment")
    return truth, path, dist


@torch.inference_mode()
def collect(h5, model, transform, env, out):
    p12 = Path(os.environ["P12_DIR"])
    rows, _ = read_cases(h5, p12)
    with np.load(p12 / "cases.npz", allow_pickle=False) as ref:
        selected = select(ref["episodes"], ref["initial"])
    with np.load(Path(os.environ["P15_DIR"]) / "inputs.npz", allow_pickle=False) as data:
        pools, scores = data["pools"], data["scores"]
        np.testing.assert_allclose(data["loc"][:, 0], h5["qpos"][rows], atol=1e-6, rtol=0)
    require(pools.shape == (50, 3, 300, 5, 25) and scores.shape == (50, 3, 300)
            and np.isfinite(pools).all() and np.isfinite(scores).all(), "P15 candidates")
    table = h5["action"][:]
    require(table.shape == (2010000, 5), "Cube Expert action table")
    scaler = StandardScaler().fit(table[~np.isnan(table).any(1)])
    k = model.manifold.curvature.double().sqrt().item()
    require(np.isfinite(k) and k > 0, "P01 curvature")
    for i, j in enumerate(selected):
        row = rows[j]
        state = (h5["qpos"][row], h5["qvel"][row], h5["privileged_block_0_pos"][row + 24],
                 h5["privileged_block_0_quat"][row + 24])
        first = pixels(transform, h5["pixels"][row][None, None])[:, None]
        goal = encode(model, transform, h5["pixels"][row + 24][None, None])[0, 0]
        for b, stage in enumerate((1, 15, 30)):
            index = 3 * i + b
            a, score = pools[j, b, 1:33], scores[j, b, 1:33]
            y, t, dist = replay(env, j, state, a, scaler, model, transform, first)
            with (out / f"g{index:02d}.npz").open("xb") as f:
                np.savez(f, j=j, stage=stage, Y=y, T=t, G=goal, dist=dist, score=score, a=a, k=k)
            print("P17_POOL", index, j, stage, flush=True)


def main():
    _, _, model, run, out = setup(__doc__)
    import eval_hyperbolic as ev
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    path = run.parent / "p01/public_state.ckpt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612",
            "Expected P01 public model")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    transform = ev.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    out.mkdir(parents=True, exist_ok=False)
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224,
                  height=224, visualize_info=False, terminate_at_goal=True)
    try:
        with h5py.File(run.parent / "ogbench/cube_single_expert.h5", "r") as h5:
            collect(h5, model, transform, env, out)
    finally:
        env.close()
    (out / "DONE").touch(exist_ok=False)
    print("P17_COMPLETE", 48, flush=True)


if __name__ == "__main__":
    main()
