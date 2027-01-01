"""P14. Compare logged, re-rendered and expert-replayed Cube frames.

Set P12_DIR to the private P12 eval50 directory and STABLEWM_HOME as in
P11. Run with --src pointing at ProWorld and --out a new private NPZ file.
On headless machines set MUJOCO_GL=egl before starting Python.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from hyper_caps import directions
from proworld_precision import setup
from proworld_verify import choose, require


def read_cases(h5, folder):
    """Preserve P12 ordering, including both windows starting at step 172."""
    with np.load(folder / "cases.npz", allow_pickle=False) as cases:
        episodes, starts, goals = cases["episodes"], cases["starts"], cases["goals"]
    with np.load(folder / "private.npz", allow_pickle=False) as private:
        delta = private["delta"]
    require(delta.shape == (50, 5, 192) and np.isfinite(delta).all(), "P12 residuals")
    require(episodes.shape == starts.shape == (50,) and goals.shape == (50, 3)
            and episodes.dtype.kind in "iu" and starts.dtype.kind in "iu", "P12 cases")
    offsets = h5["ep_offset"][:].astype(np.int64)
    require(np.all((episodes >= 0) & (episodes < len(offsets)))
            and np.all((starts >= 0) & (starts <= 175)), "Invalid P12 window")
    rows = offsets[episodes] + starts.astype(np.int64)
    np.testing.assert_array_equal(rows, choose(h5, 42))
    for row, ep, t in zip(rows, episodes, starts):
        np.testing.assert_array_equal(h5["ep_idx"][row:row + 26], np.full(26, ep))
        np.testing.assert_array_equal(h5["step_idx"][row:row + 26], t + np.arange(26))
    np.testing.assert_allclose(h5["privileged_block_0_pos"][rows + 24], goals,
                               rtol=0, atol=1e-6)
    return rows, delta


def render(env):
    """Use the default front camera, never the state vector returned by step."""
    image = env.render()
    if isinstance(image, dict):
        image = image["front_pixels"]
    require(image.shape == (224, 224, 3) and image.dtype == np.uint8, "Cube RGB")
    return image.copy()


def replay(env, h5, row, seed, actions):
    import mujoco

    # The evaluation goal is t+24. The fifth action block ends at t+25.
    logged = h5["pixels"][row:row + 26:5]
    require(logged.shape == (6, 224, 224, 3) and logged.dtype == np.uint8, "Logged RGB")
    qpos = h5["qpos"][row:row + 26:5]
    qvel = h5["qvel"][row:row + 26:5]
    xyz = h5["privileged_block_0_pos"][row:row + 26:5]
    goal = h5["privileged_block_0_pos"][row + 24]
    quat = h5["privileged_block_0_quat"][row + 24]
    require(all(np.isfinite(x).all() for x in (qpos, qvel, xyz, goal, quat, actions))
            and actions.shape == (25, 5), "Invalid expert trajectory")

    def restore(k):
        env.set_state(qpos=qpos[k], qvel=qvel[k])
        env.set_target_pos(cube_id=0, target_pos=goal, target_quat=quat)
        mujoco.mj_forward(env._model, env._data)
        np.testing.assert_allclose(env._data.qpos, qpos[k], rtol=0, atol=1e-6)
        np.testing.assert_allclose(env._data.qvel, qvel[k], rtol=0, atol=1e-6)
        idx = env._cube_target_mocap_ids[0]
        np.testing.assert_allclose(env._data.mocap_pos[idx], goal, rtol=0, atol=1e-6)
        np.testing.assert_allclose(env._data.mocap_quat[idx], quat, rtol=0, atol=1e-6)
        return render(env)

    env.reset(seed=seed)
    restored = [restore(k) for k in range(6)]
    restore(0)
    env.set_target_pos(0, np.array([0., 0., -5.]))
    mujoco.mj_forward(env._model, env._data)
    mark = int(np.any(restored[0] != render(env), axis=-1).sum())
    simulated = [restore(0)]
    qerr, berr = [], []
    # Keep the complete 25-step prefix even after a goal hit, as in P12.
    for k, action in enumerate(actions, 1):
        _, _, _, truncated, _ = env.step(action.copy())
        require(not truncated, "Truncated expert replay")
        if k % 5 == 0:
            simulated.append(render(env))
            qerr.append(np.max(np.abs(env._data.qpos - qpos[k // 5])))
            cube = env._data.joint("object_joint_0").qpos[:3]
            berr.append(np.linalg.norm(cube - xyz[k // 5]))

    return logged, np.stack(restored), np.stack(simulated), qerr, berr, mark


@torch.inference_mode()
def infer(model, transform, actions, batch):
    """Encode L/R/S and predict P/Q from exactly one L/R frame respectively."""
    n = len(batch)
    a = torch.from_numpy(actions.astype(np.float32)).reshape(n, 1, 5, 25).cuda()
    require(torch.isfinite(a).all().item(), "Invalid standardized actions")
    result = {}
    for j, name in enumerate("LRS"):
        obs = torch.stack([transform(np.ascontiguousarray(frame))
                           for case in batch for frame in case[j]])
        obs = obs.reshape(n, 6, 3, 224, 224).cuda()
        truth = model.encode({"pixels": obs})["hyp_emb"][:, :, 1:]
        require(truth.shape == (n, 6, 192), "Encoded frame alignment")
        result[name] = directions(truth.cpu().numpy())
        if j < 2:
            pred = model.rollout({"pixels": obs[:, None, :1]}, a)["predicted_hyp_emb"]
            require(pred.shape == (n, 1, 6, 193), "Predicted frame alignment")
            result["PQ"[j]] = directions(pred[:, 0, 1:, 1:].cpu().numpy())
    for j, name in enumerate(("qerr", "berr"), 3):
        errors = np.asarray([case[j] for case in batch])
        require(errors.shape == (n, 5) and np.isfinite(errors).all(), name)
        result[name] = errors
    result["mark"] = np.array([case[5] for case in batch])
    return result


def collect(h5, model, transform, env):
    rows, delta = read_cases(h5, Path(os.environ["P12_DIR"]))
    raw = h5["action"][:]
    require(raw.shape == (2010000, 5), "Expected the full Cube Expert action table")
    scaler = StandardScaler().fit(raw[~np.isnan(raw).any(1)])
    batches = []
    for i in range(0, 50, 10):
        windows = rows[i:i + 10]
        actions = np.stack([raw[row:row + 25] for row in windows])
        batch = [replay(env, h5, row, 42 + i + j, actions[j])
                 for j, row in enumerate(windows)]
        normalized = scaler.transform(actions.reshape(-1, 5))
        batches.append(infer(model, transform, normalized, batch))
        print("P14_BATCH", i + len(batch), flush=True)
    result = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
    require(np.max(np.linalg.norm(result["R"][:, 0] - result["S"][:, 0], axis=1))
            < 1e-4, "Unexpected initial rendering mismatch")
    return dict(result, delta=delta)


def main():
    _, _, model, run, output = setup(__doc__)
    import eval_hyperbolic as ev
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    path = run.parent / "p01/public_state.ckpt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612",
            "Expected P01 public model")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    transform = ev.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224,
                  height=224, visualize_info=False, terminate_at_goal=True)
    try:
        with h5py.File(run.parent / "ogbench/cube_single_expert.h5", "r") as h5:
            result = collect(h5, model, transform, env)
    finally:
        env.close()
    with output.open("xb") as f:
        np.savez(f, **result)
    print("P14_COMPLETE", len(result["L"]), flush=True)


if __name__ == "__main__":
    main()
