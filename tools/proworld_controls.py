"""P16. Re-render P15 states and physically replay three first-plan controls.

Set STABLEWM_HOME, P12_DIR (eval50), P15_DIR (inputs.npz and pred.npz)
and MUJOCO_GL=egl for a headless run. Pass --src PROWORLD --out PRIVATE.npz.
All comparisons cover the same 25 steps without replanning.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from hyper_caps import angle, directions
from proworld_domain import read_cases, render
from proworld_precision import setup
from proworld_verify import require


def read_inputs(folder, h5, rows):
    with np.load(folder / "inputs.npz", allow_pickle=False) as src:
        data = {k: src[k] for k in ("raw", "obs", "loc", "vel", "dist")}
    with np.load(folder / "pred.npz", allow_pickle=False) as src:
        data.update(Y=src["Y"], T=src["T"])
    shapes = dict(raw=(50, 25, 5), obs=(50, 6, 224, 224, 3), dist=(25, 50),
                  loc=(50, 6, 21), vel=(50, 6, h5["qvel"].shape[1]),
                  Y=(50, 5, 192), T=(50, 5, 192))
    for key, shape in shapes.items():
        x = data[key]
        require(x.shape == shape and np.isfinite(x).all(), "P15 " + key)
    require(data["obs"].dtype == np.uint8 and (data["dist"] >= 0).all(), "P15 RGB or distances")
    for key in ("T", "Y"):
        np.testing.assert_allclose(np.linalg.norm(data[key], axis=-1), 1, atol=1e-6, rtol=0)
    for key, name in (("loc", "qpos"), ("vel", "qvel")):
        np.testing.assert_allclose(data[key][:, 0], h5[name][rows], atol=1e-6, rtol=0)
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(data["obs"][i, 0], h5["pixels"][row])
    return data


def variants(raw):
    require(raw.shape == (50, 25, 5) and np.isfinite(raw).all(), "P15 commands")
    yield "raw", raw
    yield "clip", raw.clip(-1, 1)
    # Average inside each five-step block in physical action units.
    means = raw.reshape(50, 5, 5, 5).mean(axis=2)
    yield "smooth", np.repeat(means, 5, axis=1)


def restore(env, pos, vel, goal, quat):
    import mujoco

    env.set_state(qpos=pos, qvel=vel)
    env.set_target_pos(cube_id=0, target_pos=goal, target_quat=quat)
    mujoco.mj_forward(env._model, env._data)
    idx = env._cube_target_mocap_ids[0]
    for actual, expected in ((env._data.qpos, pos), (env._data.qvel, vel),
                             (env._data.mocap_pos[idx], goal), (env._data.mocap_quat[idx], quat)):
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)


def rerender(env, i, data, goal, quat):
    env.reset(seed=42 + i)
    frames = []
    for pos, vel in zip(data["loc"][i], data["vel"][i]):
        restore(env, pos, vel, goal, quat)
        frames.append(render(env))
    return np.stack(frames)


def execute(env, i, actions, start, velocity, goal, quat):
    """Replay to step 25 even when the physical success condition fires early."""
    env.reset(seed=42 + i)
    restore(env, start, velocity, goal, quat)
    frames, distances, positions = [], [], []
    for step, action in enumerate(actions, 1):
        _, _, hit, truncated, _ = env.step(action.copy())
        cube = env._data.joint("object_joint_0").qpos[:3]
        d = np.linalg.norm(cube - goal)
        require(not truncated and np.isfinite(d) and hit == (d <= 0.04), "Cube success check")
        distances.append(d)
        if step % 5 == 0:
            positions.append(env._data.qpos.copy())
            frames.append(render(env))
    return np.stack(frames), np.asarray(distances), np.stack(positions)


def pixels(transform, frames):
    n, t = frames.shape[:2]
    obs = torch.stack([transform(np.ascontiguousarray(x)) for seq in frames for x in seq])
    return obs.reshape(n, t, 3, 224, 224).cuda()


def encode(model, transform, frames):
    obs = pixels(transform, frames)
    z = model.encode({"pixels": obs})["hyp_emb"][:, :, 1:]
    require(z.shape == (*frames.shape[:2], 192), "P16 truth shape")
    return directions(z.cpu().numpy())


def predict(model, transform, scaler, first, commands):
    n = len(commands)
    a = scaler.transform(commands.reshape(-1, 5)).reshape(n, 1, 5, 25).astype(np.float32)
    require(np.isfinite(a).all() and first.shape == (n, 1, 224, 224, 3), "P16 model inputs")
    pred = model.rollout({"pixels": pixels(transform, first)[:, None]}, torch.from_numpy(a).cuda())
    z = pred["predicted_hyp_emb"][:, 0, 1:, 1:]
    require(z.shape == (n, 5, 192), "P16 prediction shape")
    return directions(z.cpu().numpy())


@torch.inference_mode()
def collect(h5, model, transform, env):
    rows, _ = read_cases(h5, Path(os.environ["P12_DIR"]))
    data = read_inputs(Path(os.environ["P15_DIR"]), h5, rows)
    table = h5["action"][:]
    require(table.shape == (2010000, 5), "Cube Expert action table")
    scaler = StandardScaler().fit(table[~np.isnan(table).any(1)])
    start, velocity = h5["qpos"][rows], h5["qvel"][rows]
    xyz = h5["privileged_block_0_pos"]
    goals, quats = xyz[rows + 24], h5["privileged_block_0_quat"][rows + 24]
    far = np.linalg.norm(xyz[rows] - goals, axis=-1) > 0.04
    require(far.sum() == 35, "P12 initial distance subset")

    reencoded, absdiff = [], []
    for j in range(0, 50, 10):
        frames = np.stack([rerender(env, i, data, goals[i], quats[i]) for i in range(j, j + 10)])
        diff = frames.astype(np.int16) - data["obs"][j:j + 10]
        absdiff.append(np.abs(diff).mean(axis=(2, 3, 4)))
        reencoded.append(encode(model, transform, frames))
    result = dict(reencoded=np.concatenate(reencoded), absdiff=np.concatenate(absdiff))
    print("P16_RENDER", "pixel MAE", result["absdiff"].mean(0),
          "angle vs P15", angle(result["reencoded"][:, 1:], data["Y"]).mean(0), flush=True)

    for key, commands in variants(data["raw"]):
        truth, pred, dist, qpos = [], [], [], []
        for j in range(0, 50, 10):
            batch = [execute(env, i, commands[i], start[i], velocity[i], goals[i], quats[i])
                     for i in range(j, j + 10)]
            frames, distances, states = map(np.stack, zip(*batch))
            truth.append(encode(model, transform, frames))
            pred.append(predict(model, transform, scaler, data["obs"][j:j + 10, :1],
                                commands[j:j + 10]))
            dist.append(distances)
            qpos.append(states)
        y, p, d, q = map(np.concatenate, (truth, pred, dist, qpos))
        require(y.shape == p.shape == (50, 5, 192) and d.shape == (50, 25)
                and q.shape == (50, 5, 21) and np.isfinite(q).all(), "P16 " + key)
        result.update({key + "_truth": y, key + "_pred": p, key + "_dist": d, key + "_qpos": q})
        hit = (d <= 0.04).any(1)
        error = angle(p, y)
        print("P16", key, "mean angle", error.mean(), error.mean(0),
              "hits /50", hit.sum(), "initially far /35", hit[far].sum(), flush=True)
        if key == "raw":
            print("P16_RAW_VS_P15", "max distance gap", np.abs(d - data["dist"].T).max(),
                  "max qpos gap", np.abs(q - data["loc"][:, 1:]).max(),
                  "mean truth angle", angle(y, data["Y"]).mean(),
                  "mean prediction angle", angle(p, data["T"]).mean(), flush=True)
    return result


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
    print("P16_COMPLETE", len(result["reencoded"]), flush=True)


if __name__ == "__main__":
    main()
