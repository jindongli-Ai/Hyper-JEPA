"""P19 and P20. Exchange controls throughout the first five commands.

E2 = expert commands with component 2 taken from CEM. C2 does the reverse.
E24 and C24 exchange both the vertical position and the gripper commands.
P12_DIR and P15_DIR point to the original private runs. Set P18_NPZ for
the independent endpoint comparison. Use --src SRC --out NEW_FILE.npz.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def variants(expert, cem):
    """Exchange entire columns across the block. Append the P20 joint pair last."""
    if (expert.shape != cem.shape or expert.shape != (50, 5, 5)
            or not (np.isfinite(expert).all() and np.isfinite(cem).all())):
        raise ValueError("Expected two aligned sets of 50 five-step commands")
    yield "E", expert
    yield "C", cem
    for name, x, y in (("E", expert, cem), ("C", cem, expert)):
        for axis in range(5):
            a = x.copy()
            a[:, :, axis] = y[:, :, axis]
            yield name + str(axis), a
    for name, x, y in (("E", expert, cem), ("C", cem, expert)):
        a = x.copy()
        a[:, :, [2, 4]] = y[:, :, [2, 4]]
        yield name + "24", a


def report(result):
    from proworld_gap import paired

    with np.load(Path(os.environ["P12_DIR"]) / "cases.npz") as cases:
        episodes = cases["episodes"]
    with np.load(os.environ["P18_NPZ"]) as ref:
        comparisons = {"once": (ref["once"], ref["auto"][:, 1:]),
                       "tf": (ref["tf"][:, 1:], ref["auto"][:, 1:])}
    for key in ("C2", "C4", "C24", "E24"):
        comparisons[key] = (result[key][:, None], result["C"][:, None])
    for key, (active, ref) in comparisons.items():
        stats = paired(active, ref, episodes)
        print("percent reduction", key, 100 * (1 - stats["ratio"]),
              100 * (1 - np.asarray(stats["ratio_ci"])[::-1]))
    for side in ("E", "C"):
        for axis in range(5):
            key = side + str(axis)
            pred = result[key + "_T"] - result[side + "_T"]
            real = result[key + "_Y"] - result[side + "_Y"]
            a, b = (np.linalg.norm(v, axis=1) for v in (pred, real))
            cosine = np.sum(pred * real, axis=1) / np.maximum(1e-12, a * b)
            print("response", key, a.mean(), b.mean(), np.median(cosine),
                  np.linalg.norm(pred - real, axis=1).mean())
        joint, z, grip = (result[side + k] for k in ("24", "2", "4"))
        print("interaction", side, (joint - z - grip + result[side]).mean(),
              "better than either alone", int((joint < np.minimum(z, grip)).sum()))


def collect(h5, env, transform, model):
    import torch
    from sklearn.preprocessing import StandardScaler
    from hyper_caps import angle, directions
    from proworld_controls import read_inputs, restore
    from proworld_domain import read_cases, render

    rows, _ = read_cases(h5, Path(os.environ["P12_DIR"]))
    data = read_inputs(Path(os.environ["P15_DIR"]), h5, rows)
    col = h5["action"][:]
    scaler = StandardScaler().fit(col[np.isfinite(col).all(1)])
    expert = np.stack([col[i:i + 5] for i in rows])
    x = torch.stack([transform(v) for v in data["obs"][:, 0]]).reshape(50, 1, 1, 3, 224, 224).cuda()
    goals = h5["privileged_block_0_pos"][rows + 24]
    rotations = h5["privileged_block_0_quat"][rows + 24]
    result = {}
    for name, commands in variants(expert, data["raw"][:, :5]):
        frames = []
        for j, row in enumerate(rows):
            env.reset(seed=42 + j)
            restore(env, h5["qpos"][row], h5["qvel"][row], goals[j], rotations[j])
            for action in commands[j]:
                env.step(action.copy())
            frames.append(render(env))
        obs = torch.stack([transform(v) for v in frames]).reshape(50, 1, 3, 224, 224).cuda()
        a = scaler.transform(commands.reshape(-1, 5)).reshape(50, 1, 1, 25).astype("float32")
        truth = model.encode({"pixels": obs})["hyp_emb"][:, 0, 1:]
        pred = model.rollout({"pixels": x}, torch.from_numpy(a).cuda())["predicted_hyp_emb"][:, 0, 1, 1:]
        y, t = directions(truth.cpu().numpy()), directions(pred.cpu().numpy())
        e = angle(y, t)
        result[name], result[name + "_Y"], result[name + "_T"] = e, y, t
        print(name, float(e.mean()), float(np.median(e)), int((e < result[name[0]]).sum()), flush=True)
    with np.load(os.environ["P18_NPZ"]) as p:
        for key in ("E", "C"):
            print("max endpoint difference", key, abs(p[key * 2][:, 0] - result[key]).max())
    return result


def main():
    import h5py
    import torch
    from proworld_precision import setup
    _, _, model, run, out = setup(__doc__)
    import eval_hyperbolic as ev
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    path = run.parent / "p01/public_state.ckpt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != (
            "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612"):
        raise ValueError("Expected P01 public model")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    transform = ev.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                  visualize_info=False, terminate_at_goal=True)
    try:
        with torch.inference_mode(), h5py.File(run.parent / "ogbench/cube_single_expert.h5") as h5:
            result = collect(h5, env, transform, model)
    finally:
        env.close()
    report(result)
    with out.open("xb") as f:
        np.savez(f, **result)
    print("P19_P20_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
