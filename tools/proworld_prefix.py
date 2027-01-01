"""P18. Exchange the first five commands and intervene on observation history.

Requires P12_DIR, P15_DIR, P14_NPZ, P16_NPZ, STABLEWM_HOME and the P01
environment. The teacher-forced predictions are diagnostic only.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from hyper_caps import angle, directions
from proworld_controls import execute, pixels, read_inputs
from proworld_domain import read_cases
from proworld_precision import setup
from proworld_verify import require


@torch.inference_mode()
def evaluate(model, transform, scaler, images, commands, replace=False):
    """Predict transitions to frames 1..5. A block packs five 5-D actions."""
    require(images.shape == (50, 6, 224, 224, 3) and commands.shape == (50, 25, 5)
            and np.isfinite(commands).all(), "P18 alignment")
    a = scaler.transform(commands.reshape(-1, 5)).reshape(50, 1, 5, 25).astype("float32")
    results = {"auto": []}
    if replace:
        results.update(once=[], tf=[])
    for j in range(0, 50, 10):
        o = pixels(transform, images[j:j + 10])
        batch = torch.from_numpy(a[j:j + 10]).cuda()
        labels = model.encode({"pixels": o})["hyp_emb"][:, 1:, 1:]
        y = directions(labels.cpu().numpy())

        def roll(start, stop, end):
            # States [start,stop) are observed. Commands [start,end) are supplied.
            res = model.rollout({"pixels": o[:, None, start:stop]}, batch[:, :, start:end])
            z = res["predicted_hyp_emb"][:, 0, stop - start:, 1:]
            require(z.shape == (len(o), end - stop + 1, 192), "P18 horizon")
            return directions(z.cpu().numpy())

        results["auto"].append(angle(roll(0, 1, 5), y))
        if replace:
            results["once"].append(angle(roll(0, 2, 5), y[:, 1:]))
            pred = np.concatenate([roll(max(0, t - 2), t + 1, t + 1) for t in range(5)], axis=1)
            results["tf"].append(angle(pred, y))
    return {k: np.concatenate(v) for k, v in results.items()}


def collect(h5, model, transform, env):
    rows, _ = read_cases(h5, Path(os.environ["P12_DIR"]))
    data = read_inputs(Path(os.environ["P15_DIR"]), h5, rows)
    raw = h5["action"][:]
    scaler = StandardScaler().fit(raw[np.isfinite(raw).all(1)])
    expert = np.stack([raw[i:i + 25] for i in rows])
    cem = data["raw"]
    with np.load(os.environ["P14_NPZ"]) as d, np.load(os.environ["P16_NPZ"]) as s:
        values = dict(EE=angle(d["P"], d["S"][:, 1:]), CC=angle(s["raw_pred"], s["raw_truth"]))
    values.update(evaluate(model, transform, scaler, data["obs"], cem, replace=True))
    np.testing.assert_allclose(values["auto"][:, 0], values["tf"][:, 0], atol=1e-6, rtol=0)
    np.testing.assert_allclose(values["once"][:, 0], values["tf"][:, 1], atol=1e-6, rtol=0)
    for key, a, b in (("EC", expert, cem), ("CE", cem, expert)):
        commands = np.concatenate((a[:, :5], b[:, 5:]), axis=1)
        images, distances = [], []
        for j, i in enumerate(rows):
            frames, dist, _ = execute(env, j, commands[j], h5["qpos"][i], h5["qvel"][i],
                                      h5["privileged_block_0_pos"][i + 24],
                                      h5["privileged_block_0_quat"][i + 24])
            images.append(np.concatenate((data["obs"][j, :1], frames)))
            distances.append(dist)
        values[key] = evaluate(model, transform, scaler, np.stack(images), commands)["auto"]
        values[key + "_dist"] = np.stack(distances)
    return values


def main():
    _, _, model, run, out = setup(__doc__)
    import eval_hyperbolic as ev
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    path = run.parent / "p01/public_state.ckpt"
    require(hashlib.sha256(path.read_bytes()).hexdigest()
            == "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612",
            "Expected P01 public model")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    transform = ev.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224,
                  height=224, visualize_info=False, terminate_at_goal=True)
    try:
        with h5py.File(run.parent / "ogbench/cube_single_expert.h5", "r") as h5:
            values = collect(h5, model, transform, env)
    finally:
        env.close()
    for name in ("EE", "EC", "CE", "CC", "auto", "once", "tf"):
        v = values[name]
        print(name, v.mean(0), "steps 10 through 25", v[:, -4:].mean())
    print("improved after one observation",
          (values["auto"][:, 1:].mean(1) > values["once"].mean(1)).sum())
    with out.open("xb") as f:
        np.savez(f, **values)


if __name__ == "__main__":
    main()
