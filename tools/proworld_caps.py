"""P11. Fit and check the forecast cap on logged Cube Expert windows, offline."""
import hashlib
import json

import numpy as np
import torch

from hyper_caps import angle, directions, features, summarize
from proworld_precision import setup, build_split


def select(train):
    positions, used = [], set()
    for j in range(34816, len(train)):
        ep = int(train.indices[j]) // 172
        if ep >= 9800 or ep in used:
            continue
        used.add(ep)
        positions.append(j)
        if len(positions) == 2048:
            return torch.utils.data.Subset(train, positions)
    raise ValueError("Not enough distinct source episodes")


@torch.inference_mode()
def collect(author, cfg, model):
    train, _, keys = build_split(author, cfg)
    subset = select(train)
    ids = np.asarray([int(train.indices[j]) for j in subset.indices], dtype="<i8")
    print("P11_INDICES", hashlib.sha256(ids.tobytes()).hexdigest(), flush=True)
    safe = author.SafeSequenceDataset(subset, 6, keys, dataset_label="p11", max_retries=1)
    x, errors = [], []
    for batch in torch.utils.data.DataLoader(safe, batch_size=128, num_workers=0):
        obs = batch["pixels"].cuda()
        acts = batch["action"][:, :5].contiguous().cuda()
        if acts.shape != (128, 5, 25) or not torch.isfinite(acts).all():
            raise ValueError("Invalid action window")
        # Exactly one real frame enters the autoregressive predictor.
        result = model.rollout({"pixels": obs[:, None, :1]}, acts[:, None])
        path = result["predicted_hyp_emb"][:, 0, :, 1:].cpu().numpy()
        truth = model.encode({"pixels": obs})["hyp_emb"][:, 1:, 1:].cpu().numpy()
        if path.shape != (128, 6, 192) or truth.shape != (128, 5, 192):
            raise ValueError("Incorrect alignment")
        x.append(features(path, acts.cpu().numpy()))
        errors.append(angle(directions(path[:, 1:]), directions(truth)))
        print("P11_BATCH", len(x), flush=True)
    return np.concatenate(x), np.concatenate(errors)


def main():
    author, cfg, model, run, output = setup(__doc__)
    path = run.parent / "p01/public_state.ckpt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "e5713457f586b94a78e6d8a7163cb56ced2974b51efe194405760633252c8612":
        raise ValueError("Expected P01 public model")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    x, errors = collect(author, cfg, model)
    report = {"sha256": digest}
    for key in ("horizon", "conditional"):
        metrics, head = summarize(x, errors, constant=key == "horizon")
        report[key] = dict(metrics=metrics, head={k: np.asarray(v).tolist() for k, v in head.items()})
        print(key, metrics, flush=True)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
