"""P08: paired 64-step diagnostic from copies of P04 epoch 3, with fresh optimizers."""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import time
from types import SimpleNamespace

import torch

from proworld_contrast import fp32_pairwise
from proworld_precision import build_split, setup, windows


def branch(author, cfg, model):
    model.train()
    return SimpleNamespace(
        model=model, sigreg=author.SIGReg(**cfg.loss.sigreg.kwargs).cuda(),
        optimizer=torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.001),
        log_dict=lambda *a, **kw: None)


def update(author, cfg, arm, data, index, guarded):
    torch.manual_seed(42 + index)
    arm.global_step = 9069 + index
    arm.optimizer.zero_grad(set_to_none=True)
    guard = fp32_pairwise(arm.model.manifold) if guarded else nullcontext()
    with guard, torch.autocast("cuda", dtype=torch.bfloat16):
        out = author.hyperbolic_forward(arm, dict(data), "fit", cfg)
    loss = out["loss"]
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(arm.model.parameters(), 1., error_if_nonfinite=True)
    arm.optimizer.step()
    metrics = {k: v.item() for k, v in out.items() if k.endswith("loss")}
    metrics["grad_before_clip"] = norm.item()
    return metrics


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.encode(dict(pixels=data["pixels"], action=torch.nan_to_num(
            data["action"], posinf=0., neginf=0.)))
        acts = out["act_emb"][:, :3]
        pred = [model.to_hyperbolic(model.predict(out["emb"][:, :3], a))[1].flatten(0, 1)
                for a in (acts, acts.roll(1, 0))]
        target = out["hyp_emb"][:, 1:4].flatten(0, 1)
    x, other = [a.float() for a in pred]
    y = target.float()
    ce = model.contrastive_loss(x, y, model.manifold)["contrastive_loss"]
    d = model.manifold.pairwise_dist(x, y)
    if d.shape != (384, 384) or d.dtype != torch.float32:
        raise ValueError("Invalid common readout")
    pos = d.diagonal().clone()
    d.fill_diagonal_(torch.inf)
    mismatched = model.manifold.pairwise_dist(other, y).diagonal()
    return dict(ce=ce.item(), strict_top1=(pos < d.amin(1)).sum().item(),
                true_distance=pos.mean().item(), wrong_distance=mismatched.mean().item(),
                action_gap=(mismatched - pos).mean().item())


def main():
    author, cfg, model, run, output = setup(__doc__, fraction=0.31, frozen=False)
    start = time.monotonic()
    if (cfg.optimizer.lr, cfg.optimizer.weight_decay, cfg.hyperbolic.loss_weights.contrastive,
            cfg.trainer.gradient_clip_val) != (3e-5, 0.001, 0.03, 1.0):
        raise ValueError("Unexpected P04 hyperparameters")
    path = run / "lewm_hyperbolic_epoch_3_state.ckpt"
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    arms = {"amp": branch(author, cfg, model), "guarded": branch(author, cfg, deepcopy(model))}
    train, val, keys = build_split(author, cfg)
    record = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), updates=[], validation=[])
    for i, batch in enumerate(windows(author, train, keys, count=64, start=2048)):
        data = {k: t.cuda() for k, t in batch.items()}
        pair = {k: update(author, cfg, arm, data, i, k == "guarded") for k, arm in arms.items()}
        if i == 0:
            for k in ("pred_loss", "sigreg_loss", "cone_loss", "tangent_loss",
                      "rollout_loss", "rollout_hyp_loss", "tangent_radius_loss"):
                if pair["amp"][k] != pair["guarded"][k]:
                    raise ValueError(f"Unpaired first forward: {k}")
        record["updates"].append(pair)
        if i == 0 or (i + 1) % 8 == 0:
            print("step", i + 1, "seconds", round(time.monotonic() - start, 1),
                  "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  json.dumps(pair, allow_nan=False), flush=True)
    for batch in windows(author, val, keys, count=4, start=2048):
        data = {k: t.cuda() for k, t in batch.items()}
        pair = {k: evaluate(arm.model, data) for k, arm in arms.items()}
        record["validation"].append(pair)
        print("val", json.dumps(pair, allow_nan=False), flush=True)
    if len(record["updates"]) != 64 or len(record["validation"]) != 4:
        raise RuntimeError("Incomplete comparison")
    with output.open("x") as f:
        json.dump(record, f, allow_nan=False)


if __name__ == "__main__":
    main()
