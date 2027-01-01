"""P07: replay a single, shared training-mode projection per batch, without updates."""
from contextlib import contextmanager, nullcontext
import hashlib
import json

import torch
from proworld_precision import setup, split_batches


@contextmanager
def fp32_pairwise(manifold):
    """Override only this instance's pairwise product. Preserve FP64 references."""
    key = "pairwise_minkowski_dot"
    original = getattr(manifold, key)
    if key in vars(manifold) or torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("Expected the unmodified class method and full FP32 matmul")

    def protected(x, y):
        dtype = torch.float64 if torch.float64 in (x.dtype, y.dtype) else torch.float32
        with torch.autocast(x.device.type, enabled=False):
            return original(x.to(dtype), y.to(dtype))

    setattr(manifold, key, protected)
    try:
        yield
    finally:
        delattr(manifold, key)


def project_batch(model, batch):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.encode(dict(pixels=batch["pixels"].cuda(), action=torch.nan_to_num(
            batch["action"].cuda(), posinf=0., neginf=0.)))
        prediction = model.predict(out["emb"][:, :3], out["act_emb"][:, :3])
    pred = prediction.detach().requires_grad_(True)
    tgt = out["emb"].detach().requires_grad_(True)
    # Re-enter autocast to avoid reusing the no-grad projection weight cache.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, targets = model.to_hyperbolic(tgt)
        _, points = model.to_hyperbolic(pred)
    if not torch.equal(targets, out["hyp_emb"]) or tuple(points.shape[:2]) != (128, 3):
        raise ValueError("Projection replay did not reproduce the training features")
    return points.flatten(0, 1), targets[:, 1:4].flatten(0, 1), (pred, tgt)


def probe(model, batch):
    x, y, inputs = project_batch(model, batch)
    params = tuple(model.hyper_projector.parameters())
    results, gradients = {}, {}
    with torch.no_grad():
        ref = model.manifold.pairwise_dist(x.double(), y.double())
    for mode in ("amp", "guarded", "double"):
        guard = fp32_pairwise(model.manifold) if mode == "guarded" else nullcontext()
        a, b = (x.double(), y.double()) if mode == "double" else (x, y)
        with guard, torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "double"):
            d = model.manifold.pairwise_dist(a.detach(), b.detach())
            loss = model.contrastive_loss(a, b, model.manifold)["contrastive_loss"]
        grads = torch.autograd.grad(loss, inputs + params, retain_graph=mode != "double")
        head = torch.cat([g.float().flatten() for g in grads[2:]])
        gradients[mode] = head
        if not all(torch.isfinite(t).all() for t in (*grads, loss, d)):
            raise ValueError(f"Non-finite values in {mode}")
        if mode == "guarded" and d.dtype != torch.float32:
            raise ValueError(f"Expected full precision, got {d.dtype}")
        eye = torch.eye(len(d), device=d.device, dtype=torch.bool)
        results[mode] = dict(
            ce=loss.item(), pred=grads[0].float().norm().item(),
            target=grads[1].float().norm().item(), head=head.norm().item(),
            pos=d.diag().double().mean().item(), neg=d[~eye].double().mean().item(),
            mae_to_double=(d.double() - ref).abs().mean().item(),
            constant_rows=(d.amax(1) == d.amin(1)).sum().item(),
            strict_top1=(d.diag() < d.masked_fill(eye, torch.inf).amin(1)).sum().item())
    results["guarded_head_cosine"] = torch.nn.functional.cosine_similarity(
        gradients["guarded"], gradients["double"], dim=0).item()
    if "pairwise_minkowski_dot" in vars(model.manifold):
        raise RuntimeError("Precision override was not restored")
    return results


def main():
    author, cfg, model, run, output = setup(__doc__)
    path = run / "lewm_hyperbolic_epoch_3_state.ckpt"
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    model.train()
    model.hyper_projector.requires_grad_(True)
    rows = []
    for batch in split_batches(author, cfg, training=True):
        model.load_state_dict(state, strict=True)
        rows.append(probe(model, batch))
        print(json.dumps(rows[-1], allow_nan=False), flush=True)
    if len(rows) != 4:
        raise RuntimeError("Expected four complete batches")
    with output.open("x") as f:
        json.dump(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), batches=rows),
                  f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
