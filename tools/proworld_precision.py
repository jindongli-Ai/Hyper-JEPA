"""P06: replay frozen validation features at three distance precisions.

Run in a separate process with the P04 environment. Never load an object
checkpoint, backpropagate through the encoder, or update the training job.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf


def build_split(author, cfg):
    kwargs = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset = author.swm.data.HDF5Dataset(**kwargs, transform=None)
    resize = not author.dataset_has_preprocessed_pixels(dataset, cfg.img_size)
    transforms = [author.get_img_preprocessor(
        source="pixels", target="pixels", img_size=cfg.img_size, resize=resize)]
    keys = tuple(cfg.data.dataset.keys_to_load)
    for key in keys:
        if not key.startswith("pixels"):
            transforms.append(author.get_column_normalizer(dataset, key, key))
    dataset.transform = author.spt.data.transforms.Compose(*transforms)
    train, val = author.spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split],
        generator=torch.Generator().manual_seed(cfg.seed))
    if (len(train), len(val)) != (1548001, 171999):
        raise ValueError("Unexpected window counts")
    return train, val, keys


def split_batches(author, cfg, *, training=False):
    train, val, keys = build_split(author, cfg)
    return windows(author, train if training else val, keys)


def windows(author, dataset, keys, *, count=4, start=0):
    subset = torch.utils.data.Subset(dataset, range(start, start + count * 128 * 4, 4))
    safe = author.SafeSequenceDataset(subset, 6, keys, dataset_label="precision")
    for batch in torch.utils.data.DataLoader(safe, batch_size=128, num_workers=0):
        yield {k: batch[k] for k in ("pixels", "action")}


@torch.no_grad()
def features(model, batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.encode(dict(pixels=batch["pixels"].cuda(),
                                action=torch.nan_to_num(batch["action"].cuda(),
                                                        posinf=0., neginf=0.)))
        pred = model.predict(out["emb"][:, :3], out["act_emb"][:, :3])
        _, x, stats = model.to_hyperbolic(pred, return_stats=True)
        y = out["hyp_emb"][:, 1:4]
    if x.shape != y.shape or tuple(x.shape[:2]) != (128, 3):
        raise ValueError("Unexpected alignment")
    return x.flatten(0, 1), y.flatten(0, 1), {
        "target_saturated": out["tangent_saturation_fraction"][:, 1:4].mean().item(),
        "pred_saturated": stats["tangent_saturation_fraction"].mean().item(),
        "target_raw_norm": out["raw_tangent_norm"][:, 1:4].mean().item(),
    }


def measure(model, x, y, mode, reference):
    """Compare the identical points, including the gradient wrt predicted points."""
    dtype = torch.float64 if mode == "double" else torch.float32
    pred = x.detach().to(dtype).requires_grad_(True)
    target = y.detach().to(dtype)
    with torch.autocast("cuda", enabled=mode == "amp", dtype=torch.bfloat16):
        distance = model.manifold.pairwise_dist(pred.detach(), target)
        loss = model.contrastive_loss(pred, target, model.manifold)["contrastive_loss"]
    grad, = torch.autograd.grad(loss, pred)
    if not torch.isfinite(distance).all() or not torch.isfinite(grad).all():
        raise ValueError(f"Non-finite values in {mode}")
    d = distance.double()
    eye = torch.eye(len(d), dtype=torch.bool, device=d.device)
    pos = d.diagonal()
    other = d.masked_fill(eye, torch.inf).amin(1)
    return {
        "ce": loss.item(), "grad_norm": grad.norm().item(),
        "constant_rows": (d.amax(1) == d.amin(1)).sum().item(),
        "strict_top1": (pos < other).sum().item(),
        "pos": pos.mean().item(), "neg": d[~eye].mean().item(),
        "mae_to_double": (d - reference).abs().mean().item(),
        "distance_dtype": str(distance.dtype),
    }


def setup(description, *, fraction=0.15, frozen=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.src.resolve()))
    import train_hyperbolic as author

    root = Path(os.environ["STABLEWM_HOME"])
    run = root / "p04_seed42"
    cfg = OmegaConf.load(run / "config.yaml")
    if (cfg.seed, cfg.train_split, cfg.data.dataset.num_steps,
            cfg.data.dataset.frameskip, cfg.wm.history_size, cfg.wm.num_preds,
            cfg.data.dataset.name) != (42, 0.9, 6, 5, 3, 1, "ogbench/cube_single_expert"):
        raise ValueError("Not the P04 configuration")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    author.ensure_hyperbolic_defaults(cfg)
    model = author.build_hyperbolic_world_model(cfg, action_dim=5).eval().cuda()
    if frozen:
        model.requires_grad_(False)
    return author, cfg, model, run, args.out


def main():
    author, cfg, model, run, output = setup(__doc__)
    root = run.parent
    paths = {f"epoch_{i}": run / f"lewm_hyperbolic_epoch_{i}_state.ckpt" for i in (1, 2, 3)}
    paths["public"] = root / "p01/public_state.ckpt"
    batches = list(split_batches(author, cfg))
    result = {}
    for name, path in paths.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload if name == "public" else payload["state_dict"]
        model.load_state_dict(state, strict=True)
        records = []
        for batch in batches:
            x, y, row = features(model, batch)
            reference = model.manifold.pairwise_dist(x.double(), y.double())
            for mode in ("amp", "single", "double"):
                row[mode] = measure(model, x, y, mode, reference)
            records.append(row)
        result[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), batches=records)
        print(name, json.dumps(records[0], allow_nan=False), flush=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
