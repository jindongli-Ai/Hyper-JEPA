"""Rebuild the public ProWorld model, then test it with synthetic inputs.

Use the reviewed author source tree and the numeric NPZ produced by
proworld_weights.py. No object checkpoint is unpickled. No benchmark score
is produced by this probe.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def build_config(src, author):
    train = src / "config" / "train"
    cfg = OmegaConf.load(train / "lewm_hyperbolic.yaml")
    del cfg.defaults
    cfg.data = OmegaConf.load(train / "data" / "ogb.yaml")
    # Resolve the simple expression in ogb.yaml without running an eval resolver.
    cfg.data.dataset.num_steps = cfg.wm.history_size + cfg.wm.num_preds
    cfg.subdir = "public_weight"
    author.ensure_hyperbolic_defaults(cfg)
    require(cfg.data.dataset.num_steps == 6 and cfg.data.dataset.frameskip == 5, "sequence")
    return cfg


def load_exact(model, path):
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        require(len(names) == 310 and names == set(expected),
                (len(expected), sorted(set(expected) - names)[:5], sorted(names - set(expected))[:5]))
        state = {}
        for k, ref in expected.items():
            value = torch.from_numpy(data[k])
            require(value.shape == ref.shape and value.dtype == ref.dtype, k)
            require(torch.isfinite(value).all().item(), k)
            state[k] = value
    model.load_state_dict(state, strict=True)
    for k, v in model.state_dict().items():
        require(torch.equal(v, state[k]), k)
    return state


@torch.inference_mode()
def probe(model, device):
    generator = torch.Generator().manual_seed(42)
    frames = torch.randn(2, 1, 3, 224, 224, generator=generator, device="cpu").to(device)
    actions = torch.randn(1, 8, 5, 25, generator=generator, device="cpu").to(device)
    actions[:, 1] = actions[:, 0]
    info = {k: x[None, None].expand(1, 8, -1, -1, -1, -1)
            for k, x in zip(("pixels", "goal"), frames)}
    costs = model.get_cost(info, actions)
    require(tuple(info["predicted_hyp_emb"].shape) == (1, 8, 6, 193), "rollout")
    require(tuple(costs.shape) == (1, 8) and torch.isfinite(costs).all().item(), "cost")
    torch.testing.assert_close(costs[:, 0], costs[:, 1])
    require(costs.max().item() > costs.min().item(), "all candidates tied")
    return dict(cost_min=costs.min().item(), cost_max=costs.max().item(),
                rollout=list(info["predicted_hyp_emb"].shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.src.resolve()))
    import train_hyperbolic as author

    cfg = build_config(args.src, author)
    model = author.build_hyperbolic_world_model(cfg, action_dim=5)
    vit = model.encoder.config
    require((vit.image_size, vit.patch_size, vit.hidden_size, vit.num_hidden_layers,
             vit.num_attention_heads, vit.intermediate_size, vit.layer_norm_eps)
            == (224, 14, 192, 12, 3, 768, 1e-12), "encoder config")
    state = load_exact(model, args.npz)
    print("Strictly loaded", len(state), "tensors", flush=True)
    result = probe(model.eval().requires_grad_(False).to(args.device), args.device)
    result.update(keys=len(state), device=args.device, torch=str(torch.__version__))
    print(json.dumps(result), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.out / "config.yaml", resolve=True)
    torch.save(state, args.out / "public_state.ckpt")
    (args.out / "probe.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
