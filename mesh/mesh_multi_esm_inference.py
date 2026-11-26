"""Inference for the multi-ESM MESH model (:mod:`mesh.mesh_multi_esm`).

Rebuilds :class:`~mesh.mesh_multi_esm.ViTCondDiffusionSRMultiESM` from the
``config.json`` that ``mesh.mesh_multi_esm`` writes into its run directory
(architecture, ESM ids, grid size, normalisation bounds, data selection) and
loads a checkpoint (EMA weights by default). Low-resolution conditioning comes
from the real NetCDF data, rebuilt with the training arguments stored in the
config, so the support/query split matches training.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from mesh.mesh_dataset import NetCDFTimeDataset, build_multi_esm_dataset, denormalize
from mesh.mesh_inference import _load_state_dict
from mesh.mesh_multi_esm import ViTCondDiffusionSRMultiESM
from mesh.mesh_vit_flow import FlowMatchingLinear

_CHECKPOINT_CANDIDATES = ("model_flow_ema.pt", "model_flow_out.pt", "checkpoints/checkpoint_flow.pt")


def load_config(config_path: str | Path) -> dict:
    with open(config_path) as f:
        return json.load(f)


def default_checkpoint(config_path: str | Path) -> Path:
    """First of the files written by ``mesh_multi_esm`` that exists next to ``config.json``."""
    run_dir = Path(config_path).parent
    for name in _CHECKPOINT_CANDIDATES:
        if (run_dir / name).exists():
            return run_dir / name
    raise FileNotFoundError(f"No checkpoint found in {run_dir}; pass --checkpoint")


def load_model(
    config: dict,
    checkpoint_path: str | Path,
    use_ema: bool = True,
    device: str | torch.device = "cpu",
) -> ViTCondDiffusionSRMultiESM:
    """Build the model described by ``config`` and load ``checkpoint_path`` into it."""
    (vmax_tas, vmin_tas), (vmax_pr, vmin_pr) = config["bounds"]["tas"], config["bounds"]["pr"]
    model = ViTCondDiffusionSRMultiESM(
        n_esms=config["n_esms"],
        varmax=(vmax_tas, vmax_pr),
        varmin=(vmin_tas, vmin_pr),
        in_ch=2,
        hr_hw=tuple(config["hr_hw"]),
        lr_regions=config["lr_regions"],
        **config["model"],
    )
    model.load_state_dict(_load_state_dict(str(checkpoint_path), use_ema=use_ema), strict=True)
    return model.to(device).eval()


@torch.no_grad()
def downscale(
    model: ViTCondDiffusionSRMultiESM,
    dataset: NetCDFTimeDataset,
    esm_id: int,
    bounds: dict[str, Sequence[float]],
    indices: Sequence[int],
    n_steps: int = 15,
    sampler: str = "heun",
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Generate HR tas/pr for ``dataset[indices]`` as ESM ``esm_id``, in physical units.

    ``bounds`` is ``{"tas": (vmax, vmin), "pr": (vmax, vmin)}`` from the config. Returns
    ``tas_gen``, ``pr_gen``, ``tas_truth``, ``pr_truth`` and ``indices`` as numpy arrays.
    """
    lr = torch.stack([dataset[i][0] for i in indices]).to(device)
    hr_truth = torch.stack([dataset[i][1] for i in indices]).to(device)

    fm = FlowMatchingLinear(hr_hw=dataset.hr_size, channels=2, device=device)
    sample_fn = fm.sample_heun if sampler == "heun" else fm.sample
    hr_gen = sample_fn(model.for_esm(esm_id), lr, n_steps=n_steps)

    (vmax_tas, vmin_tas), (vmax_pr, vmin_pr) = bounds["tas"], bounds["pr"]
    return {
        "tas_gen": denormalize(hr_gen[:, 0], vmin_tas, vmax_tas).cpu().numpy(),
        "pr_gen": denormalize(hr_gen[:, 1], vmin_pr, vmax_pr).cpu().numpy(),
        "tas_truth": denormalize(hr_truth[:, 0], vmin_tas, vmax_tas).cpu().numpy(),
        "pr_truth": denormalize(hr_truth[:, 1], vmin_pr, vmax_pr).cpu().numpy(),
        "indices": np.asarray(list(indices)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-ESM MESH downscaling inference")
    parser.add_argument("--config", required=True, help="config.json from a mesh_multi_esm run directory")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint .pt (default: model_flow_ema.pt etc. next to the config)")
    parser.add_argument("--esm", required=True, help="ESM name to downscale (must be in the config's esm_ids)")
    parser.add_argument("--tas-data-path", default=None, help="override the training tas data path")
    parser.add_argument("--pr-data-path", default=None, help="override the training pr data path")
    parser.add_argument("--split", choices=["support", "query"], default="query")
    parser.add_argument("--indices", type=str, default=None,
                        help="comma-separated indices into the split (default: first --n-samples)")
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--steps", type=int, default=15, help="ODE integration steps")
    parser.add_argument("--sampler", choices=["euler", "heun"], default="heun")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="mesh_multi_esm_downscaled.npz", help="output .npz path")
    parser.add_argument("--no-ema", action="store_true", help="use raw weights instead of EMA")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.esm not in config["esm_ids"]:
        raise SystemExit(f"Unknown ESM '{args.esm}'; trained ESMs: {sorted(config['esm_ids'])}")
    esm_id = config["esm_ids"][args.esm]
    train_args = config["args"]
    device = torch.device(args.device)

    tasks, bounds = build_multi_esm_dataset(
        args.tas_data_path or train_args["tas_data_path"],
        args.pr_data_path or train_args["pr_data_path"],
        train_args["esm_names"],
        experiments=train_args["experiments"],
        excludes=train_args["excludes"],
        support_frac=train_args["support_frac"],
    )
    if args.esm not in tasks:
        raise SystemExit(f"No data found for ESM '{args.esm}'")
    for var in ("tas", "pr"):
        if not np.allclose(bounds[var], config["bounds"][var]):
            print(f"[inference] warning: {var} bounds from data {bounds[var]} differ from config {config['bounds'][var]}")
    dataset = tasks[args.esm][args.split]
    print(f"[inference] {args.esm} (id={esm_id}) {args.split}: {len(dataset)} samples, hr_size={dataset.hr_size}")

    indices = (
        [int(i) for i in args.indices.split(",")] if args.indices
        else list(range(min(args.n_samples, len(dataset))))
    )

    checkpoint = args.checkpoint or default_checkpoint(args.config)
    model = load_model(config, checkpoint, use_ema=not args.no_ema, device=device)
    print(f"[inference] model loaded from {checkpoint}")

    # Denormalise with the bounds the model was trained with.
    out = downscale(model, dataset, esm_id, config["bounds"], indices,
                    n_steps=args.steps, sampler=args.sampler, device=device)
    np.savez(args.out, **out)

    for var in ("tas", "pr"):
        gen, truth = out[f"{var}_gen"], out[f"{var}_truth"]
        print(f"[inference] {var}: generated range [{gen.min():.3g}, {gen.max():.3g}]  "
              f"MAE vs. ground truth = {np.abs(gen - truth).mean():.4g}")
    print(f"[done] saved {len(indices)} downscaled sample(s) to {args.out}")


if __name__ == "__main__":
    main()
