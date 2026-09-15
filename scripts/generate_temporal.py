"""Render the spatio-temporal (2D+T) qualitative comparison.

Two modes:

  run        Interpolate the held-out slice of every cardiac frame with a (2D) model
             and render the resulting video next to the ground truth.
  from-test  Re-render the sample/reference GIFs that `test.py` wrote for a 2D+T model
             (e.g. `configs/calid/3d_calid_s_wo.yaml`).

For every subject the following files are written to <out>/<name>/<subject>/:
  temporal.gif, temporal_singleframe.gif, temporal_horizontal.gif, temporal_vertical.gif
  error_map.gif, error_map_{singleframe,horizontal,vertical}.gif and *_viridis.png
The ground truth is written to <out>/gt/<subject>/ in `run` mode.

Examples:
  python scripts/generate_temporal.py run --config configs/diffae/2d_diffae.yaml \
      --ckpt outputs/diffae/2d_diffae/train/models/ckpt.1.pt --max-subjects 2
  python scripts/generate_temporal.py from-test \
      --test-dir outputs/calid/3d_calid_s_wo/test/CaLID-Interpolation --name CaLID-3D
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diffusions.gaussian_diffusion import make_beta_schedule
from src.samplers.spaced_sampler import SpacedSampler
from src.utils import instantiate_from_config, vid_or_image_to_disk

DEFAULT_SAMPLER_CFG = dict(n_timestep=1000, schedule="linear", linear_start=0.0015, linear_end=0.0195, cosine_s=8e-3)


def save_views(out_dir, video, prefix, row, col, reference=None):
    """Save a video [B, C, T, H, W] in [0, 1] plus a single frame and two line profiles over time."""
    views = {
        "": video,
        "_singleframe": video[:, :, 0, :, :],
        "_horizontal": video[:, :, :, row, :],
        "_vertical": video[:, :, :, :, col],
    }
    for suffix, view in views.items():
        vid_or_image_to_disk(os.path.join(out_dir, f"{prefix}{suffix}.gif"), view)

    if reference is None:
        return
    error_map = (video.cpu() - reference.cpu()).abs()
    save_views(out_dir, error_map, "error_map", row, col)
    for suffix, view in [("singleframe", error_map[:, :, 0, :, :]),
                         ("horizontal", error_map[:, :, :, row, :]),
                         ("vertical", error_map[:, :, :, :, col])]:
        plt.imsave(os.path.join(out_dir, f"error_map_{suffix}_viridis.png"),
                   view[0, 0].numpy(), cmap="viridis", vmin=0, vmax=1)


def load_gif(path):
    """Load a GIF as a tensor [1, 3, T, H, W] in [0, 1]."""
    gif = Image.open(path)
    frames = []
    for i in range(gif.n_frames):
        gif.seek(i)
        frames.append(T.ToTensor()(gif.convert("RGB")))
    return torch.stack(frames).unsqueeze(0).permute(0, 2, 1, 3, 4)


@torch.no_grad()
def run(args):
    cfg = OmegaConf.load(args.config)
    if args.ckpt is not None:
        cfg.model.params.ckpt_path = args.ckpt
    model = instantiate_from_config(cfg.model).to(args.device).eval()
    name = args.name or model.__class__.__name__

    ds_cfg = cfg.dataset
    ds_cfg.params.data_path = args.data_path or "${oc.env:CALID_DATA_3D,./data/ukbb_cmr_3d}"
    ds_cfg.params.sbj_file = args.subjects_file
    ds_cfg.params.slice_idx = args.slice_idx
    ds_cfg.params.three_d = True
    loader = DataLoader(instantiate_from_config(ds_cfg), batch_size=1, shuffle=False)

    sampler = SpacedSampler(make_beta_schedule(**cfg.get("sampler_cfg", DEFAULT_SAMPLER_CFG)))
    interpolator = instantiate_from_config({"target": "src.interpolators.general.SphericalLinearInterpolator"})

    for n, batch in enumerate(loader):
        if args.max_subjects is not None and n >= args.max_subjects:
            break
        sa, slice_cond, sbj = batch["sa"], batch["slice_cond"], batch["sbj"].item()
        print(f"Generating temporal frames for {sbj}")
        frames = []
        for t in range(sa.shape[2]):
            frame_batch = dict(
                sa=sa[:, :, t].to(args.device),
                slice_cond=slice_cond[:, :, :, t].to(args.device),
                prev_slice=slice_cond[:, :, 0, t].to(args.device),
                next_slice=slice_cond[:, :, 1, t].to(args.device),
                text_embed=batch["text_embed"],
                sbj=batch["sbj"],
                slice_nr=batch["slice_nr"],
            )
            _, _, pred, _ = model.interpolate(frame_batch, sampler, interpolator, device=args.device,
                                              steps=args.steps, clip_denoised=False, alpha=0.5)
            frames.append(pred)
        pred = (torch.stack(frames, dim=2) / 2 + 0.5).clamp(0, 1).cpu()
        reference = (sa / 2 + 0.5).clamp(0, 1)

        save_views(os.path.join(args.out, name, str(sbj)), pred, "temporal", args.row, args.col, reference=reference)
        save_views(os.path.join(args.out, "gt", str(sbj)), reference, "temporal", args.row, args.col)


def from_test(args):
    subjects = args.subjects or sorted(os.listdir(os.path.join(args.test_dir, "sample")))
    for sbj in subjects:
        sample = load_gif(os.path.join(args.test_dir, "sample", str(sbj), "sample.gif"))
        reference = load_gif(os.path.join(args.test_dir, "reference", str(sbj), "reference.gif"))
        save_views(os.path.join(args.out, args.name, str(sbj)), sample, "temporal", args.row, args.col, reference=reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="outputs/temporal", help="Output directory.")
    parser.add_argument("--row", type=int, default=75, help="Row used for the horizontal line profile.")
    parser.add_argument("--col", type=int, default=52, help="Column used for the vertical line profile.")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_run = sub.add_parser("run", help="Interpolate every frame with a 2D model.")
    p_run.add_argument("--config", required=True, help="Model config, e.g. configs/diffae/2d_diffae.yaml.")
    p_run.add_argument("--ckpt", default=None, help="Checkpoint to load into the model.")
    p_run.add_argument("--data-path", default=None, help="Data root (default: $CALID_DATA_3D).")
    p_run.add_argument("--subjects-file", default=None, help="Text file with one subject ID per line.")
    p_run.add_argument("--max-subjects", type=int, default=None)
    p_run.add_argument("--slice-idx", type=int, default=5, help="Index of the slice to interpolate.")
    p_run.add_argument("--steps", type=int, default=128, help="Number of diffusion steps.")
    p_run.add_argument("--name", default=None, help="Output folder name (default: model class name).")
    p_run.add_argument("--device", default="cuda")

    p_test = sub.add_parser("from-test", help="Re-render GIFs written by test.py.")
    p_test.add_argument("--test-dir", required=True, help="Evaluator folder containing sample/ and reference/.")
    p_test.add_argument("--subjects", nargs="*", default=None, help="Subject IDs (default: all).")
    p_test.add_argument("--name", default="CaLID-3D", help="Output folder name.")

    args = parser.parse_args()
    run(args) if args.mode == "run" else from_test(args)


if __name__ == "__main__":
    main()
