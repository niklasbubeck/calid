"""Command line handling shared by train.py, test.py and infer.py."""
import argparse
from pathlib import Path

from omegaconf import OmegaConf


def get_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, required=True, help="Path to the experiment config.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Checkpoint to load: either the training session index N of this config "
                             "(outputs/<group>/<config>/train/models/ckpt.N.pt) or a path to a checkpoint file.")
    parser.add_argument("--bs", type=int, default=1, help="Batch size per GPU.")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers.")
    parser.add_argument("--resume", type=str, default="auto", choices=["auto", "overwrite", "none"],
                        help="Training only. auto: continue from the latest checkpoint of this config, "
                             "overwrite: delete existing checkpoints and start from scratch, none: start from scratch.")
    return parser


def load_config(args):
    config = OmegaConf.merge(OmegaConf.load(args.config), vars(args))
    config.checkpoint.exp_name = Path(args.config).stem
    if "dataloader" in config:
        config.dataloader.batch_size = args.bs
        config.dataloader.num_workers = args.num_workers
    return config


def resolve_ckpt(config, ckpt):
    if ckpt is None or ckpt == "None":
        return None
    if ckpt.isdigit():
        return f"{config.checkpoint.path}/{config.checkpoint.exp_name}/train/models/ckpt.{ckpt}.pt"
    return ckpt
