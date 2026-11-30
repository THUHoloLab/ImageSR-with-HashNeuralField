"""Reconstruct one high-resolution image from a folder of low-resolution frames."""

import argparse
from pathlib import Path


def _integer(minimum):
    def parse(value):
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(f"Expected an integer of at least {minimum}.")
        return number

    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("reconstruct", help="fit an image to one burst")
    fit.add_argument("--input", type=Path, required=True, help="folder of LR frames")
    fit.add_argument("--output", type=Path, required=True, help="new output folder")
    fit.add_argument("--scale", type=_integer(2), default=4)
    fit.add_argument("--mode", choices=("rgb", "gray"), default="rgb")
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.add_argument("--epochs", type=_integer(1), default=150)
    fit.add_argument("--batch-size", type=_integer(1), default=16)
    fit.add_argument("--frames", type=_integer(2), help="use the first N matching frames")
    fit.add_argument("--pattern", default="*", help="filename glob, for example frame_*.png")
    fit.add_argument("--threads", type=_integer(1), help="PyTorch CPU thread count")
    args = parser.parse_args()

    import torch

    from .engine.config import Config
    from .pipeline import run_burst

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    cfg = Config(
        mag=args.scale,
        epoch_max=args.epochs,
        batch_size=args.batch_size,
        lambda_mse=0.3,
        device=args.device,
        early_stop_metric="val",
        early_stop_patience=8,
        verbose=False,
    )
    try:
        result = run_burst(
            args.input, args.output, cfg,
            mode=args.mode, frames=args.frames, pattern=args.pattern,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"hnpsr: {error}\n")
    print(result)

