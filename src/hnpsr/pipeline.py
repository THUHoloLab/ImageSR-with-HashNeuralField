"""Load, register, and reconstruct one image sequence."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .engine import data
from .engine.recon import reconstruct, reconstruct_rgb

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _read_burst(source, mode, count, pattern):
    if mode == "gray":
        cube, files = data.load_folder(source, n_frames=count or 0, pattern=pattern)
    else:
        files = data.burst_files(source, pattern)[:count]
        if not files:
            raise FileNotFoundError(f"No frames matching {pattern!r} in {source}.")
        frames = []
        for file in files:
            with Image.open(file) as image:
                frames.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
        cube = torch.from_numpy(np.stack(frames))
    if len(files) < 2 or (count is not None and len(files) != count):
        raise ValueError(f"Expected {count or 'at least two'} LR frames, found {len(files)}.")
    if min(cube.shape[1:3]) < 2 or not torch.isfinite(cube).all():
        raise ValueError("Expected finite LR frames at least two pixels high and wide.")
    return cube


def run_burst(source, output, cfg, *, mode="rgb", frames=None, pattern="*"):
    """Write the reconstruction into a new output directory and return its PNG path."""
    source = Path(source).resolve()
    target = Path(output).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Burst directory not found: {source}")
    if target == source or source in target.parents:
        raise ValueError("Choose an output directory outside the burst directory.")
    if target.exists():
        raise FileExistsError(f"Choose a new output directory: {target}")
    if any(separator in pattern for separator in ("/", "\\", ":")):
        raise ValueError("--pattern matches filenames within the burst directory.")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a CUDA-enabled PyTorch build or --device cpu.")

    cube = _read_burst(source, mode, frames, pattern)
    cfg = replace(cfg, batch_size=min(cfg.batch_size, len(cube)))
    luma = cube if mode == "gray" else torch.from_numpy(np.ascontiguousarray(cube.numpy() @ LUMA))
    shifts = data.estimate_shifts(luma.to(cfg.device)).cpu()
    affine = data.estimate_frame_affine(luma, shifts, cfg.mag)
    solve = reconstruct if mode == "gray" else reconstruct_rgb
    result, _, history = solve(cube, shifts, cfg, frame_affine=affine)
    if history["selected_epoch"] < 1:
        raise RuntimeError("The fit did not select a valid reconstruction epoch.")

    image = result.detach().cpu().numpy()
    if not np.isfinite(image).all():
        raise RuntimeError("The reconstruction contains non-finite intensities.")

    target.mkdir(parents=True)
    np.save(target / "reconstruction.npy", image, allow_pickle=False)
    preview = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    preview_path = target / "reconstruction.png"
    Image.fromarray(preview).save(preview_path)
    return preview_path

