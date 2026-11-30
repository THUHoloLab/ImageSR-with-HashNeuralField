"""Configuration for fitting a neural field to a burst."""
from dataclasses import dataclass


@dataclass
class Config:
    # Forward model and optimization
    mag: int = 4
    epoch_max: int = 150
    batch_size: int = 15
    lr: float = 5e-3
    lr_shift: float = 1e-3
    lambda_hessian: float = 1e-3
    hessian_eps: float = 1e-5
    lambda_shift: float = 0.0
    data_loss: str = 'fd'                 # Gradient residual ('fd') or intensity MSE ('mse').
    lambda_mse: float = 0.0               # Intensity MSE weight in gradient-residual fitting.
    normalize_fd: bool = True
    fd_sqrt: bool = False                 # Evaluate gradients on square-root intensity when enabled.
    normalize_hessian: bool = True
    refine_shift: bool = True
    joint_shift_start_epoch: int = 10
    shift_clip_pix: float = 0.75

    # Hash-convolutional field
    base_res: int = 32
    hash_level: int = 8
    feature_dim: int = 2
    conv_ch: int = 32
    high_res: int = None                  # None -> round((H+W)/2)
    log2_hashmap: int = None              # None -> max(19, ceil(log2(H*W)))

    # Fourier transform and computing device
    use_rfft: bool = True                 # Real-input FFT for Fourier translation.
    device: str = 'cuda'

    # Fitting and validation
    seed: int = 0
    eval_every: int = 10
    verbose: bool = True
    # 'val' reserves a subset of frames and returns the image with the lowest validation loss.
    early_stop_metric: str = None         # None | 'val'
    holdout_frac: float = 0.15
    early_stop_patience: int = 4
