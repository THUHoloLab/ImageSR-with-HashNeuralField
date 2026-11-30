"""Common finite-domain support for a burst with fixed affine geometry."""
import numpy as np
import torch


def common_support(hlr, wlr, shifts, mag=1, frame_affine=None,
                   shift_margin_lr=0.0):
    """Return a float mask of the common valid region with shape [Hlr, Wlr].

    Each LR pixel integrates a mag-by-mag HR block. Conservative bounds cover
    all HR samples, affine interpolation neighbours, and allowed translations.
    An empty intersection raises ValueError.
    """
    def array(x):
        return x.detach().cpu().double().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)
    sh = array(shifts)
    if sh.ndim != 2 or sh.shape[1] != 2 or not np.isfinite(sh).all():
        raise ValueError('finite [B,2] shifts required')
    if mag < 1 or int(mag) != mag or min(hlr, wlr) < 1:
        raise ValueError('positive integer image dimensions and magnification required')
    if shift_margin_lr < 0:
        raise ValueError('nonnegative geometry bounds required')
    n = len(sh); h, w = hlr * mag, wlr * mag
    aff = np.tile([1., 0., 0., 1., 0., 0.], (n, 1)) if frame_affine is None else array(frame_affine)
    if aff.shape != (n, 6) or not np.isfinite(aff).all():
        raise ValueError('finite [B,6] affine maps required')
    x0 = (np.arange(wlr, dtype=np.float64) * mag + 1)[None, :]
    x1 = x0 + mag - 1
    y0 = (np.arange(hlr, dtype=np.float64) * mag + 1)[:, None]
    y1 = y0 + mag - 1
    valid = np.ones((hlr, wlr), dtype=bool)
    sm = shift_margin_lr * mag
    for b, a in zip(sh, aff):
        def interval(p, q, t):
            lo = p * (x0 if p >= 0 else x1) + q * (y0 if q >= 0 else y1) + t
            hi = p * (x1 if p >= 0 else x0) + q * (y1 if q >= 0 else y0) + t
            return lo, hi
        ax0, ax1 = interval(a[0], a[1], a[4])
        ay0, ay1 = interval(a[2], a[3], a[5])
        # Support includes affine queries within the observed image domain.
        valid &= (ax0 >= 1) & (ax1 <= w) & (ay0 >= 1) & (ay1 <= h)
        # Every bilinear neighbour of the affine query must itself have a
        # nonwrapped Fourier source coordinate throughout shift refinement.
        valid &= (np.floor(ax0) + mag*b[0] - sm >= 1) & (np.ceil(ax1) + mag*b[0] + sm <= w)
        valid &= (np.floor(ay0) + mag*b[1] - sm >= 1) & (np.ceil(ay1) + mag*b[1] + sm <= h)
    if not valid.any():
        raise ValueError('No common finite-domain support under the permitted geometry bounds')
    return torch.from_numpy(valid.astype(np.float32))


def profile_support(hlr, wlr, shifts, cfg, frame_affine=None, valid_mask=None):
    """Apply common geometric support and any supplied binary mask."""
    margin = cfg.shift_clip_pix if cfg.refine_shift else 0.0
    mask = common_support(hlr, wlr, shifts, cfg.mag, frame_affine, margin)
    if valid_mask is not None:
        user = valid_mask.detach().cpu()
        if user.shape != mask.shape or not torch.isfinite(user).all() or not ((user == 0) | (user == 1)).all():
            raise ValueError('Supplied valid_mask must be binary with shape [Hlr,Wlr]')
        mask *= user.float()
    if not mask.any():
        raise ValueError('Supplied valid_mask has no intersection with common support')
    return mask
