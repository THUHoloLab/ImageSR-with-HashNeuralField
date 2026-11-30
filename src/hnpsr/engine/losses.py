"""Gradient and intensity residuals with Hessian regularization.

The gradient residual uses finite differences between valid neighbouring
detector pixels. The Hessian penalty uses circular differences on the HR grid.
"""
import torch


def masked_fd_loss(pred, obs, mask, normalize=True, use_sqrt=False):
    """Compute the masked L1 gradient residual over a [B, Hlr, Wlr] burst.

    The default residual uses intensity. The use_sqrt option applies the finite
    differences to square-root intensity.
    """
    valid = mask != 0
    pred = torch.where(valid, pred, 0.0)
    obs = torch.where(valid, obs, 0.0)
    if use_sqrt:
        pred = torch.sqrt(pred.clamp_min(0.0) + 1e-8)
        obs = torch.sqrt(obs.clamp_min(0.0) + 1e-8)
    w = pred - obs
    # Adjacent pixels contribute only when both endpoints are valid.
    mx = mask[..., :, :-1] * mask[..., :, 1:]
    my = mask[..., :-1, :] * mask[..., 1:, :]
    loss = ((w[..., :, 1:] - w[..., :, :-1]).abs() * mx).sum()
    loss = loss + ((w[..., 1:, :] - w[..., :-1, :]).abs() * my).sum()
    if normalize:
        loss = loss / (mx.sum() + my.sum() + 1e-8)
    return loss


def masked_mse_loss(pred, obs, mask):
    d2 = (pred - obs) ** 2
    return (d2 * mask).sum() / (mask.sum() + 1e-8)


def hessian_loss(amp, normalize=True, eps=1e-5):
    """Penalize the Hessian magnitude computed with circular second differences."""
    dwdx = torch.roll(amp, -1, -1) - amp          # cols (x)
    dwdy = torch.roll(amp, -1, -2) - amp          # rows (y)
    dwdxx = torch.roll(dwdx, -1, -1) - dwdx
    dwdyy = torch.roll(dwdy, -1, -2) - dwdy
    dwdxy = torch.roll(dwdx, -1, -2) - dwdx
    loss_map = torch.sqrt(dwdxx ** 2 + dwdyy ** 2 + 2.0 * dwdxy ** 2 + eps)
    loss = loss_map.sum()
    if normalize:
        loss = loss / max(amp.numel(), 1)
    return loss
