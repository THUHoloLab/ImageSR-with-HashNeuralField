"""Fit a hash-encoded intensity field to a low-resolution burst."""
import time
import torch
from .net import HNField
from .forward import make_fft_grid, forward_exact, forward_rfft, downsample
from .losses import masked_fd_loss, masked_mse_loss, hessian_loss
from .optim import AdaBelief, TensorAdam
from .support import profile_support


def project_shift(delta, limit):
    """Project each translation axis onto the intersection of zero mean and a box."""
    if limit == 0:
        return torch.zeros_like(delta)
    centred = delta - delta.mean(0, keepdim=True)
    if not (centred.abs() > limit).any():
        return centred
    lo = centred.amin(0)
    hi = centred.amax(0)
    for _ in range(32):
        mid = (lo + hi) * 0.5
        positive = (centred - mid).clamp(-limit, limit).sum(0) > 0
        lo = torch.where(positive, mid, lo)
        hi = torch.where(positive, hi, mid)
    return (centred - (lo + hi) * 0.5).clamp(-limit, limit)


def reconstruct(cube, base_shifts, cfg, valid_mask=None, frame_affine=None):
    """Fit grayscale frames and return the reconstruction, shifts, and fit history."""
    dev = cfg.device
    cube = cube.to(dev).float()
    base_shifts = base_shifts.to(dev).float()
    if frame_affine is not None:
        frame_affine = frame_affine.to(dev).float()
    B, Hlr, Wlr = cube.shape
    H, W = Hlr * cfg.mag, Wlr * cfg.mag

    torch.manual_seed(cfg.seed)
    net = HNField((H, W), cfg.mag, cfg.base_res, cfg.hash_level, cfg.feature_dim,
                  cfg.high_res, cfg.log2_hashmap, cfg.conv_ch, dev)
    params = net.net_params()
    shiftDelta = torch.zeros(B, 2, device=dev)
    Fx, Fy = make_fft_grid((H, W), dev)
    fwd = forward_rfft if cfg.use_rfft else forward_exact

    opt_net = AdaBelief(params, 0.9, 0.99, 1e-15)
    opt_shift = TensorAdam(0.9, 0.999, 1e-15)

    valid_mask = profile_support(Hlr, Wlr, base_shifts, cfg, frame_affine, valid_mask)
    vmask = valid_mask.to(dev).float()                      # [Hlr,Wlr]

    stop_on_val = cfg.early_stop_metric == 'val'
    if stop_on_val:
        nval = max(1, int(round(B * cfg.holdout_frac)))
        val_idx = torch.linspace(0, B - 1, nval, device=dev).round().long().unique()
        train_mask = torch.ones(B, dtype=torch.bool, device=dev); train_mask[val_idx] = False
        train_idx = torch.nonzero(train_mask, as_tuple=False).squeeze(1)
    else:
        train_idx = torch.arange(B, device=dev)

    hist = {'epoch': [], 'loss': [], 'loss_data': [], 'loss_hess': [], 'time': [], 'val': []}
    hist['valid_pixels_lr'] = int(vmask.sum().item())
    hist['support_policy'] = 'fixed_common_full_geometry_bounds'
    best = {'metric': 1e30, 'amp': None, 'epoch': -1}
    bad = 0
    iteration = 0
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epoch_max + 1):
        perm = train_idx[torch.randperm(train_idx.numel(), device=dev)]
        nT = perm.numel()
        refine = cfg.refine_shift and (epoch >= cfg.joint_shift_start_epoch)
        ep = [0.0, 0.0, 0.0]; nb = 0
        for i in range(0, nT, cfg.batch_size):
            iteration += 1
            idx = perm[i:i + cfg.batch_size]
            amp = net()                                     # [H,W]
            if refine:
                delta_b = shiftDelta[idx].detach().clone().requires_grad_(True)
            else:
                delta_b = shiftDelta[idx]
            sh = base_shifts[idx] + delta_b
            aff = frame_affine[idx] if frame_affine is not None else None
            dX = fwd(amp, sh, cfg.mag, Fx, Fy, aff)
            pred = downsample(dX, cfg.mag)                  # [b,Hlr,Wlr]
            vmask_b = vmask.unsqueeze(0).expand(idx.numel(), -1, -1)
            if cfg.data_loss == 'fd':
                ld = masked_fd_loss(pred, cube[idx], vmask_b, cfg.normalize_fd, getattr(cfg, 'fd_sqrt', False))
                if getattr(cfg, 'lambda_mse', 0.0) > 0:        # Intensity MSE term.
                    ld = ld + cfg.lambda_mse * masked_mse_loss(pred, cube[idx], vmask_b)
            else:
                ld = masked_mse_loss(pred, cube[idx], vmask_b)
            lh = cfg.lambda_hessian * hessian_loss(amp, cfg.normalize_hessian, cfg.hessian_eps)
            loss = ld + lh
            if refine and cfg.lambda_shift > 0:
                loss = loss + cfg.lambda_shift * (delta_b ** 2).sum(1).mean()
            for p in params:
                p.grad = None
            loss.backward()
            opt_net.step(iteration, cfg.lr)
            if refine:
                buf = torch.zeros(B, 2, device=dev)
                buf[idx] = delta_b.grad
                shiftDelta = opt_shift.step(shiftDelta, buf, cfg.lr_shift)
                shiftDelta = project_shift(shiftDelta, cfg.shift_clip_pix)
            ep[0] += float(ld) + float(lh); ep[1] += float(ld); ep[2] += float(lh); nb += 1

        do_eval = stop_on_val or epoch % cfg.eval_every == 0 or epoch == cfg.epoch_max
        if do_eval:
            with torch.no_grad():
                amp = net()
                val = float('nan')
                if stop_on_val:
                    sh_v = base_shifts[val_idx] + shiftDelta[val_idx]
                    aff_v = frame_affine[val_idx] if frame_affine is not None else None
                    pv = downsample(fwd(amp, sh_v, cfg.mag, Fx, Fy, aff_v), cfg.mag)
                    vmv = vmask.unsqueeze(0).expand(val_idx.numel(), -1, -1)
                    val = float(masked_fd_loss(pv, cube[val_idx], vmv, cfg.normalize_fd, cfg.fd_sqrt)
                                if cfg.data_loss == 'fd' else masked_mse_loss(pv, cube[val_idx], vmv))
            hist['epoch'].append(epoch); hist['loss'].append(ep[0] / max(nb, 1))
            hist['loss_data'].append(ep[1] / max(nb, 1)); hist['loss_hess'].append(ep[2] / max(nb, 1))
            hist['val'].append(val)
            hist['time'].append(time.perf_counter() - t0)
            if cfg.verbose and (epoch % cfg.eval_every == 0 or epoch == cfg.epoch_max):
                vtxt = f' | val={val:.4e}' if stop_on_val else ''
                print(f'  ep {epoch:4d}/{cfg.epoch_max} | loss={ep[0]/max(nb,1):.4e} '
                      f'data={ep[1]/max(nb,1):.3e} hess={ep[2]/max(nb,1):.3e}{vtxt}')
            if stop_on_val:
                if val < best['metric'] - 1e-9:
                    best.update(metric=val, amp=amp.detach().clone(), epoch=epoch,
                                shifts=(base_shifts + shiftDelta).detach().clone())
                    bad = 0
                else:
                    bad += 1
                    if bad >= cfg.early_stop_patience:
                        if cfg.verbose:
                            print(f'  [early stop] min val loss at ep {best["epoch"]}, stopping at {epoch}')
                        hist.update(selected_epoch=best['epoch'], stopped_epoch=epoch)
                        return best['amp'], best['shifts'], hist

    with torch.no_grad():
        amp = net()
    if stop_on_val and best['amp'] is not None:
        amp = best['amp']                                   # Image with the lowest validation loss.
    hist.update(selected_epoch=best['epoch'] if stop_on_val else cfg.epoch_max, stopped_epoch=cfg.epoch_max)
    if stop_on_val and best['amp'] is not None:
        return amp.detach(), best['shifts'], hist
    return amp.detach(), (base_shifts + shiftDelta).detach(), hist


def reconstruct_rgb(cube, base_shifts, cfg, valid_mask=None, frame_affine=None):
    """Fit RGB frames with a shared field and shared inter-frame geometry."""
    dev = cfg.device
    cube = cube.to(dev).float()                                  # [B,Hlr,Wlr,C]
    base_shifts = base_shifts.to(dev).float()
    if frame_affine is not None:
        frame_affine = frame_affine.to(dev).float()
    B, Hlr, Wlr, C = cube.shape
    H, W = Hlr * cfg.mag, Wlr * cfg.mag
    torch.manual_seed(cfg.seed)
    net = HNField((H, W), cfg.mag, cfg.base_res, cfg.hash_level, cfg.feature_dim,
                  cfg.high_res, cfg.log2_hashmap, cfg.conv_ch, dev, out_ch=C)
    params = net.net_params()
    shiftDelta = torch.zeros(B, 2, device=dev)
    Fx, Fy = make_fft_grid((H, W), dev)
    fwd = forward_rfft if cfg.use_rfft else forward_exact
    opt_net = AdaBelief(params, 0.9, 0.99, 1e-15)
    opt_shift = TensorAdam(0.9, 0.999, 1e-15)
    valid_mask = profile_support(Hlr, Wlr, base_shifts, cfg, frame_affine, valid_mask)
    vmask = valid_mask.to(dev).float()

    stop_on_val = cfg.early_stop_metric == 'val'
    if stop_on_val:
        nval = max(1, int(round(B * cfg.holdout_frac)))
        val_idx = torch.linspace(0, B - 1, nval, device=dev).round().long().unique()
        train_mask = torch.ones(B, dtype=torch.bool, device=dev); train_mask[val_idx] = False
        train_idx = torch.nonzero(train_mask, as_tuple=False).squeeze(1)
    else:
        train_idx = torch.arange(B, device=dev)

    def _dloss(pred, obs, m):
        if cfg.data_loss == 'fd':
            l = masked_fd_loss(pred, obs, m, cfg.normalize_fd, getattr(cfg, 'fd_sqrt', False))
            if getattr(cfg, 'lambda_mse', 0.0) > 0:
                l = l + cfg.lambda_mse * masked_mse_loss(pred, obs, m)
            return l
        return masked_mse_loss(pred, obs, m)

    hist = {'epoch': [], 'val': [], 'time': []}
    hist['valid_pixels_lr'] = int(vmask.sum().item())
    hist['support_policy'] = 'fixed_common_full_geometry_bounds'
    best = {'metric': 1e30, 'amp': None, 'epoch': -1}; bad = 0; iteration = 0
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epoch_max + 1):
        perm = train_idx[torch.randperm(train_idx.numel(), device=dev)]
        nT = perm.numel()
        refine = cfg.refine_shift and (epoch >= cfg.joint_shift_start_epoch)
        for i in range(0, nT, cfg.batch_size):
            iteration += 1
            idx = perm[i:i + cfg.batch_size]
            amp = net()                                         # [H,W,C]
            delta_b = shiftDelta[idx].detach().clone().requires_grad_(True) if refine else shiftDelta[idx]
            sh = base_shifts[idx] + delta_b
            aff = frame_affine[idx] if frame_affine is not None else None
            vmask_b = vmask.unsqueeze(0).expand(idx.numel(), -1, -1)
            ld = amp.new_zeros(()); lh = amp.new_zeros(())
            for c in range(C):
                pred = downsample(fwd(amp[..., c], sh, cfg.mag, Fx, Fy, aff), cfg.mag)
                ld = ld + _dloss(pred, cube[idx, ..., c], vmask_b)
                lh = lh + hessian_loss(amp[..., c], cfg.normalize_hessian, cfg.hessian_eps)
            ld = ld / C; lh = cfg.lambda_hessian * lh / C
            loss = ld + lh
            if refine and cfg.lambda_shift > 0:
                loss = loss + cfg.lambda_shift * (delta_b ** 2).sum(1).mean()
            for p in params:
                p.grad = None
            loss.backward()
            opt_net.step(iteration, cfg.lr)
            if refine:
                buf = torch.zeros(B, 2, device=dev); buf[idx] = delta_b.grad
                shiftDelta = opt_shift.step(shiftDelta, buf, cfg.lr_shift)
                shiftDelta = project_shift(shiftDelta, cfg.shift_clip_pix)

        if stop_on_val or epoch % cfg.eval_every == 0 or epoch == cfg.epoch_max:
            with torch.no_grad():
                amp = net()
                val = float('nan')
                if stop_on_val:
                    sh_v = base_shifts[val_idx] + shiftDelta[val_idx]
                    aff_v = frame_affine[val_idx] if frame_affine is not None else None
                    vmv = vmask.unsqueeze(0).expand(val_idx.numel(), -1, -1)
                    vsum = 0.0
                    for c in range(C):
                        pv = downsample(fwd(amp[..., c], sh_v, cfg.mag, Fx, Fy, aff_v), cfg.mag)
                        vsum = vsum + float(masked_fd_loss(pv, cube[val_idx, ..., c], vmv, cfg.normalize_fd, cfg.fd_sqrt)
                                            if cfg.data_loss == 'fd' else masked_mse_loss(pv, cube[val_idx, ..., c], vmv))
                    val = vsum / C
            hist['epoch'].append(epoch); hist['val'].append(val); hist['time'].append(time.perf_counter() - t0)
            if stop_on_val:
                if val < best['metric'] - 1e-9:
                    best.update(metric=val, amp=amp.detach().clone(), epoch=epoch, shifts=(base_shifts + shiftDelta).detach().clone()); bad = 0
                else:
                    bad += 1
                    if bad >= cfg.early_stop_patience:
                        hist.update(selected_epoch=best['epoch'], stopped_epoch=epoch)
                        return best['amp'], best['shifts'], hist

    with torch.no_grad():
        amp = net()
    if stop_on_val and best['amp'] is not None:
        amp = best['amp']
    hist.update(selected_epoch=best['epoch'] if stop_on_val else cfg.epoch_max, stopped_epoch=cfg.epoch_max)
    if stop_on_val and best['amp'] is not None:
        return amp.detach(), best['shifts'], hist
    return amp.detach(), (base_shifts + shiftDelta).detach(), hist
