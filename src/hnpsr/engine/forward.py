"""Fourier translation, fixed affine geometry, and detector pixel averaging."""
import torch
import torch.nn.functional as F

PI = torch.pi


def make_fft_grid(hr_size, device, dtype=torch.float32):
    """Return centred frequency grids of shape [H, W] in cycles per HR pixel."""
    H, W = hr_size
    fx = (torch.arange(-(W // 2), W - W // 2, device=device, dtype=dtype)) / W
    fy = (torch.arange(-(H // 2), H - H // 2, device=device, dtype=dtype)) / H
    Fx = fx[None, :].expand(H, W).contiguous()
    Fy = fy[:, None].expand(H, W).contiguous()
    return Fx, Fy


def build_shift_stack(Fx, Fy, shifts, mag):
    """Fx,Fy [H,W] centered; shifts [B,2]=(sx,sy) LR-px -> Hs [B,H,W] complex (fft-native order)."""
    sx = shifts[:, 0].view(-1, 1, 1)
    sy = shifts[:, 1].view(-1, 1, 1)
    phase = (2 * PI * mag) * (Fx[None] * sx + Fy[None] * sy)     # [B,H,W]
    Hs = torch.exp(1j * phase)
    return torch.fft.ifftshift(Hs, dim=(-2, -1))


def affine_warp(x, affine):
    """Apply a fixed affine transform to each frame using bilinear sampling."""
    B, H, W = x.shape
    dt = x.dtype
    Ig = torch.arange(1, H + 1, device=x.device, dtype=dt).view(1, H, 1)
    Jg = torch.arange(1, W + 1, device=x.device, dtype=dt).view(1, 1, W)
    a = affine.to(dt)
    r11, r12, r21, r22 = (a[:, k].view(B, 1, 1) for k in range(4))
    tx, ty = a[:, 4].view(B, 1, 1), a[:, 5].view(B, 1, 1)
    Xs = r11 * Jg + r12 * Ig + tx                                # 1-indexed source col (x)
    Ys = r21 * Jg + r22 * Ig + ty                                # 1-indexed source row (y)
    nx = 2.0 * (Xs - 1) / (W - 1) - 1.0                          # -> grid_sample align_corners
    ny = 2.0 * (Ys - 1) / (H - 1) - 1.0
    grid = torch.stack([nx, ny], -1)                            # [B,H,W,2]
    return F.grid_sample(x.unsqueeze(1), grid, mode='bilinear',
                         padding_mode='border', align_corners=True).squeeze(1)


def affine_warp_exact(x, affine):
    """Evaluate the affine warp by explicit bilinear interpolation.

    The images have shape [B, H, W] and the transforms have shape [B, 6].
    Weights come from the fractional part of each source coordinate. The four
    neighbour indices are clamped to the image border.
    """
    B, H, W = x.shape
    dev, dt = x.device, x.dtype
    Ig = torch.arange(1, H + 1, device=dev, dtype=dt).view(1, H, 1)   # rows i (1..H)
    Jg = torch.arange(1, W + 1, device=dev, dtype=dt).view(1, 1, W)   # cols j (1..W)
    a = affine.to(dt)
    r11, r12, r21, r22 = (a[:, k].view(B, 1, 1) for k in range(4))
    tx, ty = a[:, 4].view(B, 1, 1), a[:, 5].view(B, 1, 1)
    Xs = r11 * Jg + r12 * Ig + tx                                # [B,H,W] source col (x)
    Ys = r21 * Jg + r22 * Ig + ty                                # source row (y)
    X0 = torch.floor(Xs); Xf = Xs - X0
    Y0 = torch.floor(Ys); Yf = Ys - Y0
    X0c = X0.clamp(1, W).long() - 1; X1c = (X0 + 1).clamp(1, W).long() - 1
    Y0c = Y0.clamp(1, H).long() - 1; Y1c = (Y0 + 1).clamp(1, H).long() - 1
    bi = torch.arange(B, device=dev).view(B, 1, 1)
    v00 = x[bi, Y0c, X0c]; v01 = x[bi, Y0c, X1c]
    v10 = x[bi, Y1c, X0c]; v11 = x[bi, Y1c, X1c]
    return ((1 - Xf) * (1 - Yf)) * v00 + (Xf * (1 - Yf)) * v01 \
        + ((1 - Xf) * Yf) * v10 + (Xf * Yf) * v11


def forward_exact(amp, shifts, mag, Fx, Fy, frame_affine=None, affine_exact=False):
    """Forward model with a full-complex Fourier transform."""
    Hs = build_shift_stack(Fx, Fy, shifts, mag)                  # [B,H,W]
    X = torch.fft.fft2(amp.to(torch.complex64))                  # [H,W]
    x = torch.fft.ifft2(X[None] * Hs).real                       # [B,H,W] real
    if frame_affine is not None:
        x = (affine_warp_exact if affine_exact else affine_warp)(x, frame_affine)
    return torch.relu(x)


def forward_rfft(amp, shifts, mag, Fx, Fy, frame_affine=None, affine_exact=False):
    """Forward model with a real-valued Fourier transform."""
    H, W = amp.shape
    sx = shifts[:, 0].view(-1, 1, 1)
    sy = shifts[:, 1].view(-1, 1, 1)
    # fft-native freqs (DC at 0): fx in [0,Wf), fy full
    fy = torch.fft.fftfreq(H, device=amp.device, dtype=amp.dtype)        # [H]
    fx = torch.fft.rfftfreq(W, device=amp.device, dtype=amp.dtype)       # [Wf]
    phase = (2 * PI * mag) * (fx[None, None, :] * sx + fy[None, :, None] * sy)  # [B,H,Wf]
    Hs = torch.exp(1j * phase)
    X = torch.fft.rfft2(amp)                                     # [H,Wf]
    x = torch.fft.irfft2(X[None] * Hs, s=(H, W))                # [B,H,W] real
    if frame_affine is not None:
        x = (affine_warp_exact if affine_exact else affine_warp)(x, frame_affine)
    return torch.relu(x)


def downsample(dX, mag):
    """Average each nonoverlapping mag-by-mag block as one detector-pixel reading."""
    return F.avg_pool2d(dX.unsqueeze(1), mag, stride=mag).squeeze(1)
