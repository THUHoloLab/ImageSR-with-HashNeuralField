"""Image-sequence loading and burst registration."""
import os, glob
import numpy as np
import torch

_EXT = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')


def _norm01(cube):
    cmin = cube.min(); cmax = cube.max()
    return cube.sub_(cmin).div_(cmax - cmin + 1e-8)        # Shared intensity range across the burst.


def burst_files(folder, pattern="*"):
    files = (os.path.join(folder, name) for name in glob.glob(pattern, root_dir=folder))
    return sorted(path for path in files if path.lower().endswith(_EXT) and os.path.isfile(path))


def load_folder(folder, n_frames=0, start=0, step=1, sample='block', workers=None, *, pattern="*"):
    """Load a grayscale burst as a [B, Hlr, Wlr] tensor with a shared intensity scale.

    File selection starts with the sorted image filenames and applies start and step.
    Block sampling takes the first n_frames from the slice. Even sampling spaces
    n_frames across the slice. Frames are decoded in parallel and returned in order.
    """
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    files = burst_files(folder, pattern)
    if not files:
        raise FileNotFoundError(f'no images in {folder}')
    files = files[start::step]
    if 0 < n_frames < len(files):
        if sample == 'even':
            sel = np.linspace(0, len(files) - 1, n_frames).round().astype(int)
            files = [files[i] for i in sel]
        else:                                              # 'block': consecutive
            files = files[:n_frames]

    def rd(f):
        with Image.open(f) as im:
            return np.asarray(im if im.mode.startswith('I') else im.convert('L'), np.float32)
    nw = workers or min(16, (os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=nw) as ex:
        frames = list(ex.map(rd, files))                   # ex.map preserves frame order
    cube = torch.from_numpy(np.stack(frames, 0))
    return _norm01(cube), files


def estimate_frame_affine(cube, base_shifts, mag, ref=0):
    """Estimate residual affine geometry in the reference-frame coordinates.

    The input burst has shape [B, H, W]. The initial shifts have shape [B, 2]
    and are given as (sx, sy) in LR pixels. The inverse ECC transform maps moving
    coordinates to the LR reference frame. Conversion to one-indexed HR pixel
    centres uses q_HR = mag * q_LR + (mag + 1) / 2. The returned tensor has shape
    [B, 6] and stores [r11, r12, r21, r22, tx, ty] for the affine warp after
    Fourier translation. The reference and failed registrations use translation only.
    """
    import cv2, os
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)                                          # The worker pool parallelizes over frames.
    c = cube.detach().cpu().numpy() if hasattr(cube, 'detach') else np.asarray(cube)
    bs = base_shifts.detach().cpu().numpy() if hasattr(base_shifts, 'detach') else np.asarray(base_shifts)
    B, H, W = c.shape

    def m2g(x):
        x = x.astype(np.float64); return (x - x.min()) / (x.max() - x.min() + 1e-9)
    ref_u8 = (255 * m2g(c[ref])).astype(np.uint8)
    fa = np.tile(np.array([1, 0, 0, 1, 0, 0], np.float32), (B, 1))
    # Reference t=0; failed ECC falls back to the relative translation b-b_ref.
    fa[:, 4:6] = -mag * bs[ref]
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-6)

    def one(k):
        """Estimate the residual affine transform of one frame."""
        mov_u8 = (255 * m2g(c[k])).astype(np.uint8)
        dx0, dy0 = float(bs[k, 0]), float(bs[k, 1])
        W_cv = np.linalg.inv(np.array([[1, 0, dx0], [0, 1, dy0], [0, 0, 1.0]]))[:2, :].astype(np.float32).copy()
        try:
            _, W_out = cv2.findTransformECC(ref_u8, mov_u8, W_cv, cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            return k, None
        A = np.linalg.inv(np.vstack([W_out, [0, 0, 1]]))[:2, :]   # Moving frame to reference frame.
        centre_hr = np.full(2, (mag + 1) * 0.5)
        t_hr = mag * (A[:, 2] - bs[k]) + (np.eye(2) - A[:, :2]) @ centre_hr
        return k, np.array([A[0, 0], A[0, 1], A[1, 0], A[1, 1], *t_hr], np.float32)

    nfail = 0
    with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4))) as ex:
        for k, v in ex.map(one, (k for k in range(B) if k != ref)):
            if v is None:
                nfail += 1
            else:
                fa[k] = v
    if nfail:
        print(f'[affine] {nfail}/{B-1} frames fell back to phase-correlation translation (ECC non-convergence)')
    return torch.from_numpy(fa)


def estimate_shifts(cube, ref=0, sign=-1.0, fmax=0.25, chunk=256):
    """Estimate subpixel translations from the cross-power spectrum.

    Phase correlation gives an integer shift. A weighted least-squares phase
    fit within the low-frequency band estimates the fractional shift. The result
    has shape [B, 2] and contains zero-mean (sx, sy) offsets in LR pixels, with
    the sign convention used by the forward model. Frames are processed in batches.
    """
    B, H, W = cube.shape
    dev = cube.device
    cf = torch.complex64
    PI = torch.pi
    Fref = torch.fft.fft2(cube[ref].to(cf))
    fy = torch.fft.fftfreq(H, device=dev)[:, None].expand(H, W)
    fx = torch.fft.fftfreq(W, device=dev)[None, :].expand(H, W)
    band = (fy.abs() < fmax) & (fx.abs() < fmax)
    band[0, 0] = False
    w = (Fref.abs() ** 2)[band]
    ay, ax = fy[band], fx[band]
    Syy = (w * ay * ay).sum(); Sxx = (w * ax * ax).sum(); Sxy = (w * ax * ay).sum()
    det = (Syy * Sxx - Sxy * Sxy).clamp_min(1e-30)
    Frc = Fref.conj()
    out = torch.zeros(B, 2, device=dev)
    for i in range(0, B, chunk):
        cb = cube[i:i + chunk].to(cf)
        G = torch.fft.fft2(cb) * Frc                          # [b,H,W]
        cc = torch.fft.ifft2(G / (G.abs() + 1e-8)).real
        idx = cc.view(cb.shape[0], -1).argmax(1)
        ry = (idx // W).float(); rx = (idx % W).float()
        ry = torch.where(ry > H // 2, ry - H, ry)
        rx = torch.where(rx > W // 2, rx - W, rx)
        pc = torch.exp(2j * PI * (fy[None] * ry[:, None, None] + fx[None] * rx[:, None, None]))
        ph = torch.angle(G * pc)[:, band]                     # [b, nband]
        by = -(w[None] * ay[None] * ph).sum(1) / (2 * PI)
        bx = -(w[None] * ax[None] * ph).sum(1) / (2 * PI)
        dy = (Sxx * by - Sxy * bx) / det; dx = (Syy * bx - Sxy * by) / det
        out[i:i + chunk, 0] = sign * (rx + dx)
        out[i:i + chunk, 1] = sign * (ry + dy)
    return out - out.mean(0, keepdim=True)
