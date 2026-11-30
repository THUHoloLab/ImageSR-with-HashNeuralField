"""Multiresolution spatial hashing and a convolutional image decoder."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PX = np.uint64(1958374283)
_PY = np.uint64(2654435761)
_M32 = np.uint64(0xFFFFFFFF)


def make_coords(hr_size, pix_sz, device):
    """Return the HR coordinates and bounding box.

    Coordinates are indexed in column-major order, with n = i + j * H for row i
    and column j. The array has shape [N, 2] and stores (x, y) for each pixel.
    """
    H, W = hr_size
    xx = np.linspace(-W / 2 * pix_sz, W / 2 * pix_sz, W)        # [W] (cols, x)
    yy = np.linspace(-H / 2 * pix_sz, H / 2 * pix_sz, H)        # [H] (rows, y)
    # The row index varies fastest in the flattened grid.
    X = np.repeat(xx, H)                                        # [N] x varies slow
    Y = np.tile(yy, W)                                          # [N] y varies fast
    coords = np.stack([X, Y], 1).astype(np.float64)            # [N,2]
    bbox = np.array([[xx.min(), yy.min()], [xx.max(), yy.max()]], np.float64)
    return coords, bbox


def hash_table_layout(hr_size, base_res, high_res, level, log2_hashmap):
    """Compute hash-table capacities and offsets for the resolution levels."""
    log_scale = math.log2(high_res / base_res) / (level - 1)
    sizes, offsets, off = [], [], 0
    for l in range(level):
        scale = base_res * (2.0 ** (l * log_scale)) - 1.0
        res = math.ceil(scale) + 1                              # resolution = ceil(scale)+1
        aligned = math.ceil(res * res / 32) * 32
        msz = min(2 ** log2_hashmap, aligned)
        sizes.append(msz)
        offsets.append(off)
        off += msz
    return np.array(sizes, np.int64), np.array(offsets, np.int64), log_scale, off


def _precompute_gather(coords, bbox, sizes, offsets, log_scale, base_res, level):
    """coords [N,2] (x,y). Returns idx [N,level,4] (flat embedding row), w [N,level,4]."""
    N = coords.shape[0]
    x = coords[:, 0]; y = coords[:, 1]
    xmin, ymin = bbox[0, 0], bbox[0, 1]
    xmax, ymax = bbox[1, 0], bbox[1, 1]
    idx = np.empty((N, level, 4), np.int64)
    w = np.empty((N, level, 4), np.float64)
    for l in range(level):
        scale = base_res * (2.0 ** (l * log_scale)) - 1.0
        nx = (x - xmin) / (xmax - xmin) * scale
        ny = (y - ymin) / (ymax - ymin) * scale
        x0 = np.floor(nx); y0 = np.floor(ny)
        fx = nx - x0; fy = ny - y0
        x0u = x0.astype(np.uint64); y0u = y0.astype(np.uint64)
        x1u = (x0 + 1).astype(np.uint64); y1u = (y0 + 1).astype(np.uint64)
        msz = np.uint64(int(sizes[l])); off = int(offsets[l])
        # Four grid corners and their bilinear interpolation weights.
        corners = [(x0u, y0u, (1 - fx) * (1 - fy)),
                   (x1u, y0u, fx * (1 - fy)),
                   (x0u, y1u, (1 - fx) * fy),
                   (x1u, y1u, fx * fy)]
        for c, (cx, cy, cw) in enumerate(corners):
            a = (cx * _PX) & _M32
            b = (cy * _PY) & _M32
            h = (a ^ b) % msz
            idx[:, l, c] = off + h.astype(np.int64)
            w[:, l, c] = cw
    return idx, w


class HashEncoding(nn.Module):
    """Look up and interpolate the multi-resolution features at fixed HR coordinates."""

    def __init__(self, coords, bbox, sizes, offsets, log_scale, base_res, level,
                 feature_len, total_slots, device):
        super().__init__()
        idx, weights = _precompute_gather(coords, bbox, sizes, offsets, log_scale,
                                          base_res, level)
        embedding = 0.002 * torch.rand(total_slots, feature_len) - 0.001
        self.embedding = nn.Parameter(embedding.to(device=device, dtype=torch.float32))
        self.register_buffer("idx", torch.from_numpy(idx).to(device))
        self.register_buffer("weights", torch.from_numpy(weights).to(device=device, dtype=torch.float32))

    def forward(self):
        corner_features = self.embedding[self.idx]  # [N,L,4,F]
        features = (corner_features * self.weights.unsqueeze(-1)).sum(dim=2)
        return features.flatten(start_dim=1)  # [N,L*F]


def depth_to_space_crd(x, r):
    """Rearrange channels into spatial blocks on an NCHW tensor."""
    N, C, H, W = x.shape
    co = C // (r * r)
    # CRD: within each output channel's r*r group, fill the spatial block (row s, col t)
    x = x.view(N, co, r, r, H, W)              # [N, co, s, t, H, W]
    x = x.permute(0, 1, 4, 2, 5, 3)            # [N, co, H, s, W, t]
    return x.reshape(N, co, H * r, W * r)


class SWANDecoder(nn.Module):
    """Decode a feature grid into a raw image field.

    A pixel shuffle is followed by a stride-2 convolution with ReLU and a
    stride-1 convolution. Both convolution kernels are 3 by 3. The final grid
    has the original spatial dimensions.
    """
    def __init__(self, H, W, in_ch=16, conv_ch=32, out_ch=1, device='cuda'):
        super().__init__()
        self.H, self.W = H, W
        self.in_ch = in_ch
        self.conv1 = nn.Conv2d(in_ch // 4, conv_ch, 3, stride=2, padding=0)
        self.conv2 = nn.Conv2d(conv_ch, out_ch, 3, stride=1, padding=0)
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.to(device)

    def feat_to_img(self, feat):
        """Reshape column-major features into a [1, C, H, W] tensor."""
        H, W, C = self.H, self.W, self.in_ch
        # feat [N,C], n=i+j*H -> [W,H,C] (n row-major splits to (j,i)) -> [H,W] then NCHW
        img = feat.reshape(W, H, C).permute(2, 1, 0).unsqueeze(0)   # [1,C,H,W]
        return img.contiguous()

    def forward(self, feat):
        f = self.feat_to_img(feat)                          # [1,16,H,W]
        f = depth_to_space_crd(f, 2)                         # [1,4,2H,2W]
        f = F.pad(f, (0, 1, 0, 1))                           # Right and bottom padding for stride 2.
        f = torch.relu(self.conv1(f))                       # [1,32,H,W]
        f = F.pad(f, (1, 1, 1, 1))                           # 'same' s1
        f = self.conv2(f)                                   # [1,out_ch,H,W]
        out = f[0]                                           # [out_ch,H,W]
        return out[0] if out.shape[0] == 1 else out          # [H,W] (gray) or [C,H,W] (RGB)
