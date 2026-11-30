"""Represent a high-resolution intensity image with a hash-convolutional neural field."""
import math
import torch
import torch.nn as nn
from .hashfield import HashEncoding, SWANDecoder, make_coords, hash_table_layout


class HNField(nn.Module):
    def __init__(self, hr_size, mag, base_res=32, hash_level=8, feature_dim=2,
                 high_res=None, log2_hashmap=None, conv_ch=32, device='cuda',
                 pix_sz=None, out_ch=1):
        super().__init__()
        H, W = hr_size
        self.H, self.W = H, W
        self.out_ch = out_ch
        if pix_sz is None:
            pix_sz = 10.86 / mag                      # The coordinate scale cancels in normalization.
        if high_res is None:
            high_res = round((H + W) / 2)             # SWAN default
        if log2_hashmap is None:
            log2_hashmap = max(19, math.ceil(math.log2(H * W)))   # Capacity exponent from the HR grid size.
        coords, bbox = make_coords((H, W), pix_sz, device)
        sizes, offsets, log_scale, total = hash_table_layout(
            (H, W), base_res, high_res, hash_level, log2_hashmap)
        self.hash = HashEncoding(coords, bbox, sizes, offsets, log_scale, base_res,
                                 hash_level, feature_dim, total, device=device)
        self.decoder = SWANDecoder(H, W, hash_level * feature_dim, conv_ch, out_ch,
                                   device=device)
        self.to(device)

    def predict_raw(self):
        return self.decoder(self.hash())              # [H,W] (out_ch=1) or [C,H,W] (out_ch>1)

    def forward(self):
        amp = 0.5 * (1.0 + torch.sin(self.predict_raw()))    # [H,W] or [C,H,W], in [0,1]
        return amp if amp.dim() == 2 else amp.permute(1, 2, 0).contiguous()  # -> [H,W] or [H,W,C]

    def net_params(self):
        """All learnables (embedding + conv weights/biases) for the field optimizer."""
        return [self.hash.embedding, self.decoder.conv1.weight, self.decoder.conv1.bias,
                self.decoder.conv2.weight, self.decoder.conv2.bias]
