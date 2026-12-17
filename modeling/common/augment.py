"""
augment.py - nnU-Net's default 2D training augmentation (v2 defaults: probability
and range per transform, same order), applied per sample to a (C, H, W) image and
its (H, W) target. All channels of a 2.5D stack get the same spatial transform.

Two deliberate deviations, because position is the signal for localization:
  - no mirroring (nnU-Net mirrors every axis; left-right / head-foot flips put the cecum
    in anatomically impossible places)
  - rotation +-15 deg (nnU-Net's 2D default is +-180 deg)

  transform                     p      range
  rotation                      0.2    +-15 deg            } one resampling
  scaling                       0.2    0.7 - 1.4           } (bilinear / nearest)
  gaussian noise                0.1    variance 0 - 0.1
  gaussian blur                 0.2    sigma 0.5 - 1.0, each channel p 0.5
  multiplicative brightness     0.15   0.75 - 1.25
  contrast                      0.15   0.75 - 1.25, range preserved
  simulate low resolution       0.25   zoom 0.5 - 1.0 (down nearest, up cubic), each channel p 0.5
  gamma, inverted image         0.1    0.7 - 1.5, statistics retained
  gamma                         0.3    0.7 - 1.5, statistics retained
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


class NNUNetAugment2D:
    def __init__(self, rot_deg=15.0, p_rot=0.2, scale=(0.7, 1.4), p_scale=0.2, rng=None):
        self.rot, self.p_rot, self.scale, self.p_scale = math.radians(rot_deg), p_rot, scale, p_scale
        self.rng = rng or np.random.default_rng()

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    # ---------------- spatial
    def spatial(self, x, y):
        r = self.rng
        do_rot, do_scale = r.random() < self.p_rot, r.random() < self.p_scale
        if not (do_rot or do_scale):
            return x, y
        a = r.uniform(-self.rot, self.rot) if do_rot else 0.0
        s = r.uniform(*self.scale) if do_scale else 1.0
        # affine_grid maps output coords -> input coords; dividing by s zooms in for s > 1
        theta = torch.tensor([[math.cos(a) / s, -math.sin(a) / s, 0.0],
                              [math.sin(a) / s, math.cos(a) / s, 0.0]], dtype=torch.float32)[None]
        grid = F.affine_grid(theta, (1, 1, *x.shape[-2:]), align_corners=False)
        x = F.grid_sample(x[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        y = F.grid_sample(y[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0].long()
        return x, y

    # ---------------- intensity
    def noise(self, x):
        if self.rng.random() < 0.1:
            x = x + torch.randn_like(x) * math.sqrt(self.rng.uniform(0, 0.1))
        return x

    def blur(self, x):
        if self.rng.random() < 0.2:
            xn = x.numpy().copy()
            for c in range(xn.shape[0]):
                if self.rng.random() < 0.5:
                    xn[c] = ndimage.gaussian_filter(xn[c], self.rng.uniform(0.5, 1.0))
            x = torch.from_numpy(xn)
        return x

    def brightness(self, x):
        if self.rng.random() < 0.15:
            x = x * self.rng.uniform(0.75, 1.25)
        return x

    def contrast(self, x):
        if self.rng.random() < 0.15:
            f = self.rng.uniform(0.75, 1.25)
            mn, mx = x.amin(dim=(1, 2), keepdim=True), x.amax(dim=(1, 2), keepdim=True)
            m = x.mean(dim=(1, 2), keepdim=True)
            x = torch.clamp((x - m) * f + m, mn, mx)
        return x

    def low_res(self, x):
        if self.rng.random() < 0.25:
            h, w = x.shape[-2:]
            out = x.clone()
            for c in range(x.shape[0]):
                if self.rng.random() < 0.5:
                    z = self.rng.uniform(0.5, 1.0)
                    small = F.interpolate(x[None, c:c + 1], size=(max(int(h * z), 1), max(int(w * z), 1)), mode="nearest")
                    out[c] = F.interpolate(small, size=(h, w), mode="bicubic", align_corners=False)[0, 0]
            x = out
        return x

    def _gamma(self, x, invert):
        g = self.rng.uniform(0.7, 1.0) if self.rng.random() < 0.5 else self.rng.uniform(1.0, 1.5)
        if invert:
            x = -x
        m, sd = x.mean(), x.std()
        mn, rg = x.min(), x.max() - x.min()
        x = torch.pow((x - mn) / (rg + 1e-7), g) * rg + mn
        x = (x - x.mean()) / (x.std() + 1e-8) * sd + m  # retain statistics
        return -x if invert else x

    def gamma(self, x):
        if self.rng.random() < 0.1:
            x = self._gamma(x, invert=True)
        if self.rng.random() < 0.3:
            x = self._gamma(x, invert=False)
        return x

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        x, y = self.spatial(x, y)
        for t in (self.noise, self.blur, self.brightness, self.contrast, self.low_res, self.gamma):
            x = t(x)
        return x.contiguous(), y.contiguous()
