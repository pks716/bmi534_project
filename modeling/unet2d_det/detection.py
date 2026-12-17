"""
detection.py - YOLO / FCOS-style anchor-free box detection head on a plain UNet,
one box per level (a40, a20, cecum) per coronal slice, at full 1 mm resolution.

Output channels of the UNet (per pixel), for level L in (a40, a20, cecum):
  obj[L]         objectness logit: "this pixel is in the central region of box L"
  dist[L, 0:4]   distances (mm = pixels) from the pixel centre to the box's
                 low / high edge along axis 0 (left-right) and axis 1 (head-foot)
                 = softplus(raw) * DIST_SCALE (always positive)
  layout: [obj a40, obj a20, obj cecum, 4 x dist a40, 4 x dist a20, 4 x dist cecum]
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

LEVEL_NAMES = ("a40", "a20", "cecum")   # mask >= 1, >= 2, >= 3
N_LEVELS = 3
OUT_CHANNELS = N_LEVELS * 5
OUT_CHANNELS_NESTED = N_LEVELS + 4 + (N_LEVELS - 1) * 6
DIST_SCALE = 32.0
CENTER_FRAC = 0.25                       # central 50% of width and height
W_GIOU, W_L1 = 2.0, 1.0
TOPK = 64
MIN_POS_PER_SLICE = 500   # ~1/10 of the positive pixels of a slice inside the box


def out_channels(nested: bool = False) -> int:
    return OUT_CHANNELS_NESTED if nested else OUT_CHANNELS


def split_outputs(raw: torch.Tensor, nested: bool = False):
    """raw (B, 15 or 19, H, W) -> obj logits (B, 3, H, W), distances mm (B, 3, 4, H, W)."""
    obj = raw[:, :N_LEVELS]
    if not nested:
        dist = F.softplus(raw[:, N_LEVELS:].float()).view(raw.shape[0], N_LEVELS, 4, *raw.shape[-2:]) * DIST_SCALE
        return obj, dist
    B, H, W = raw.shape[0], *raw.shape[-2:]
    d = F.softplus(raw[:, N_LEVELS:N_LEVELS + 4].float()) * DIST_SCALE        # a40 (B, 4, H, W)
    dists = [d]
    for li in range(1, N_LEVELS):
        s = N_LEVELS + 4 + (li - 1) * 6
        f = torch.softmax(raw[:, s:s + 6].float().view(B, 2, 3, H, W), 2)       # (B, axis, [lo margin, inner, hi margin])
        w0, w1 = d[:, 0] + d[:, 1], d[:, 2] + d[:, 3]                          # parent width per axis
        lo0, lo1 = d[:, 0] - f[:, 0, 0] * w0, d[:, 2] - f[:, 1, 0] * w1
        # high side = inner width - low side, so the width is exactly fraction * parent (> 0, no cancellation)
        d = torch.stack([lo0, f[:, 0, 1] * w0 - lo0, lo1, f[:, 1, 1] * w1 - lo1], 1)
        dists.append(d)
    return obj, torch.stack(dists, 1)


def slice_targets(y: torch.Tensor):
    """y (B, H, W) nested classes -> has (B, 3), box (B, 3, 4) [lo0, hi0, lo1, hi1] voxel [lo, hi),
    pos (B, 3, H, W) bool, dist (B, 3, 4, H, W) target distances in pixels."""
    B, H, W = y.shape
    dev = y.device
    ii = torch.arange(H, device=dev, dtype=torch.float32)[:, None].expand(H, W)
    jj = torch.arange(W, device=dev, dtype=torch.float32)[None, :].expand(H, W)
    has = torch.zeros(B, N_LEVELS, dtype=torch.bool, device=dev)
    box = torch.zeros(B, N_LEVELS, 4, device=dev)
    pos = torch.zeros(B, N_LEVELS, H, W, dtype=torch.bool, device=dev)
    dist = torch.zeros(B, N_LEVELS, 4, H, W, device=dev)
    for li in range(N_LEVELS):
        m = y >= li + 1
        rows, cols = m.any(2), m.any(1)                           # (B, H), (B, W)
        h = rows.any(1)
        has[:, li] = h
        if not h.any():
            continue
        lo0 = rows.float().argmax(1).float()
        hi0 = H - torch.flip(rows, [1]).float().argmax(1).float()
        lo1 = cols.float().argmax(1).float()
        hi1 = W - torch.flip(cols, [1]).float().argmax(1).float()
        box[:, li] = torch.stack([lo0, hi0, lo1, hi1], 1)
        c0, c1 = (lo0 + hi0 - 1) / 2, (lo1 + hi1 - 1) / 2
        r0 = torch.clamp(CENTER_FRAC * (hi0 - lo0), min=0.5)
        r1 = torch.clamp(CENTER_FRAC * (hi1 - lo1), min=0.5)
        p = ((ii[None] - c0[:, None, None]).abs() <= r0[:, None, None]) & \
            ((jj[None] - c1[:, None, None]).abs() <= r1[:, None, None]) & h[:, None, None]
        pos[:, li] = p
        # distances from pixel centre to the voxel-edge box boundaries (lo - 0.5, hi - 0.5)
        dist[:, li, 0] = ii[None] - (lo0[:, None, None] - 0.5)
        dist[:, li, 1] = (hi0[:, None, None] - 0.5) - ii[None]
        dist[:, li, 2] = jj[None] - (lo1[:, None, None] - 0.5)
        dist[:, li, 3] = (hi1[:, None, None] - 0.5) - jj[None]
    return has, box, pos, dist


def giou_from_dist(pd: torch.Tensor, td: torch.Tensor) -> torch.Tensor:
    """GIoU between boxes given as distances (N, 4) [d0lo, d0hi, d1lo, d1hi] from the same pixel."""
    pa = (pd[:, 0] + pd[:, 1]) * (pd[:, 2] + pd[:, 3])
    ta = (td[:, 0] + td[:, 1]) * (td[:, 2] + td[:, 3])
    iw = torch.minimum(pd[:, 0], td[:, 0]) + torch.minimum(pd[:, 1], td[:, 1])
    ih = torch.minimum(pd[:, 2], td[:, 2]) + torch.minimum(pd[:, 3], td[:, 3])
    inter = iw.clamp(min=0) * ih.clamp(min=0)
    union = pa + ta - inter
    cw = torch.maximum(pd[:, 0], td[:, 0]) + torch.maximum(pd[:, 1], td[:, 1])
    ch = torch.maximum(pd[:, 2], td[:, 2]) + torch.maximum(pd[:, 3], td[:, 3])
    enc = cw * ch
    iou = inter / union.clamp(min=1e-6)
    return iou - (enc - union) / enc.clamp(min=1e-6)


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return a * (1 - pt) ** gamma * ce


def detection_loss(raw: torch.Tensor, y: torch.Tensor, nested: bool = False, levels=None, valid=None,
                   min_pos: float = MIN_POS_PER_SLICE) -> dict:
    """levels: list of level indices to train (e.g. [1] = a20 only, sequential cascade); None = all.
    valid (B, H, W) bool: pixels whose objectness counts (positives always do); None = all.
    min_pos: floor of the positive count per slice (scaled by the area for deep-supervision levels)."""
    obj, dist = split_outputs(raw, nested)
    _, _, pos, tdist = slice_targets(y)
    if levels is not None:
        obj, dist, pos, tdist = obj[:, levels], dist[:, levels], pos[:, levels], tdist[:, levels]
    obj = obj.float()
    # normalise by #positives (FCOS), floored at MIN_POS_PER_SLICE per slice so a batch with no
    # (or very few) positives - e.g. consecutive validation slices outside the box - stays on scale
    n_pos = pos.sum().clamp(min=min_pos * y.shape[0]).float()
    fl = focal_loss(obj, pos.float())
    if valid is not None:
        fl = fl * (valid[:, None] | pos).float()
    l_obj = fl.sum() / n_pos
    if pos.any():
        pd = dist.permute(0, 1, 3, 4, 2)[pos]          # (N, 4)
        td = tdist.permute(0, 1, 3, 4, 2)[pos]
        l_giou = (1 - giou_from_dist(pd, td)).mean()
        l_l1 = (pd - td).abs().mean() / DIST_SCALE
    else:  # no positive pixel in the batch (all slices outside every box)
        # a plain zero: raw.sum() * 0 overflows to inf in fp16 and gives NaN
        l_giou = l_l1 = torch.zeros((), device=raw.device)
    total = l_obj + W_GIOU * l_giou + W_L1 * l_l1
    return {"total": total, "obj": l_obj.detach(), "giou": l_giou.detach(), "l1": l_l1.detach()}


# ---------------------------------------------------------------- decoding

def _weighted_median(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """v, w (..., K) -> weighted median over K."""
    sv, idx = v.sort(-1)
    sw = torch.gather(w, -1, idx)
    cw = sw.cumsum(-1)
    k = (cw >= 0.5 * cw[..., -1:]).float().argmax(-1, keepdim=True)
    return torch.gather(sv, -1, k)[..., 0]


@torch.no_grad()
def decode_slices(raw: torch.Tensor, X: int, Y: int, nested: bool = False):
    """raw (S, 15 or 19, H, W) -> conf (S, 3), boxes (S, 3, 4) [lo0, hi0, lo1, hi1] voxel units,
    restricted to the unpadded X x Y region."""
    obj, dist = split_outputs(raw, nested)
    p = torch.sigmoid(obj.float())[:, :, :X, :Y]                       # (S, 3, X, Y)
    dist = dist[..., :X, :Y]
    S = p.shape[0]
    flat = p.reshape(S, N_LEVELS, -1)
    k = min(TOPK, flat.shape[-1])
    w, idx = flat.topk(k, -1)                                          # (S, 3, k)
    ii = (idx // Y).float()
    jj = (idx % Y).float()
    d = dist.reshape(S, N_LEVELS, 4, -1)
    dk = torch.gather(d, -1, idx[:, :, None, :].expand(-1, -1, 4, -1))  # (S, 3, 4, k)
    edges = torch.stack([ii - dk[:, :, 0] + 0.5, ii + dk[:, :, 1] + 0.5,
                         jj - dk[:, :, 2] + 0.5, jj + dk[:, :, 3] + 0.5], 2)   # voxel [lo, hi)
    boxes = torch.stack([_weighted_median(edges[:, :, e], w) for e in range(4)], -1)
    return flat.max(-1).values, boxes


VOTE_MODE = "max"   # slice-vote run selection: "max" (run around the peak, the locked rule) or "sum"


def _vote(c: np.ndarray, tau: float, z_lo: int = 0, z_hi: int | None = None, mode: str | None = None):
    """Confidence voting within slices [z_lo, z_hi): 3-slice median smoothing, keep slices
    >= tau * max, contiguous run -> (z0, z1) inclusive.
    mode "max" (default, locked rule): the run around the maximum-confidence slice.
    mode "sum": of all contiguous runs above tau * max, the one with the largest summed (smoothed)
    confidence (ties: the run holding the maximum) - a short burst of spurious high-confidence slices
    can no longer win over a long run (slice_vote_rule/PREREGISTRATION.md)."""
    mode = VOTE_MODE if mode is None else mode
    z_hi = len(c) if z_hi is None else z_hi
    sm = np.array([np.median(np.pad(c, 1)[z:z + 3]) for z in range(len(c))])[z_lo:z_hi]
    c = c[z_lo:z_hi]
    if sm.max() < tau * c.max():  # a 1-slice box: smoothing removed the peak, use raw confidences
        sm = c
    zmax = int(np.argmax(sm))
    keep = sm >= tau * sm[zmax]
    if mode == "sum":
        runs, start = [], None
        for z, k in enumerate(list(keep) + [False]):
            if k and start is None:
                start = z
            elif not k and start is not None:
                runs.append((start, z - 1))
                start = None
        z0, z1 = max(runs, key=lambda r: (sm[r[0]:r[1] + 1].sum(), r[0] <= zmax <= r[1]))
        return z_lo + z0, z_lo + z1
    z0 = z1 = zmax
    while z0 - 1 >= 0 and keep[z0 - 1]:
        z0 -= 1
    while z1 + 1 < len(sm) and keep[z1 + 1]:
        z1 += 1
    return z_lo + z0, z_lo + z1


def boxes_3d(conf: np.ndarray, slice_boxes: np.ndarray, tau: float = 0.5, nested: bool = False) -> dict:
    """conf (Z, 3), slice_boxes (Z, 3, 4) -> {level: (lo xyz, hi xyz)} by confidence voting.
    nested: each inner level is voted within its parent's slices and clipped to the parent box."""
    out = {}
    for li, name in enumerate(LEVEL_NAMES):
        if nested and li:
            plo, phi = out[LEVEL_NAMES[li - 1]]
            z0, z1 = _vote(conf[:, li], tau, int(plo[2]), int(phi[2]))
        else:
            z0, z1 = _vote(conf[:, li], tau)
        med = np.median(slice_boxes[z0:z1 + 1, li], axis=0)
        lo, hi = np.array([med[0], med[2], z0], float), np.array([med[1], med[3], z1 + 1], float)
        if nested and li:
            lo = np.clip(lo, plo, phi)
            hi = np.clip(hi, lo, phi)
        out[name] = (lo, hi)
    return out
