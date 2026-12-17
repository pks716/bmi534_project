"""
turn a predicted 3D class map (nested box classes: 1 = a40 only,
2 = a20, 3 = cecum box) into one box per level per patient.

  a40 = voxels with class >= 1,  a20 = class >= 2,  cecum = class == 3
Two rules, applied to each level separately:

  union  largest 3D connected component (26-connectivity) -> its bounding box.
         Every slice that predicts anything extends the box, so edge-slice blobs
         and slice-to-slice wobble inflate it.
  vote   (default) slice voting + median rectangle:
           1. per coronal slice: largest 2D blob -> its rectangle and area A(z)
           2. smooth A(z) with a 3-slice running median (a one-slice spike or dip
              must not set the reference or break the run), then
              keep slices with A(z) >= tau * max A (the true box has the same full
              rectangle on every slice it spans, so confident in-box slices have
              large areas; edge slices where the model is unsure have small ones)
           3. keep the one contiguous run of kept slices containing the max slice
              -> front-back extent
           4. in-plane rectangle = median of each edge over the kept slices
              -> one wobbling slice cannot stretch the box
Returns None for a level with no predicted voxels (caller falls back to the
average box and logs it).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

LEVELS = {"a40": 1, "a20": 2, "cecum": 3}
STRUCT = np.ones((3, 3, 3), bool)


def largest_component(m: np.ndarray, structure=None) -> np.ndarray:
    cc, k = ndimage.label(m, structure)
    if k <= 1:
        return m
    return cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)


def box_union(m: np.ndarray):
    idx = np.argwhere(largest_component(m, STRUCT))
    return idx.min(0).astype(float), idx.max(0).astype(float) + 1


def box_vote(m: np.ndarray, tau: float):
    Z = m.shape[2]
    area = np.zeros(Z)
    rect = np.zeros((Z, 4))  # lo0, hi0, lo1, hi1
    for z in range(Z):
        if not m[:, :, z].any():
            continue
        blob = largest_component(m[:, :, z])
        idx = np.argwhere(blob)
        area[z] = len(idx)
        rect[z] = [idx[:, 0].min(), idx[:, 0].max() + 1, idx[:, 1].min(), idx[:, 1].max() + 1]
    # 3-slice running median of the area profile, so a single-slice spike cannot
    # set the reference and a single-slice dip cannot cut the run in two
    # (zero outside the volume, so every window has 3 values: a 2-value edge window
    #  would give half the area and wrongly keep an empty edge slice)
    padded = np.pad(area, 1)
    sm = np.array([np.median(padded[z:z + 3]) for z in range(Z)])
    if sm.max() == 0:  # prediction only on isolated single slices: fall back to raw areas
        sm = area
    zmax = int(np.argmax(sm))
    keep = sm >= tau * sm[zmax]
    z0 = z1 = zmax
    while z0 - 1 >= 0 and keep[z0 - 1]:
        z0 -= 1
    while z1 + 1 < Z and keep[z1 + 1]:
        z1 += 1
    med = np.median(rect[z0:z1 + 1], axis=0)
    return np.array([med[0], med[2], z0], float), np.array([med[1], med[3], z1 + 1], float)


def boxes_from_classmap(cm: np.ndarray, rule: str = "vote", tau: float = 0.5) -> dict:
    out = {}
    for name, level in LEVELS.items():
        m = cm >= level
        if not m.any():
            out[name] = None
        elif rule == "union":
            out[name] = box_union(m)
        else:
            out[name] = box_vote(m, tau)
    return out


def shape_diagnostics(cm: np.ndarray, sp, boxes: dict) -> dict:
    """How blob-like / box-like a prediction is, per level, and whether the boxes nest.
    outside_main_pct  % of predicted voxels not in the largest 3D component
    far_pct           % of predicted voxels > 30 mm from the largest component
    nest_*            child box inside parent box (cecum in a20, a20 in a40)"""
    out = {}
    for name, level in LEVELS.items():
        m = cm >= level
        if not m.any():
            out[f"{name}_outside_main_pct"] = out[f"{name}_far_pct"] = np.nan
            continue
        main = largest_component(m, STRUCT)
        rest = m & ~main
        d = ndimage.distance_transform_edt(~main, sampling=sp) if rest.any() else None
        out[f"{name}_outside_main_pct"] = 100 * rest.sum() / m.sum()
        out[f"{name}_far_pct"] = 100 * (rest & (d > 30)).sum() / m.sum() if d is not None else 0.0
    inside = lambda a, b: a is not None and b is not None and bool(np.all(a[0] >= b[0] - 1e-6) and np.all(a[1] <= b[1] + 1e-6))
    out["nest_cecum_in_a20"] = inside(boxes.get("cecum"), boxes.get("a20"))
    out["nest_a20_in_a40"] = inside(boxes.get("a20"), boxes.get("a40"))
    return out
