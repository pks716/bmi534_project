"""
shared scoring for every localization method (baseline and learned
models), so all methods are scored by literally the same code.

All geometry is 3D and per patient, in voxel-index units of the step 7 grid
(1 x 1 x 4.8 mm, LSP); a box is [lo, hi) per axis, i.e. it spans voxel edges
lo - 0.5 .. hi - 0.5. Distances and volumes are converted to mm with the spacing.

Metrics per case and box type
  iou              3D intersection over union with the ground-truth box
  box_coverage     fraction of the ground-truth box inside the prediction
  cecum_coverage   fraction of the cecum core inside the prediction
  center_err_mm    distance between box centres (+ per axis x/y/z)
  ic_hit           cecum-small intestine interface centre inside the prediction
                   (secondary: a label-derived proxy, not the valve)
"""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

MODELING = Path(__file__).resolve().parent.parent
DATA = MODELING.parent / "data_and_preprocessing"
sys.path.insert(0, str(MODELING / "box_engineering"))
from step1_ileocecal_boxes import cecum_core  # same cecum definition as the GT boxes

BOXES = ("cecum", "a20", "a40")
METRIC_COLS = ["iou", "box_coverage", "cecum_coverage", "center_err_mm", "err_x_mm", "err_y_mm", "err_z_mm", "ic_hit"]


def vec(s):
    return np.array(s.split("x"), float)


def load_cases() -> pd.DataFrame:
    """Per case: spacing, body box, GT boxes (voxel [lo, hi)), interface centre, cecum voxels."""
    boxes = pd.read_csv(MODELING / "box_engineering" / "boxes.csv")
    s7 = pd.read_csv(DATA / "preprocessed_data_after_norm" / "step7_manifest.csv")[["case_id", "mask"]]
    rows = []
    for r in boxes.merge(s7, on="case_id").itertuples():
        sp = vec(r.spacing)
        m = np.asarray(nib.load(DATA / r.mask).dataobj).astype(bool)
        idx = [np.where(m.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
        lab = np.asarray(nib.load(DATA / r.label).dataobj)
        core, _, _ = cecum_core(lab, sp, 5.0)
        d = {"case_id": r.case_id, "image": r.image, "label": r.label, "mask": r.mask, "sp": sp,
             "shape": tuple(int(v) for v in r.shape.split("x")),
             "body_lo": np.array([i[0] for i in idx], float), "body_hi": np.array([i[-1] + 1 for i in idx], float),
             "ic": vec(r.ic_vox), "cecum_vox": np.argwhere(core).astype(np.float32)}
        for b in BOXES:
            d[f"{b}_lo"], d[f"{b}_hi"] = vec(getattr(r, f"{b}_lo_vox")), vec(getattr(r, f"{b}_hi_vox"))
        rows.append(d)
    return pd.DataFrame(rows).set_index("case_id")


# ---------------------------------------------------------------- average box (baseline and fallback)

def rel(case, lo, hi):
    ext = case.body_hi - case.body_lo
    return ((lo + hi) / 2 - case.body_lo) / ext, (hi - lo) / ext


def fit_average_box(cases: pd.DataFrame, ids) -> dict:
    """Median relative centre / relative size / size in mm per box type over `ids`."""
    model = {}
    for b in BOXES:
        c, s, mm = [], [], []
        for i in ids:
            case = cases.loc[i]
            rc, rs = rel(case, case[f"{b}_lo"], case[f"{b}_hi"])
            c.append(rc)
            s.append(rs)
            mm.append((case[f"{b}_hi"] - case[f"{b}_lo"]) * case.sp)
        model[b] = {"center": np.median(c, 0), "size_rel": np.median(s, 0), "size_mm": np.median(mm, 0)}
    return model


def predict_average_box(case, m, variant="rel_scaled"):
    ext = case.body_hi - case.body_lo
    c = case.body_lo + m["center"] * ext
    size = m["size_rel"] * ext if variant == "rel_scaled" else m["size_mm"] / case.sp
    return c - size / 2, c + size / 2


# ---------------------------------------------------------------- scoring

def inside(pts, lo, hi):
    """Voxel centres inside a box spanning voxel edges [lo - 0.5, hi - 0.5]."""
    return np.all((pts >= lo - 0.5) & (pts <= hi - 0.5), axis=-1)


def metrics(case, b, lo, hi) -> dict:
    sp = case.sp
    g_lo, g_hi = case[f"{b}_lo"], case[f"{b}_hi"]
    inter = np.prod(np.clip(np.minimum(hi, g_hi) - np.maximum(lo, g_lo), 0, None) * sp)
    vp, vg = np.prod((hi - lo) * sp), np.prod((g_hi - g_lo) * sp)
    d = ((lo + hi) / 2 - (g_lo + g_hi) / 2) * sp
    return {"iou": inter / (vp + vg - inter), "box_coverage": inter / vg,
            "cecum_coverage": float(inside(case.cecum_vox, lo, hi).mean()),
            "center_err_mm": float(np.linalg.norm(d)),
            "err_x_mm": abs(d[0]), "err_y_mm": abs(d[1]), "err_z_mm": abs(d[2]),
            "ic_hit": bool(inside(case.ic, lo, hi)), "pred_vol_ml": vp / 1000, "gt_vol_ml": vg / 1000}


def summarize(df: pd.DataFrame, group_cols=("method", "box")) -> pd.DataFrame:
    """CV = mean +- SD over fold means; test = mean over test cases."""
    out = []
    for key, d in df.groupby(list(group_cols), sort=False):
        fm = d[d.split == "cv"].groupby("fold")[METRIC_COLS].mean()
        t = d[d.split == "test"][METRIC_COLS]
        r = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        for c in METRIC_COLS:
            r[f"cv_{c}_mean"], r[f"cv_{c}_sd"] = fm[c].mean(), fm[c].std()
            r[f"test_{c}_mean"] = t[c].mean() if len(t) else np.nan
        r["n_folds"] = len(fm)
        out.append(r)
    return pd.DataFrame(out)
