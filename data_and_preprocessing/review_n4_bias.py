"""
measure how strong the intensity bias field is in both
datasets before deciding whether N4 belongs in the pipeline. Read-only on the
data; 
"""
from __future__ import annotations

import argparse
import glob
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

from step4_orient import reorient_to

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "preprocessed_data_after_orient" / "step4_manifest.csv"
DEFAULT_TARGET = HERE.parent / "MRE_Stricturing_Crohns_Convert_dcm2niix" / "CCF_Stricture_MRE_list"
DEFAULT_OUT = HERE / "review_n4_bias"

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
DATASET_COLORS = {"114-set": "#2a78d6", "stricturing": "#eb6834"}
BEFORE_COLOR, AFTER_COLOR = "#2a78d6", "#eb6834"
MILD, STRONG = 1.2, 1.5


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


INPLANE = np.zeros((3, 3, 3), bool)
INPLANE[:, :, 1] = ndimage.generate_binary_structure(2, 1)  # axis 2 = coronal slice


def body_mask(x: np.ndarray, frac: float = 0.03) -> np.ndarray:
    """Body vs air. Otsu is NOT used: on HASTE it splits bright (fat, fluid) from
    dark tissue (muscle, organs) instead of body from air. A low threshold
    (frac x p99) separates body from the near-zero background in both datasets
    (114-set: median 0.03% of label voxels fall outside the mask).
    Per-slice hole filling pads the head/foot edges, because the body leaves the
    FOV there and gaps would otherwise never be enclosed."""
    m = x > frac * np.percentile(x, 99)
    m = ndimage.binary_opening(m, INPLANE, iterations=2)  # background noise specks
    cc, k = ndimage.label(m)
    if k > 1:
        m = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
    m = ndimage.binary_closing(m, INPLANE, iterations=3)
    out = np.zeros_like(m)
    for z in range(m.shape[2]):  # bowel gas is ~0 intensity inside the body
        s = np.pad(m[:, :, z], ((0, 0), (1, 1)), constant_values=True)
        out[:, :, z] = ndimage.binary_fill_holes(s)[:, 1:-1]
    return out


def run_n4(x: np.ndarray, mask: np.ndarray, spacing, shrink=(4, 4, 1), iters=(50, 50, 50, 50)):
    """Returns (corrected, field) at full resolution. Arrays are (X, Y, Z);
    SimpleITK wants (Z, Y, X) so transpose on the way in and out."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(x.transpose(2, 1, 0)).astype(np.float32))
    img.SetSpacing([float(s) for s in spacing])
    msk = sitk.GetImageFromArray(np.ascontiguousarray(mask.transpose(2, 1, 0)).astype(np.uint8))
    msk.CopyInformation(img)
    small = sitk.Shrink(img, list(shrink))
    small_m = sitk.Shrink(msk, list(shrink))
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations(list(iters))
    n4.Execute(small, small_m)
    log_field = n4.GetLogBiasFieldAsImage(img)
    field = np.exp(sitk.GetArrayFromImage(log_field)).transpose(2, 1, 0)
    return x / np.maximum(field, 1e-6), field


def field_metrics(field: np.ndarray, mask: np.ndarray) -> dict:
    f = field[mask]
    f = f / np.median(f)
    p1, p5, p95, p99 = np.percentile(f, [1, 5, 95, 99])
    rows = np.where(mask.any(axis=(0, 2)))[0]  # axis 1 = superior in LSP
    third = max(len(rows) // 3, 1)
    lo_rows, hi_rows = rows[:third], rows[-third:]
    fm = field / np.median(field[mask])
    bottom = np.median(fm[:, lo_rows, :][mask[:, lo_rows, :]])
    top = np.median(fm[:, hi_rows, :][mask[:, hi_rows, :]])
    return {"field_p95_p5": p95 / p5, "field_p99_p1": p99 / p1, "field_cv": float(f.std() / f.mean()),
            "si_gradient": float(max(top, bottom) / min(top, bottom))}


def class_cv(x: np.ndarray, lab: np.ndarray, min_vox=500) -> float:
    cvs = []
    for c in range(1, 11):
        v = x[lab == c]
        if v.size >= min_vox and v.mean() > 0:
            cvs.append(v.std() / v.mean())
    return float(np.median(cvs)) if cvs else np.nan


def pick_ours(man: pd.DataFrame, n: int) -> pd.DataFrame:
    groups = [g for _, g in man.groupby("sx")]
    per = max(n // len(groups), 1)
    picks = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(per, len(g))).astype(int)] for g in groups])
    rest = man.drop(picks.index)
    if len(picks) < n:
        picks = pd.concat([picks, rest.iloc[np.linspace(0, len(rest) - 1, n - len(picks)).astype(int)]])
    return picks.head(n)


def pick_target(root: Path, n: int) -> list[tuple[str, str]]:
    by_pt = {}
    for f in sorted(glob.glob(str(root / "*" / "*" / "*" / "*" / "*" / "*.nii.gz"))):
        series = Path(f).parts[-3]
        if not (re.search(r"cor", series, re.I) and re.search(r"haste", series, re.I)) or re.search(r"loc", series, re.I):
            continue
        partial = bool(re.search(r"up|low|compose", series, re.I))
        pid = Path(f).relative_to(root).parts[0]
        # prefer a full-FOV series per patient
        if pid not in by_pt or (by_pt[pid][1] and not partial):
            by_pt[pid] = (f, partial)
    pids = sorted(by_pt)
    idx = np.linspace(0, len(pids) - 1, min(n, len(pids))).astype(int)
    return [(pids[i], by_pt[pids[i]][0]) for i in idx]


def volume_figure(name, x, field, corr, mask, spacing, m: dict, out: Path):
    sx, sy = spacing[:2]
    z = int(np.argmax(mask.sum(axis=(0, 1))))
    lo, hi = np.percentile(x[mask], [0.5, 99.5])
    clo, chi = np.percentile(corr[mask], [0.5, 99.5])
    fn = field / np.median(field[mask])
    fig = plt.figure(figsize=(14, 4.6), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.2], wspace=0.15)
    a0, a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(4))
    kw = dict(origin="lower", aspect=sy / sx, interpolation="nearest")
    a0.imshow(np.clip((x[:, :, z].T - lo) / (hi - lo), 0, 1), cmap="gray", **kw)
    a0.set_title("original", fontsize=9, color=INK)
    fv = np.ma.masked_where(~mask[:, :, z].T, fn[:, :, z].T)
    vmax = max(1.5, float(np.percentile(fn[mask], 99.5)))
    im = a1.imshow(fv, cmap="Blues", vmin=min(0.6, float(np.percentile(fn[mask], 0.5))), vmax=vmax, **kw)
    a1.set_facecolor("#000000")
    a1.set_title("estimated bias field (÷ median)", fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=a1, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    a2.imshow(np.clip((corr[:, :, z].T - clo) / (chi - clo), 0, 1), cmap="gray", **kw)
    a2.set_title("N4 corrected", fontsize=9, color=INK)
    for a in (a0, a1, a2):
        a.set_xticks([]), a.set_yticks([])
    # head-foot profile: median body intensity per row, normalised to overall median
    rows = np.where(mask.any(axis=(0, 2)))[0]
    pb = [np.median(x[:, r, :][mask[:, r, :]]) for r in rows]
    pa = [np.median(corr[:, r, :][mask[:, r, :]]) for r in rows]
    mm = rows * sy
    a3.plot(np.array(pb) / np.median(x[mask]), mm, color=BEFORE_COLOR, lw=2, label="original")
    a3.plot(np.array(pa) / np.median(corr[mask]), mm, color=AFTER_COLOR, lw=2, label="N4 corrected")
    a3.set_xlabel("median body intensity per row (÷ volume median)", fontsize=8, color=MUTED)
    a3.set_ylabel("foot → head, mm", fontsize=8, color=MUTED)
    a3.tick_params(labelsize=7, colors=MUTED)
    for sp in ("top", "right"):
        a3.spines[sp].set_visible(False)
    a3.grid(color="#e6e5e0", linewidth=0.6)
    a3.legend(fontsize=7, frameon=False)
    extra = (f"   class CV {m['class_cv_before']:.3f} → {m['class_cv_after']:.3f}"
             if not np.isnan(m.get("class_cv_before", np.nan)) else "")
    fig.suptitle(f"{name}   field p95/p5 = {m['field_p95_p5']:.2f}   p99/p1 = {m['field_p99_p1']:.2f}   "
                 f"head-foot gradient = {m['si_gradient']:.2f}{extra}",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / f"{name}.png", dpi=100, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def summary_figure(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, col, title in ((axes[0], "field_p95_p5", "bias field p95/p5 inside body"),
                           (axes[1], "si_gradient", "head-foot field gradient")):
        for k, (ds, g) in enumerate(df.groupby("dataset", sort=False)):
            y = k + (rng.random(len(g)) - 0.5) * 0.3
            ax.scatter(g[col], y, s=36, c=DATASET_COLORS[ds], linewidths=0, alpha=0.85)
            ax.scatter([g[col].median()], [k], s=160, marker="|", c=INK, linewidths=2)
        ax.set_yticks(range(df.dataset.nunique()), list(dict.fromkeys(df.dataset)), fontsize=9, color=INK)
        ax.set_ylim(-0.6, df.dataset.nunique() - 0.4)
        if col == "field_p95_p5":
            ax.axvspan(1.0, MILD, color="#e6e5e0", alpha=0.6, lw=0)
            ax.axvline(STRONG, color=MUTED, lw=0.8, ls="--")
            ax.text(1.005, df.dataset.nunique() - 0.5, "mild", fontsize=7, color=MUTED, va="top")
            ax.text(STRONG + 0.005, df.dataset.nunique() - 0.5, "strong", fontsize=7, color=MUTED, va="top")
        ax.set_xlabel("ratio (1.0 = no bias; tick = median)", fontsize=8, color=MUTED)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color="#e6e5e0", linewidth=0.6)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.savefig(out / "field_strength_by_dataset.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--target-root", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=10, help="volumes per dataset")
    args = ap.parse_args()
    (args.out / "volumes").mkdir(parents=True, exist_ok=True)
    log = Log(args.out / "n4_log.txt")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(8)

    jobs = []
    for r in pick_ours(pd.read_csv(args.manifest), args.n).itertuples():
        jobs.append(("114-set", f"case_{r.case_id:03d}", HERE / r.image, HERE / r.label))
    for pid, f in pick_target(args.target_root, args.n):
        jobs.append(("stricturing", pid, Path(f), None))
    log(f"review_n4_bias  {sum(j[0] == '114-set' for j in jobs)} x 114-set, "
        f"{sum(j[0] == 'stricturing' for j in jobs)} x stricturing")

    rows = []
    for ds, vid, ip, lp in jobs:
        t0 = time.time()
        img = reorient_to(nib.load(ip))
        x = img.get_fdata(dtype=np.float32)
        sp = [float(s) for s in img.header.get_zooms()[:3]]
        mask = body_mask(x)
        corr, field = run_n4(x, mask, sp)
        m = {"dataset": ds, "id": vid, "src": str(ip.relative_to(HERE.parent)),
             "spacing": "x".join(f"{s:.2f}" for s in sp), "shape": "x".join(map(str, x.shape)),
             "body_frac": round(float(mask.mean()), 3), **field_metrics(field, mask)}
        if lp is not None:
            lab = np.asarray(nib.load(lp).dataobj)
            m["class_cv_before"] = class_cv(x, lab)
            m["class_cv_after"] = class_cv(corr, lab)
        m["n4_seconds"] = round(time.time() - t0, 1)
        rows.append(m)
        name = f"{'114' if ds == '114-set' else 'stricturing'}_{vid}"
        volume_figure(name, x, field, corr, mask, sp, m, args.out / "volumes")
        log(f"  {ds:<12} {vid:<9} {m['spacing']:<15} p95/p5 {m['field_p95_p5']:.2f}  "
            f"p99/p1 {m['field_p99_p1']:.2f}  cv {m['field_cv']:.3f}  head-foot {m['si_gradient']:.2f}"
            + (f"  classCV {m['class_cv_before']:.3f}->{m['class_cv_after']:.3f}" if lp is not None else "")
            + f"  ({m['n4_seconds']}s)")

    df = pd.DataFrame(rows)
    df.round(4).to_csv(args.out / "n4_metrics.csv", index=False)
    summary_figure(df, args.out)
    log()
    log("== summary (median [min-max])")
    for ds, g in df.groupby("dataset", sort=False):
        s = "  ".join(f"{c} {g[c].median():.2f} [{g[c].min():.2f}-{g[c].max():.2f}]"
                      for c in ("field_p95_p5", "field_p99_p1", "si_gradient"))
        log(f"  {ds:<12} {s}")
        if "class_cv_before" in g and g["class_cv_before"].notna().any():
            d = g["class_cv_after"] - g["class_cv_before"]
            log(f"  {'':<12} within-class CV change after N4: median {d.median():+.3f} "
                f"({int((d < 0).sum())}/{d.notna().sum()} volumes improved)")
        log(f"  {'':<12} N4 time per volume: median {g['n4_seconds'].median():.0f}s")
    log(f"thresholds: p95/p5 < {MILD} mild, {MILD}-{STRONG} moderate, > {STRONG} strong")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
