"""
N4 bias-field correction of the cropped cases, inside the body mask.

N4 (review_n4_bias.run_n4, same settings as the bias review)
  SimpleITK N4, mask = step 5 body mask, fitted on a 4 x 4 x 1 shrunk copy,
  4 levels x 50 iterations, field evaluated at full resolution.
  The field is rescaled to median 1 inside the body before dividing, so the
  corrected image keeps the intensity level of the input (only the smooth
  spatial gain is removed). Applied to the whole cropped volume.

QA per case
  field_p95_p5          strength of the removed field inside the body (1 = none)
  class_cv_before/after median within-class intensity CV (classes >= 500 vox);
                        lower after = organs more homogeneous = real bias removed
  profile_cv_before/after  CV of the median body intensity per head-foot row
                        (flatter after = head-foot gradient removed)

"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from review_n4_bias import class_cv, run_n4

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "preprocessed_data_after_crop" / "step5_manifest.csv"
DEFAULT_OUT = HERE / "preprocessed_data_after_n4"

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BEFORE_COLOR, AFTER_COLOR, POINT_COLOR = "#2a78d6", "#eb6834", "#2a78d6"


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


def md5(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def save(data, aff, dtype, path: Path):
    img = nib.Nifti1Image(data.astype(dtype), aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    img.header.set_xyzt_units("mm")
    nib.save(img, path)


def row_profile(x, m):
    """Median body intensity per head-foot row (axis 1), normalised to the body median."""
    rows = np.where(m.any(axis=(0, 2)))[0]
    med = np.median(x[m])
    return rows, np.array([np.median(x[:, r, :][m[:, r, :]]) for r in rows]) / med


def process(task):
    row, out, overwrite = task
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    t0 = time.time()
    cid = int(row["case_id"])
    name = f"case_{cid:03d}.nii.gz"
    img = nib.load(HERE / row["image"])
    x = np.asarray(img.dataobj, dtype=np.float32)
    m = np.asarray(nib.load(HERE / row["mask"]).dataobj).astype(bool)
    lab = np.asarray(nib.load(HERE / row["label"]).dataobj)
    sp = [float(s) for s in img.header.get_zooms()[:3]]

    _, field = run_n4(x, m, sp)
    field = (field / np.median(field[m])).astype(np.float32)
    corr = (x / np.maximum(field, 1e-6)).astype(np.float32)

    paths = {k: out / k / name for k in ("images", "labels", "masks", "bias_fields")}
    if overwrite or not all(p.exists() for p in paths.values()):
        save(corr, img.affine, np.float32, paths["images"])
        save(field, img.affine, np.float32, paths["bias_fields"])
        shutil.copyfile(HERE / row["label"], paths["labels"])
        shutil.copyfile(HERE / row["mask"], paths["masks"])

    wi = nib.load(paths["images"])
    zi = np.asarray(wi.dataobj)
    f = field[m]
    _, pb = row_profile(x, m)
    _, pa = row_profile(zi, m)
    checks = {
        "geometry_kept": bool(np.allclose(wi.affine, img.affine, atol=1e-6)) and wi.shape == img.shape,
        "finite": bool(np.isfinite(zi).all()),
        "non_negative": bool(zi.min() >= 0),
        "labels_unchanged": md5(paths["labels"]) == md5(HERE / row["label"]),
        "masks_unchanged": md5(paths["masks"]) == md5(HERE / row["mask"]),
        "body_median_kept": bool(abs(np.median(zi[m]) / np.median(x[m]) - 1) < 0.15),
    }
    res = {
        "case_id": cid, "case": row["case"],
        "image": str(paths["images"].relative_to(HERE)), "label": str(paths["labels"].relative_to(HERE)),
        "mask": str(paths["masks"].relative_to(HERE)), "bias_field": str(paths["bias_fields"].relative_to(HERE)),
        "src_image": row["image"], "sx": row["sx"], "sy": row["sy"], "sz": row["sz"],
        "review": row.get("review", ""), "shape": "x".join(map(str, zi.shape)),
        "field_p95_p5": round(float(np.percentile(f, 95) / np.percentile(f, 5)), 3),
        "field_min_max": f"{f.min():.2f}-{f.max():.2f}",
        "class_cv_before": round(class_cv(x, lab), 4), "class_cv_after": round(class_cv(zi, lab), 4),
        "profile_cv_before": round(float(pb.std() / pb.mean()), 4),
        "profile_cv_after": round(float(pa.std() / pa.mean()), 4),
        "body_median_before": round(float(np.median(x[m])), 2), "body_median_after": round(float(np.median(zi[m])), 2),
        "image_md5": md5(paths["images"]), "seconds": round(time.time() - t0, 1),
        **{f"check_{k}": v for k, v in checks.items()},
    }
    return res


# ---------------------------------------------------------------- figures

def case_figure(r, out: Path):
    x = np.asarray(nib.load(HERE / r.src_image).dataobj, dtype=np.float32)
    c = np.asarray(nib.load(HERE / r.image).dataobj, dtype=np.float32)
    fld = np.asarray(nib.load(HERE / r.bias_field).dataobj, dtype=np.float32)
    m = np.asarray(nib.load(HERE / r.mask).dataobj).astype(bool)
    z = int(np.argmax(m.sum(axis=(0, 1)))) if False else x.shape[2] // 2
    kw = dict(origin="lower", aspect=r.sy / r.sx, interpolation="nearest")
    fig = plt.figure(figsize=(14, 4.6), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.2], wspace=0.15)
    a0, a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(4))
    vmax = np.percentile(x[m], 99.5)
    a0.imshow(np.clip(x[:, :, z].T / vmax, 0, 1), cmap="gray", **kw)
    a0.set_title("before (step 5 crop)", fontsize=9, color=INK)
    fv = np.ma.masked_where(~m[:, :, z].T, fld[:, :, z].T)
    im = a1.imshow(fv, cmap="Blues", vmin=float(np.percentile(fld[m], 0.5)), vmax=float(np.percentile(fld[m], 99.5)), **kw)
    a1.set_facecolor("#000000")
    a1.set_title("removed bias field (÷ median)", fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=a1, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    a2.imshow(np.clip(c[:, :, z].T / np.percentile(c[m], 99.5), 0, 1), cmap="gray", **kw)
    a2.set_title("after N4", fontsize=9, color=INK)
    for a in (a0, a1, a2):
        a.set_xticks([]), a.set_yticks([])
    rows, pb = row_profile(x, m)
    _, pa = row_profile(c, m)
    a3.plot(pb, rows * r.sy, color=BEFORE_COLOR, lw=2, label="before")
    a3.plot(pa, rows * r.sy, color=AFTER_COLOR, lw=2, label="after N4")
    a3.set_xlabel("median body intensity per row (÷ body median)", fontsize=8, color=MUTED)
    a3.set_ylabel("foot → head, mm", fontsize=8, color=MUTED)
    a3.tick_params(labelsize=7, colors=MUTED)
    for sp in ("top", "right"):
        a3.spines[sp].set_visible(False)
    a3.grid(color="#e6e5e0", linewidth=0.6)
    a3.legend(fontsize=7, frameon=False)
    fig.suptitle(f"case {r.case_id:03d} (slice {z})   field p95/p5 {r.field_p95_p5:.2f}   "
                 f"within-organ CV {r.class_cv_before:.3f} → {r.class_cv_after:.3f}   "
                 f"head-foot profile CV {r.profile_cv_before:.3f} → {r.profile_cv_after:.3f}",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / f"case_{r.case_id:03d}.png", dpi=100, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def cohort_figure(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor=SURFACE)
    for ax, (b, a, title) in zip(axes[:2], (("class_cv_before", "class_cv_after", "Within-organ intensity CV"),
                                            ("profile_cv_before", "profile_cv_after", "Head-foot profile CV"))):
        ax.scatter(df[b], df[a], s=16, c=POINT_COLOR, linewidths=0, alpha=0.8)
        lo, hi = min(df[b].min(), df[a].min()), max(df[b].max(), df[a].max())
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--")
        n_better = int((df[a] < df[b]).sum())
        ax.set_title(f"{title}: lower after in {n_better}/{len(df)}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("before N4", fontsize=8, color=MUTED)
        ax.set_ylabel("after N4", fontsize=8, color=MUTED)
        ax.text(hi, lo, "below the line = improved", fontsize=7, color=MUTED, ha="right", va="bottom")
    ax = axes[2]
    ax.hist(df.field_p95_p5, bins=20, color=POINT_COLOR, edgecolor=SURFACE, linewidth=1)
    ax.set_title("Removed field strength (p95/p5)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("ratio (1 = no bias)", fontsize=8, color=MUTED)
    ax.set_ylabel("cases", fontsize=8, color=MUTED)
    for a in axes:
        a.tick_params(labelsize=7, colors=MUTED)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(color="#e6e5e0", linewidth=0.6)
    fig.savefig(out / "cohort_n4_effect.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for d in ("images", "labels", "masks", "bias_fields", "step6_logs/cases"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    log = Log(args.out / "step6_logs" / "step6_log.txt")

    man = pd.read_csv(args.manifest).fillna({"review": ""})
    log(f"step6_n4  cases={len(man)}  N4 inside body mask, shrink 4x4x1, 4x50 iterations")
    tasks = [(r, args.out, args.overwrite) for r in man.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(process, tasks))).sort_values("case_id")
    df.to_csv(args.out / "step6_manifest.csv", index=False)
    df.drop(columns=["image_md5"]).to_csv(args.out / "step6_logs" / "qa.csv", index=False)

    log()
    log("== checks")
    for c in [c for c in df if c.startswith("check_")]:
        bad = df.loc[~df[c], "case_id"].tolist()
        log(f"  {c[6:]:<18} {int(df[c].sum())}/{len(df)}" + (f"   FAIL: {bad}" if bad else ""))
    log("== effect")
    log(f"  removed field p95/p5: median {df.field_p95_p5.median():.2f} [{df.field_p95_p5.min():.2f}-{df.field_p95_p5.max():.2f}]")
    d = df.class_cv_after - df.class_cv_before
    log(f"  within-organ CV: median {df.class_cv_before.median():.3f} -> {df.class_cv_after.median():.3f}  "
        f"(lower in {int((d < 0).sum())}/{len(df)})")
    d = df.profile_cv_after - df.profile_cv_before
    log(f"  head-foot profile CV: median {df.profile_cv_before.median():.3f} -> {df.profile_cv_after.median():.3f}  "
        f"(lower in {int((d < 0).sum())}/{len(df)})")
    worse = df[df.class_cv_after > df.class_cv_before].sort_values("case_id")
    log(f"  cases where organs got LESS homogeneous: {worse.case_id.tolist() or 'none'}")
    log(f"  time per case: median {df.seconds.median():.0f}s")

    cohort_figure(df, args.out / "step6_logs")
    picks = pd.concat([df.nlargest(2, "field_p95_p5"), df.nsmallest(1, "field_p95_p5"),
                       worse.assign(dd=worse.class_cv_after - worse.class_cv_before).nlargest(2, "dd"),
                       df[df.case_id.isin([2, 81])]]).drop_duplicates("case_id")
    for r in picks.itertuples():
        case_figure(r, args.out / "step6_logs" / "cases")
    log(f"  close-up figures: {sorted(picks.case_id.tolist())}")
    log(f"wrote {len(df)} cases to {args.out}")


if __name__ == "__main__":
    main()
