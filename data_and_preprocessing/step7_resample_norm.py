"""
in-plane resampling to 1 x 1 mm (slice spacing kept,
4.8 mm), then intensity clipping and z-scoring inside the body mask.

  1. resample   in-plane only (axes 0, 1); the slice axis is untouched, so no
                two slices are ever blended (no ghosting) and labels are not
                interpolated across slices. First voxel centre kept.
                  image  cubic
                  label  per-class one-hot, linear, argmax (exact ties -> nearest)
                  mask   linear, > 0.5
  2. clip       p0.5 / p99.5 of the resampled image inside the resampled mask
                (also removes small cubic overshoots at the body edge)
  3. z-score    mean / std inside the body mask; background keeps whatever
                value results (~ -1.3 to -1.7)
"""
from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "preprocessed_data_after_n4" / "step6_manifest.csv"
DEFAULT_OUT = HERE / "preprocessed_data_after_norm"

CLASS_NAMES = {0: "background", 1: "stomach", 2: "duodenum", 3: "small_intestine",
               4: "appendix", 5: "cecum", 6: "ascending_colon", 7: "transverse_colon",
               8: "descending_colon", 9: "sigmoid_colon", 10: "rectum"}
CLASS_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4",
                6: "#008300", 7: "#6250d6", 8: "#e34948", 9: "#104281", 10: "#8a4a1f"}
INK, MUTED, SURFACE, OUTLINE = "#0b0b0b", "#52514e", "#fcfcfb", "#eda100"
CLIP_PCT = (0.5, 99.5)
VOL_WARN = 0.03       # warn if a class (>= 1 mL) changes volume by more than this
VOL_MIN_ML = 1.0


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


# ---------------------------------------------------------------- resampling

def out_shape(shape, sp_in, sp_out):
    return (max(int(round(shape[0] * sp_in[0] / sp_out[0])), 1),
            max(int(round(shape[1] * sp_in[1] / sp_out[1])), 1), shape[2])


def resample_inplane(a, sp_in, sp_out, order):
    """Output voxel (i, j, k) samples input (i * s0, j * s1, k): slice axis untouched."""
    scale = (sp_out[0] / sp_in[0], sp_out[1] / sp_in[1], 1.0)
    return ndimage.affine_transform(a, scale, output_shape=out_shape(a.shape, sp_in, sp_out),
                                    order=order, mode="nearest", prefilter=order > 1)


def resample_label(lab, sp_in, sp_out, tie_eps=1e-4):
    """Per-class one-hot, linear, argmax. Exact ties go to the nearest-neighbour
    label rather than the lowest class index (which would bias toward background)."""
    shape = out_shape(lab.shape, sp_in, sp_out)
    best = np.full(shape, -1.0, np.float32)
    second = np.full(shape, -1.0, np.float32)
    out = np.zeros(shape, np.uint8)
    for c in np.unique(lab):
        p = resample_inplane((lab == c).astype(np.float32), sp_in, sp_out, order=1)
        better = p > best
        second = np.where(better, best, np.maximum(second, p))
        out[better], best[better] = c, p[better]
    tie = (best - second) < tie_eps
    if tie.any():
        out[tie] = resample_inplane(lab, sp_in, sp_out, order=0)[tie]
    return out


def resampled_affine(aff, sp_in, sp_out):
    out = aff.copy()
    out[:3, 0] *= sp_out[0] / sp_in[0]
    out[:3, 1] *= sp_out[1] / sp_in[1]
    return out  # origin = first voxel centre, unchanged


def save(data, aff, dtype, path: Path):
    img = nib.Nifti1Image(data.astype(dtype), aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    img.header.set_xyzt_units("mm")
    nib.save(img, path)


# ---------------------------------------------------------------- per case

EDGES_Z = np.linspace(-3, 4, 141)


def process(task):
    row, out, inplane, overwrite = task
    t0 = time.time()
    cid = int(row["case_id"])
    name = f"case_{cid:03d}.nii.gz"
    img = nib.load(HERE / row["image"])
    x = np.asarray(img.dataobj, dtype=np.float32)
    lab = np.asarray(nib.load(HERE / row["label"]).dataobj).astype(np.uint8)
    m = np.asarray(nib.load(HERE / row["mask"]).dataobj).astype(bool)
    sp_in = [float(s) for s in img.header.get_zooms()[:3]]
    sp_out = [inplane[0], inplane[1], sp_in[2]]

    xr = resample_inplane(x, sp_in, sp_out, order=3)
    lr = resample_label(lab, sp_in, sp_out)
    mr = resample_inplane(m.astype(np.float32), sp_in, sp_out, order=1) > 0.5
    aff = resampled_affine(img.affine, sp_in, sp_out)

    p_lo, p_hi = np.percentile(xr[mr], CLIP_PCT)
    xc = np.clip(xr, p_lo, p_hi)
    mu, sd = float(xc[mr].mean()), float(xc[mr].std())
    z = ((xc - mu) / sd).astype(np.float32)

    paths = {k: out / k / name for k in ("images", "labels", "masks")}
    if overwrite or not all(p.exists() for p in paths.values()):
        save(z, aff, np.float32, paths["images"])
        save(lr, aff, np.uint8, paths["labels"])
        save(mr, aff, np.uint8, paths["masks"])

    wi, wl, wm = (nib.load(paths[k]) for k in ("images", "labels", "masks"))
    zi, zl, zm = np.asarray(wi.dataobj), np.asarray(wl.dataobj), np.asarray(wm.dataobj).astype(bool)
    v_in, v_out = np.prod(sp_in) / 1000, np.prod(sp_out) / 1000
    vol = {c: ((lab == c).sum() * v_in, (zl == c).sum() * v_out) for c in range(1, 11)}
    dev = {c: (b - a) / a for c, (a, b) in vol.items() if a >= VOL_MIN_ML}
    centre_in = nib.affines.apply_affine(img.affine, (np.array(x.shape) - 1) / 2)
    centre_out = nib.affines.apply_affine(wi.affine, (np.array(zi.shape) - 1) / 2)
    checks = {
        "orientation_LSP": all("".join(nib.aff2axcodes(w.affine)) == "LSP" for w in (wi, wl, wm)),
        "affines_equal": all(np.allclose(wi.affine, w.affine, atol=1e-6) for w in (wl, wm)),
        "spacing_ok": bool(np.allclose(wi.header.get_zooms()[:3], sp_out, atol=1e-4)),
        "slices_unchanged": zi.shape[2] == x.shape[2],
        # the grid keeps its first voxel; its centre may move by < 1 input voxel
        "world_position_ok": bool(np.all(np.abs(centre_out - centre_in) <= max(sp_in[:2]))),
        "z_mean_ok": abs(float(zi[zm].mean())) < 1e-3,
        "z_std_ok": abs(float(zi[zm].std()) - 1) < 1e-3,
        "finite": bool(np.isfinite(zi).all()),
        "label_values_ok": set(np.unique(zl).tolist()) <= set(range(11)),
        "class_presence_kept": all((a > 0) == (b > 0) or a < VOL_MIN_ML for a, b in vol.values()),
    }
    res = {
        "case_id": cid, "case": row["case"],
        "image": str(paths["images"].relative_to(HERE)), "label": str(paths["labels"].relative_to(HERE)),
        "mask": str(paths["masks"].relative_to(HERE)),
        "src_image": row["image"], "src_label": row["label"], "review": row.get("review", ""),
        "spacing_in": "x".join(f"{s:.4f}" for s in sp_in), "spacing_out": "x".join(f"{s:g}" for s in sp_out),
        "shape_in": "x".join(map(str, x.shape)), "shape_out": "x".join(map(str, zi.shape)),
        "clip_lo": round(float(p_lo), 3), "clip_hi": round(float(p_hi), 3),
        "zs_mean": round(mu, 3), "zs_std": round(sd, 3),
        "z_min": round(float(zi.min()), 3), "z_max": round(float(zi.max()), 3),
        "background_value": round(float(np.median(zi[~zm])), 3) if (~zm).any() else np.nan,
        "max_class_vol_dev_pct": round(100 * max((abs(d) for d in dev.values()), default=0.0), 2),
        "median_class_vol_dev_pct": round(100 * float(np.median([abs(d) for d in dev.values()])), 3),
        "volume_warning": "; ".join(f"{CLASS_NAMES[c]} {d * 100:+.1f}%" for c, d in dev.items() if abs(d) > VOL_WARN),
        "image_md5": md5(paths["images"]), "label_md5": md5(paths["labels"]),
        "seconds": round(time.time() - t0, 1),
        **{f"check_{k}": v for k, v in checks.items()},
    }
    hist = np.histogram(zi[zm], EDGES_Z, density=True)[0]
    return res, hist


# ---------------------------------------------------------------- figures

def overlay(ax, l2d, aspect):
    rgba = np.zeros(l2d.T.shape + (4,), np.float32)
    for c, hx in CLASS_COLORS.items():
        mm = l2d.T == c
        rgba[mm, :3], rgba[mm, 3] = matplotlib.colors.to_rgb(hx), 0.45
    ax.imshow(rgba, origin="lower", aspect=aspect, interpolation="nearest")


def case_figure(r, out: Path):
    s = [float(v) for v in r.spacing_in.split("x")]
    x = np.asarray(nib.load(HERE / r.src_image).dataobj, dtype=np.float32)
    z = np.asarray(nib.load(HERE / r.image).dataobj, dtype=np.float32)
    lab = np.asarray(nib.load(HERE / r.label).dataobj)
    k = x.shape[2] // 2
    vmax = np.percentile(x, 99.5)
    fig, axes = plt.subplots(1, 6, figsize=(21, 4.6), facecolor=SURFACE)

    def im(ax, d, title, vmin, vmx, aspect):
        ax.imshow(d.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmx, aspect=aspect, interpolation="nearest")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks([]), ax.set_yticks([])

    im(axes[0], x[:, :, k], f"input (after N4) {s[0]:.2f} mm", 0, vmax, s[1] / s[0])
    im(axes[1], z[:, :, k], "output: 1x1 mm, clip + z-score (min-max)", z.min(), z.max(), 1)
    im(axes[2], z[:, :, k], "output + labels", z.min(), z.max(), 1)
    overlay(axes[2], lab[:, :, k], 1)
    c0, c1, h = x.shape[0] // 2, int(x.shape[1] * 0.55), 40
    im(axes[3], x[c0 - h:c0 + h, c1 - h:c1 + h, k], "zoom: input", 0, vmax, s[1] / s[0])
    f0, f1 = s[0], s[1]
    sl = (slice(int((c0 - h) * f0), int((c0 + h) * f0)), slice(int((c1 - h) * f1), int((c1 + h) * f1)), k)
    im(axes[4], z[sl], "zoom: output", z.min(), z.max(), 1)
    im(axes[5], z[sl], "zoom: output + label outlines", z.min(), z.max(), 1)
    axes[5].contour(lab[sl].T, levels=np.arange(0.5, 11), colors=[OUTLINE], linewidths=0.7)
    fig.suptitle(f"case {r.case_id:03d} (slice {k})  {r.shape_in} → {r.shape_out}  clip {r.clip_lo:.0f}–{r.clip_hi:.0f}  "
                 f"z range {r.z_min:.2f}..{r.z_max:.2f}  background {r.background_value:.2f}  "
                 f"max class volume change {r.max_class_vol_dev_pct:.2f}%",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / f"case_{r.case_id:03d}.png", dpi=95, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def cohort_figure(df, hists, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor=SURFACE)
    c = (EDGES_Z[1:] + EDGES_Z[:-1]) / 2
    for h in hists:
        axes[0].plot(c, h, color="#2a78d6", lw=0.8, alpha=0.25)
    axes[0].set_title(f"Body intensity distribution after z-score (n = {len(hists)})",
                      fontsize=10, color=INK, loc="left")
    axes[0].set_xlabel("z-score", fontsize=8, color=MUTED)
    axes[0].set_ylabel("density", fontsize=8, color=MUTED)
    axes[1].hist(df.max_class_vol_dev_pct, bins=25, color="#2a78d6", edgecolor=SURFACE, linewidth=1)
    axes[1].set_title("Largest class-volume change per case from resampling",
                      fontsize=10, color=INK, loc="left")
    axes[1].set_xlabel("% (classes >= 1 mL)", fontsize=8, color=MUTED)
    axes[1].set_ylabel("cases", fontsize=8, color=MUTED)
    for a in axes:
        a.tick_params(labelsize=7, colors=MUTED)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(color="#e6e5e0", linewidth=0.6)
    fig.savefig(out / "cohort_after_norm.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--inplane", type=float, nargs=2, default=[1.0, 1.0], help="in-plane spacing, mm")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--figure-cases", type=int, nargs="*", default=[2, 5, 1, 67, 81])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for d in ("images", "labels", "masks", "step7_logs/cases"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    log = Log(args.out / "step7_logs" / "step7_log.txt")

    man = pd.read_csv(args.manifest).fillna({"review": ""})
    log(f"step7_resample_norm  cases={len(man)}  in-plane {args.inplane} mm, slices kept  clip={CLIP_PCT}")
    tasks = [(r, args.out, args.inplane, args.overwrite) for r in man.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(process, tasks))
    df = pd.DataFrame([r for r, _ in results]).sort_values("case_id")
    hists = [h for _, h in results]
    df.to_csv(args.out / "step7_manifest.csv", index=False)
    df.drop(columns=["image_md5", "label_md5"]).to_csv(args.out / "step7_logs" / "qa.csv", index=False)

    log()
    log("== checks")
    for c in [c for c in df if c.startswith("check_")]:
        bad = df.loc[~df[c], "case_id"].tolist()
        log(f"  {c[6:]:<20} {int(df[c].sum())}/{len(df)}" + (f"   FAIL: {bad}" if bad else ""))
    log("== resampling")
    shp = df.shape_out.str.split("x", expand=True).astype(int)
    log(f"  output shape X median {int(shp[0].median())} [{shp[0].min()}-{shp[0].max()}], "
        f"Y median {int(shp[1].median())} [{shp[1].min()}-{shp[1].max()}], slices [{shp[2].min()}-{shp[2].max()}]")
    log(f"  class volume change: median per case {df.median_class_vol_dev_pct.median():.3f}%, "
        f"worst class per case median {df.max_class_vol_dev_pct.median():.2f}% max {df.max_class_vol_dev_pct.max():.2f}%")
    warn = df[df.volume_warning != ""]
    log(f"  warnings (class >= 1 mL changed > {VOL_WARN * 100:.0f}%): {len(warn)}")
    for r in warn.itertuples():
        log(f"    case {r.case_id}: {r.volume_warning}")
    log("== intensity")
    log(f"  z range: min median {df.z_min.median():.2f} [{df.z_min.min():.2f}..{df.z_min.max():.2f}], "
        f"max median {df.z_max.median():.2f} [{df.z_max.min():.2f}..{df.z_max.max():.2f}]")
    log(f"  background value: median {df.background_value.median():.2f} "
        f"[{df.background_value.min():.2f}..{df.background_value.max():.2f}]")
    log(f"  time per case: median {df.seconds.median():.0f}s")

    cohort_figure(df, hists, args.out / "step7_logs")
    picks = pd.concat([df[df.case_id.isin(args.figure_cases)], df.nlargest(2, "max_class_vol_dev_pct")]).drop_duplicates("case_id")
    for r in picks.itertuples():
        case_figure(r, args.out / "step7_logs" / "cases")
    log(f"  figures: {sorted(picks.case_id.tolist())} + cohort_after_norm.png")
    log(f"wrote {len(df)} cases to {args.out}")


if __name__ == "__main__":
    main()
