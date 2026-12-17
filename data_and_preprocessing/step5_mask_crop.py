"""
body mask (intensity thresholding) + crop of every
oriented case to the body's in-plane bounding box over ALL slices.

Mask (review_n4_bias.body_mask)
  threshold      voxel > --frac x p99 of the volume (default 3%). Otsu is not
                 used: on HASTE it splits bright (fat, fluid) from dark tissue
                 (muscle, organs) instead of body from air.
  opening        in-plane, 2 iterations - removes background noise specks
  largest 3D component (drops separate blobs, e.g. arms not touching the body)
  closing        in-plane, 3 iterations
  hole filling   per coronal slice, head/foot edges padded so the body is closed
                 where it leaves the FOV (bowel gas ~0 inside the body is filled)

Crop
  in-plane box   union of the mask's bounding boxes over all slices (= the
                 widest extent of the body on any slice) + --margin voxels;
                 applied to the whole volume, so every slice keeps all anatomy
  slice axis     all slices kept
  safety         box grown if any label voxel would fall outside (logged)
  geometry       affine origin moved to the crop corner, so the cropped volume
                 keeps its world position (overlays on the step 4 volume)
Image intensities are NOT changed (same float32 values as step 4).

QA per case
  label_outside_pct   % of label voxels outside the mask (should be ~0)
  mask_frac           fraction of the cropped volume that is body
  crop_frac_kept      cropped / original voxel count
  arm_extra_width_pct how much wider the box is than the box of the largest
                      2D component per slice (i.e. cost of arms touching the body)
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from review_n4_bias import body_mask

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "preprocessed_data_after_orient" / "step4_manifest.csv"
DEFAULT_OUT = HERE / "preprocessed_data_after_crop"

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
MASK_COLOR, LABEL_COLOR, FLAG_COLOR, BOX_COLOR = "#eb6834", "#2a78d6", "#d03b3b", "#eda100"
LABEL_OUTSIDE_FLAG = 0.5  # % of label voxels outside the mask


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


def inplane_box(m: np.ndarray):
    """Union over slices of the in-plane bounding box: (lo0, hi0, lo1, hi1)."""
    a0, a1 = np.where(m.any(axis=(1, 2)))[0], np.where(m.any(axis=(0, 2)))[0]
    return a0[0], a0[-1] + 1, a1[0], a1[-1] + 1


def torso_box(m: np.ndarray):
    """Same box, but from the largest 2D component of each slice (arms dropped
    where they touch the body only on some slices). Information only."""
    t = np.zeros_like(m)
    for z in range(m.shape[2]):
        cc, k = ndimage.label(ndimage.binary_opening(m[:, :, z], iterations=4))
        if k:
            t[:, :, z] = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
    return inplane_box(t) if t.any() else inplane_box(m)


def save(data, aff, dtype, path: Path):
    img = nib.Nifti1Image(data.astype(dtype), aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    img.header.set_xyzt_units("mm")
    nib.save(img, path)


def process(task):
    row, out, frac, margin, overwrite = task
    cid = int(row["case_id"])
    name = f"case_{cid:03d}.nii.gz"
    img = nib.load(HERE / row["image"])
    x = np.asarray(img.dataobj, dtype=np.float32)
    lab = np.asarray(nib.load(HERE / row["label"]).dataobj).astype(np.uint8)
    m = body_mask(x, frac)

    lo0, hi0, lo1, hi1 = inplane_box(m)
    lo0, lo1 = max(lo0 - margin, 0), max(lo1 - margin, 0)
    hi0, hi1 = min(hi0 + margin, x.shape[0]), min(hi1 + margin, x.shape[1])
    grown = False
    if lab.any():  # labels must never be cropped away
        l0, h0, l1, h1 = inplane_box(lab > 0)
        if l0 < lo0 or h0 > hi0 or l1 < lo1 or h1 > hi1:
            grown = True
            lo0, hi0, lo1, hi1 = min(lo0, l0), max(hi0, h0), min(lo1, l1), max(hi1, h1)
    sl = (slice(lo0, hi0), slice(lo1, hi1), slice(None))
    xc, lc, mc = x[sl], lab[sl], m[sl]
    aff = img.affine.copy()
    aff[:3, 3] = nib.affines.apply_affine(img.affine, [lo0, lo1, 0])

    paths = {k: out / k / name for k in ("images", "labels", "masks")}
    if overwrite or not all(p.exists() for p in paths.values()):
        save(xc, aff, np.float32, paths["images"])
        save(lc, aff, np.uint8, paths["labels"])
        save(mc, aff, np.uint8, paths["masks"])

    # verification on the written files
    wi, wl, wm = (nib.load(paths[k]) for k in ("images", "labels", "masks"))
    zi, zl = np.asarray(wi.dataobj), np.asarray(wl.dataobj)
    corner_world = nib.affines.apply_affine(img.affine, [lo0, lo1, 0])
    checks = {
        "image_equals_subarray": bool(np.array_equal(zi, xc)),
        "label_equals_subarray": bool(np.array_equal(zl, lc)),
        "no_label_voxel_lost": int((zl > 0).sum()) == int((lab > 0).sum()),
        "world_position_kept": bool(np.allclose(nib.affines.apply_affine(wi.affine, [0, 0, 0]), corner_world)),
        "affines_equal": all(np.allclose(wi.affine, w.affine, atol=1e-6) for w in (wl, wm)),
        "orientation_LSP": all("".join(nib.aff2axcodes(w.affine)) == "LSP" for w in (wi, wl, wm)),
        "spacing_kept": bool(np.allclose(wi.header.get_zooms()[:3], img.header.get_zooms()[:3], atol=1e-5)),
    }
    t0, t1, t2, t3 = torso_box(m)
    w_full, w_torso = hi0 - lo0, (t1 - t0) + 2 * margin
    qa = {
        "case_id": cid, "case": row["case"],
        "image": str(paths["images"].relative_to(HERE)), "label": str(paths["labels"].relative_to(HERE)),
        "mask": str(paths["masks"].relative_to(HERE)),
        "src_image": row["image"], "src_label": row["label"],
        "sx": row["sx"], "sy": row["sy"], "sz": row["sz"], "review": row.get("review", ""),
        "shape_in": "x".join(map(str, x.shape)), "shape_out": "x".join(map(str, xc.shape)),
        "crop_lo": f"{lo0}x{lo1}x0", "crop_hi": f"{hi0}x{hi1}x{x.shape[2]}",
        "crop_grown_for_label": grown,
        "crop_frac_kept": round(float(xc.size / x.size), 4),
        "mask_frac": round(float(mc.mean()), 4),
        "label_outside_vox": int(((lc > 0) & ~mc).sum()),
        "label_outside_pct": round(100 * float(((lc > 0) & ~mc).sum() / max((lc > 0).sum(), 1)), 4),
        "arm_extra_width_pct": round(100 * (w_full - w_torso) / w_full, 1) if w_full else 0.0,
        "image_md5": md5(paths["images"]), "label_md5": md5(paths["labels"]),
        **{f"check_{k}": v for k, v in checks.items()},
    }
    return qa


# ---------------------------------------------------------------- figures

def show(ax, x, sx, sy, vmax, z):
    ax.imshow(np.clip(x[:, :, z].T / vmax, 0, 1), cmap="gray", origin="lower", aspect=sy / sx,
              interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])


def overview(df: pd.DataFrame, out: Path, cols=12):
    """Every case: full FOV middle slice, mask outline, crop box."""
    n = len(df)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.55, rows * 1.85), facecolor=SURFACE)
    for ax, r in zip(axes.ravel(), df.itertuples()):
        x = np.asarray(nib.load(HERE / r.src_image).dataobj, dtype=np.float32)
        m = np.asarray(nib.load(HERE / r.mask).dataobj).astype(bool)
        z = x.shape[2] // 2
        show(ax, x, r.sx, r.sy, np.percentile(x, 99.5), z)
        lo0, lo1, _ = map(int, r.crop_lo.split("x"))
        hi0, hi1, _ = map(int, r.crop_hi.split("x"))
        full = np.zeros(x.shape[:2], bool)
        full[lo0:hi0, lo1:hi1] = m[:, :, z]
        ax.contour(full.T, levels=[0.5], colors=[MASK_COLOR], linewidths=0.6)
        ax.add_patch(plt.Rectangle((lo0 - 0.5, lo1 - 0.5), hi0 - lo0, hi1 - lo1, fill=False, ec=BOX_COLOR, lw=1.2))
        bad = r.label_outside_pct > LABEL_OUTSIDE_FLAG or r.crop_grown_for_label
        ax.set_title(f"{r.case_id}  kept {r.crop_frac_kept * 100:.0f}%", fontsize=6.5,
                     color=FLAG_COLOR if bad else INK, pad=2)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=MASK_COLOR, lw=1.5, label="body mask (middle slice)"),
               plt.Line2D([], [], color=BOX_COLOR, lw=1.5, label="crop box (union over all slices)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Crop box on the full field of view, every case (title: % of voxels kept)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / "overview_crop_all_cases.png", dpi=90, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def case_figure(r, out: Path, n=8):
    """Cropped volume across depth: mask + label outlines, label outside mask in red."""
    x = np.asarray(nib.load(HERE / r.image).dataobj, dtype=np.float32)
    m = np.asarray(nib.load(HERE / r.mask).dataobj).astype(bool)
    lab = np.asarray(nib.load(HERE / r.label).dataobj) > 0
    outside = (lab & ~m).sum(axis=(0, 1))
    zs = sorted(set(np.linspace(0, x.shape[2] - 1, n).astype(int)) | set(np.argsort(outside)[::-1][:2]))
    vmax = np.percentile(x, 99.5)
    fig, axes = plt.subplots(1, len(zs), figsize=(2.3 * len(zs), 3.3), facecolor=SURFACE)
    for ax, z in zip(axes, zs):
        show(ax, x, r.sx, r.sy, vmax, z)
        if lab[:, :, z].any():
            ax.contour(lab[:, :, z].T, levels=[0.5], colors=[LABEL_COLOR], linewidths=0.6)
        if m[:, :, z].any():
            ax.contour(m[:, :, z].T, levels=[0.5], colors=[MASK_COLOR], linewidths=1.0)
        ys, xs = np.nonzero((lab & ~m)[:, :, z].T)
        ax.scatter(xs, ys, s=3, c=FLAG_COLOR, marker="s", linewidths=0)
        ax.set_title(f"slice {z}" + (f"  {outside[z]} out" if outside[z] else ""), fontsize=7, color=INK)
    handles = [plt.Line2D([], [], color=MASK_COLOR, lw=1.5, label="body mask"),
               plt.Line2D([], [], color=LABEL_COLOR, lw=1.5, label="label outline"),
               plt.Line2D([], [], marker="s", ls="", color=FLAG_COLOR, label="label outside mask")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.suptitle(f"case {r.case_id:03d} (cropped {r.shape_out}) — label outside mask {r.label_outside_pct:.2f}%, "
                 f"crop kept {r.crop_frac_kept * 100:.0f}%, arms widen box by {r.arm_extra_width_pct:.0f}%",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.savefig(out / f"case_{r.case_id:03d}.png", dpi=100, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--frac", type=float, default=0.03, help="mask threshold = frac x p99")
    ap.add_argument("--margin", type=int, default=3, help="voxels added around the crop box")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for d in ("images", "labels", "masks", "step5_logs/cases"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    log = Log(args.out / "step5_logs" / "step5_log.txt")

    man = pd.read_csv(args.manifest).fillna({"review": ""})
    log(f"step5_mask_crop  cases={len(man)}  mask threshold={args.frac} x p99  margin={args.margin} vox")
    tasks = [(r, args.out, args.frac, args.margin, args.overwrite) for r in man.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(process, tasks))).sort_values("case_id")
    df.to_csv(args.out / "step5_manifest.csv", index=False)
    df.drop(columns=["image_md5", "label_md5"]).to_csv(args.out / "step5_logs" / "qa.csv", index=False)

    log()
    log("== checks")
    for c in [c for c in df if c.startswith("check_")]:
        bad = df.loc[~df[c], "case_id"].tolist()
        log(f"  {c[6:]:<24} {int(df[c].sum())}/{len(df)}" + (f"   FAIL: {bad}" if bad else ""))
    log("== mask")
    log(f"  label voxels outside mask: median {df.label_outside_pct.median():.3f}%  "
        f"max {df.label_outside_pct.max():.3f}% (case {int(df.loc[df.label_outside_pct.idxmax(), 'case_id'])})")
    log(f"  cases > {LABEL_OUTSIDE_FLAG}%: {df.loc[df.label_outside_pct > LABEL_OUTSIDE_FLAG, 'case_id'].tolist() or 'none'}")
    log(f"  body fraction of cropped volume: median {df.mask_frac.median():.2f} [{df.mask_frac.min():.2f}-{df.mask_frac.max():.2f}]")
    log("== crop")
    log(f"  voxels kept: median {df.crop_frac_kept.median() * 100:.0f}% [{df.crop_frac_kept.min() * 100:.0f}-"
        f"{df.crop_frac_kept.max() * 100:.0f}%]")
    log(f"  box grown to include labels: {df.loc[df.crop_grown_for_label, 'case_id'].tolist() or 'none'}")
    shp = df.shape_out.str.split("x", expand=True).astype(int)
    log(f"  cropped shape X median {int(shp[0].median())} [{shp[0].min()}-{shp[0].max()}], "
        f"Y median {int(shp[1].median())} [{shp[1].min()}-{shp[1].max()}], slices unchanged")
    log(f"  arms (touching the body) widen the box by: median {df.arm_extra_width_pct.median():.0f}%  "
        f"max {df.arm_extra_width_pct.max():.0f}%  (> 10% in {int((df.arm_extra_width_pct > 10).sum())} cases)")

    overview(df, args.out / "step5_logs")
    picks = pd.concat([df[df.label_outside_pct > LABEL_OUTSIDE_FLAG], df[df.crop_grown_for_label],
                       df.nlargest(3, "arm_extra_width_pct"), df.nsmallest(2, "crop_frac_kept")]).drop_duplicates("case_id")
    for r in picks.itertuples():
        case_figure(r, args.out / "step5_logs" / "cases")
    log(f"  close-up figures: {sorted(picks.case_id.tolist())}")
    log(f"wrote {len(df)} cases to {args.out}")


if __name__ == "__main__":
    main()
