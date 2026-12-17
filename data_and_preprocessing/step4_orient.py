"""
fix the (synthetic, wrong) header orientation of the included
cases and standardize every volume to LSP, the native orientation of the
MRE_Stricturing_Crohns coronal HASTE volumes (target dataset for transfer).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel import orientations as ornt

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "preprocessed_data" / "step2_manifest.csv"
DEFAULT_OUT = HERE / "preprocessed_data_after_orient"
DEFAULT_TARGET = HERE.parent / "MRE_Stricturing_Crohns_Convert_dcm2niix" / "CCF_Stricture_MRE_list"

TRUE_CODES = ("L", "I", "P")   # true array layout of the raw 114-case volumes
TARGET_CODES = ("L", "S", "P")  # stricturing coronal HASTE native layout

CLASS_NAMES = {0: "background", 1: "stomach", 2: "duodenum", 3: "small_intestine",
               4: "appendix", 5: "cecum", 6: "ascending_colon", 7: "transverse_colon",
               8: "descending_colon", 9: "sigmoid_colon", 10: "rectum"}
CLASS_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4",
                6: "#008300", 7: "#6250d6", 8: "#e34948", 9: "#104281", 10: "#8a4a1f"}
INK, MUTED, SURFACE, BAD = "#0b0b0b", "#52514e", "#fcfcfb", "#d03b3b"

# RAS+ world unit vector for each axis code (nibabel convention: +x = R, +y = A, +z = S)
CODE_VEC = {"R": (1, 0, 0), "L": (-1, 0, 0), "A": (0, 1, 0), "P": (0, -1, 0),
            "S": (0, 0, 1), "I": (0, 0, -1)}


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


def true_affine(spacing, codes=TRUE_CODES) -> np.ndarray:
    aff = np.eye(4)
    for ax, (code, s) in enumerate(zip(codes, spacing)):
        aff[:3, ax] = np.array(CODE_VEC[code]) * s
    return aff


def reorient_to(img: nib.Nifti1Image, codes=TARGET_CODES) -> nib.Nifti1Image:
    """Permute/flip array axes so they follow `codes`; affine updated to match.
    Nearest-axis for oblique volumes (residual rotation stays in the affine)."""
    cur = ornt.io_orientation(img.affine)
    tr = ornt.ornt_transform(cur, ornt.axcodes2ornt(codes))
    data = ornt.apply_orientation(np.asanyarray(img.dataobj), tr)
    aff = img.affine @ ornt.inv_ornt_aff(tr, img.shape)
    out = nib.Nifti1Image(data, aff, img.header.copy())
    out.set_qform(aff, code=1)
    out.set_sform(aff, code=1)
    return out


def fixed_image(src: nib.Nifti1Image, data: np.ndarray, dtype) -> nib.Nifti1Image:
    sp = [float(z) for z in src.header.get_zooms()[:3]]
    aff = true_affine(sp)
    hdr = src.header.copy()
    hdr.set_data_dtype(dtype)
    img = nib.Nifti1Image(data.astype(dtype), aff, hdr)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    img.header.set_slope_inter(1, 0)
    return img


def anatomy_world(lab: np.ndarray, aff: np.ndarray) -> dict:
    """Centroids in world (RAS+) mm, and pass/fail of three anatomical relations."""
    def cen(c):
        p = np.argwhere(lab == c)
        return nib.affines.apply_affine(aff, p.mean(0)) if p.size else None
    st, re_, tc, ac, dc = (cen(c) for c in (1, 10, 7, 6, 8))
    r = {}
    r["stomach_superior_to_rectum"] = bool(st[2] > re_[2]) if st is not None and re_ is not None else None
    r["rectum_posterior_to_transverse"] = bool(re_[1] < tc[1]) if re_ is not None and tc is not None else None
    # ascending colon is on the patient's right: larger x in RAS+
    r["ascending_right_of_descending"] = bool(ac[0] > dc[0]) if ac is not None and dc is not None else None
    return r


def show_coronal(ax, vol, z, sx, sy, lab=None, title=None):
    """LSP volume: axis 0 -> patient left (image right), axis 1 -> superior (image up).
    Radiological display: patient right on image left, head at top."""
    sl = vol[:, :, z].T
    pos = vol[vol > 0]
    lo, hi = np.percentile(pos, [0.5, 99.5]) if pos.size else (0, 1)
    ax.imshow(np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray", origin="lower",
              aspect=sy / sx, interpolation="nearest")
    if lab is not None:
        rgba = np.zeros(sl.shape + (4,), np.float32)
        for c, hx in CLASS_COLORS.items():
            m = lab[:, :, z].T == c
            rgba[m, :3] = matplotlib.colors.to_rgb(hx)
            rgba[m, 3] = 0.5
        ax.imshow(rgba, origin="lower", aspect=sy / sx, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.text(0.02, 0.5, "R", transform=ax.transAxes, color="#eda100", fontsize=9, va="center")
    ax.text(0.95, 0.5, "L", transform=ax.transAxes, color="#eda100", fontsize=9, va="center")
    ax.text(0.5, 0.95, "S", transform=ax.transAxes, color="#eda100", fontsize=9, ha="center", va="top")
    if title:
        ax.set_title(title, fontsize=8, color=INK)


def before_after_figure(cid, raw_img, raw_lab, new_img, new_lab, out: Path):
    """Before: raw array displayed with the same LSP convention (as a viewer trusting
    the header would mis-place it). After: reoriented volume."""
    xr, lr = raw_img.get_fdata(dtype=np.float32), np.asarray(raw_lab.dataobj)
    xn, ln = new_img.get_fdata(dtype=np.float32), np.asarray(new_lab.dataobj)
    z = int(np.argmax((ln > 0).sum(axis=(0, 1))))
    sx, sy, _ = new_img.header.get_zooms()[:3]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.4), facecolor=SURFACE)
    show_coronal(axes[0], xr, z, sx, sy, title="before: raw array, slice %d" % z)
    show_coronal(axes[1], xr, z, sx, sy, lr, title="before + labels (upside down)")
    show_coronal(axes[2], xn, z, sx, sy, title="after: LSP, slice %d" % z)
    show_coronal(axes[3], xn, z, sx, sy, ln, title="after + labels")
    handles = [plt.Line2D([], [], marker="s", ls="", color=CLASS_COLORS[c], label=CLASS_NAMES[c].replace("_", " "))
               for c in range(1, 11)]
    fig.legend(handles=handles, loc="lower center", ncol=10, fontsize=7, frameon=False)
    fig.suptitle(f"case {cid:03d} — same display convention (head up, patient right on image left)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / f"before_after_case_{cid:03d}.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def comparison_figure(ours: list, target_root: Path, out: Path, n_target=3):
    files = sorted(glob.glob(str(target_root / "*" / "*" / "*" / "COR_HASTE" / "*" / "*.nii.gz"))
                   + glob.glob(str(target_root / "*" / "*" / "*" / "CORONAL-HASTE" / "*" / "*.nii.gz")))
    picks = [files[i] for i in np.linspace(0, len(files) - 1, n_target).astype(int)] if files else []
    n = len(ours) + len(picks)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.4), facecolor=SURFACE, squeeze=False)
    for ax, (cid, img) in zip(axes[0], ours):
        x = img.get_fdata(dtype=np.float32)
        sx, sy, _ = img.header.get_zooms()[:3]
        show_coronal(ax, x, x.shape[2] // 2, sx, sy, title=f"114-set case {cid} (after step 4)\n"
                     f"{''.join(nib.aff2axcodes(img.affine))} {x.shape}")
    for ax, f in zip(axes[0][len(ours):], picks):
        img = reorient_to(nib.load(f))
        x = img.get_fdata(dtype=np.float32)
        sx, sy, _ = img.header.get_zooms()[:3]
        pid = Path(f).relative_to(target_root).parts[0]
        show_coronal(ax, x, x.shape[2] // 2, sx, sy, title=f"stricturing {pid}\n"
                     f"{''.join(nib.aff2axcodes(img.affine))} {x.shape}")
    fig.suptitle("Middle coronal slice, identical display code for both datasets",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / "comparison_with_stricturing.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return [str(Path(p).relative_to(target_root)) for p in picks]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target-root", type=Path, default=DEFAULT_TARGET,
                    help="stricturing dataset, used only for the comparison figure")
    ap.add_argument("--figure-cases", type=int, nargs="*", default=[2, 5, 54, 81])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    img_dir, lab_dir, log_dir = args.out / "images", args.out / "labels", args.out / "step4_logs"
    for d in (img_dir, lab_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    log = Log(log_dir / "orient_log.txt")

    man = pd.read_csv(args.manifest)
    man = man[man["include"]].sort_values("case_id")
    log(f"step4_orient  input={args.manifest}  included cases={len(man)}")
    log(f"  true raw layout {''.join(TRUE_CODES)} -> target {''.join(TARGET_CODES)} "
        f"(axis permutation/flip only, no interpolation)")

    rows, anat, fig_imgs = [], [], []
    for i, row in enumerate(man.itertuples(), 1):
        name = f"case_{row.case_id:03d}.nii.gz"
        raw_img, raw_lab = nib.load(HERE / row.image), nib.load(HERE / row.label)
        x = np.asarray(raw_img.dataobj, dtype=np.float32)
        a = np.asarray(raw_lab.dataobj).astype(np.uint8)
        new_img = reorient_to(fixed_image(raw_img, x, np.float32))
        new_lab = reorient_to(fixed_image(raw_lab, a, np.uint8))
        io, lo = img_dir / name, lab_dir / name
        if args.overwrite or not io.exists():
            nib.save(new_img, io)
        if args.overwrite or not lo.exists():
            nib.save(new_lab, lo)

        # verification on the files as written
        wi, wl = nib.load(io), nib.load(lo)
        xi, al = np.asarray(wi.dataobj), np.asarray(wl.dataobj)
        expected_flip = [ax for ax, (t, g) in enumerate(zip(TRUE_CODES, TARGET_CODES)) if t != g]
        checks = {
            "axcodes_ok": "".join(nib.aff2axcodes(wi.affine)) == "".join(TARGET_CODES)
                          and "".join(nib.aff2axcodes(wl.affine)) == "".join(TARGET_CODES),
            "img_lab_affine_equal": bool(np.allclose(wi.affine, wl.affine, atol=1e-5)),
            "spacing_ok": bool(np.allclose(wi.header.get_zooms()[:3], [row.sx, row.sy, row.sz], atol=1e-3)),
            "shape_ok": xi.shape == x.shape,
            "voxels_are_flip_of_raw": bool(np.array_equal(xi, np.flip(x, expected_flip))
                                           and np.array_equal(al, np.flip(a, expected_flip))),
            "dtype_ok": wi.get_data_dtype() == np.float32 and wl.get_data_dtype() == np.uint8,
        }
        an = anatomy_world(al, wl.affine)
        anat.append({"case_id": row.case_id, **an, **checks})
        if not all(checks.values()):
            raise RuntimeError(f"case {row.case_id}: verification failed {checks}")
        rows.append({**{k: getattr(row, k) for k in ("case_id", "case", "sx", "sy", "sz", "review")},
                     "image": str(io.relative_to(HERE)), "label": str(lo.relative_to(HERE)),
                     "orientation": "".join(TARGET_CODES), "shape": "x".join(map(str, xi.shape)),
                     "src_image": row.image, "src_label": row.label,
                     "image_md5": md5(io), "label_md5": md5(lo)})
        if row.case_id in args.figure_cases:
            before_after_figure(row.case_id, raw_img, raw_lab, wi, wl, log_dir)
            fig_imgs.append((row.case_id, wi))
        print(f"\r[{i}/{len(man)}] case {row.case_id}", end="", flush=True)
    print()

    adf = pd.DataFrame(anat)
    adf.to_csv(log_dir / "anatomy_check.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out / "step4_manifest.csv", index=False)
    log()
    log("== file checks (all must pass; run aborts otherwise)")
    for k in ("axcodes_ok", "img_lab_affine_equal", "spacing_ok", "shape_ok", "voxels_are_flip_of_raw", "dtype_ok"):
        log(f"  {k:<26} {int(adf[k].sum())}/{len(adf)}")
    log("== anatomy vs new header (world coordinates)")
    for k in ("stomach_superior_to_rectum", "rectum_posterior_to_transverse", "ascending_right_of_descending"):
        v = adf[k].dropna()
        bad = adf.loc[adf[k] == False, "case_id"].tolist()  # noqa: E712
        log(f"  {k:<32} {int(v.sum())}/{len(v)}" + (f"   FAIL: {bad}" if bad else ""))
    picks = comparison_figure(fig_imgs[:3], args.target_root, log_dir)
    log()
    log(f"comparison figure uses stricturing volumes: {picks}")
    log(f"wrote {len(rows)} cases to {img_dir} and {lab_dir}")
    log(f"wrote {args.out / 'step4_manifest.csv'}")


if __name__ == "__main__":
    main()
