"""
ground-truth ileocecal region boxes for every case,
from the cecum and small-intestine labels of the preprocessed data.

Definition (all distances Euclidean, in mm, voxel spacing respected)
  cecum core   largest cecum component + any cecum piece within --stray-mm (5 mm)
               of it; farther pieces are treated as stray label voxels and ignored
  cecum box    tight box around the cecum core
  aR box       tight box around  cecum core  U  small intestine within R mm of the
               cecum core (distance to the nearest cecum voxel; "inflate the cecum
               by R mm, keep only the inflation that is small intestine").
               Built for R = 20 (a20) and R = 40 (a40). Contact between cecum and
               small intestine is not required.
  ic           cecum-small intestine INTERFACE CENTRE: centroid of small-intestine
               voxels within 2.5 mm of the cecum core (midpoint of the closest cecum /
               small-intestine voxel pair when there is no contact). This is a
               label-derived proxy, NOT the ileocecal valve - the labels do not mark
               the valve. The interface is typically 1-3 cm wide (often several
               contact patches), so ic carries ~1-1.5 cm uncertainty as a valve
               location. The boxes do not depend on it.
"""
from __future__ import annotations

import argparse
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
DATA = HERE.parent.parent / "data_and_preprocessing"
DEFAULT_MANIFEST = DATA / "preprocessed_data_after_norm" / "step7_manifest.csv"

CECUM, SMALL_INTESTINE = 5, 3
RADII = (20, 40)
JUNCTION_MM = 2.5
TI_CROSS_SECTION_CM2 = (5.0, 7.0)  # 2.5 cm / 3 cm diameter distended ileum
FACES = [("g0lo", "lateral (patient R)"), ("g0hi", "medial (patient L)"),
         ("g1lo", "inferior"), ("g1hi", "superior"),
         ("g2lo", "anterior"), ("g2hi", "posterior")]

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BOX_COLORS = {"cecum": "#e87ba4", "a20": "#eda100", "a40": "#6250d6"}
SI_COLOR, J_COLOR = "#1baf7a", "#d03b3b"


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


# ---------------------------------------------------------------- geometry

def bbox(m: np.ndarray):
    idx = np.argwhere(m)
    return idx.min(0), idx.max(0) + 1


def cecum_core(lab, sp, stray_mm):
    ce = lab == CECUM
    cc, k = ndimage.label(ce, np.ones((3, 3, 3)))
    if k <= 1:
        return ce, 0, 0
    sizes = np.bincount(cc.ravel())[1:]
    main = int(np.argmax(sizes)) + 1
    d = ndimage.distance_transform_edt(cc != main, sampling=sp)
    mind = ndimage.minimum(d, cc, index=np.arange(1, k + 1))
    keep_ids = [j for j, md in enumerate(mind, 1) if j == main or md <= stray_mm]
    core = np.isin(cc, keep_ids)
    return core, int(ce.sum() - core.sum()), k - len(keep_ids)


def world_extent(aff, lo, hi):
    """World (RAS+ mm) min/max of the box's voxel-edge corners."""
    corners = np.array([[a, b, c] for a in (lo[0] - 0.5, hi[0] - 0.5)
                        for b in (lo[1] - 0.5, hi[1] - 0.5) for c in (lo[2] - 0.5, hi[2] - 0.5)])
    w = nib.affines.apply_affine(aff, corners)
    return w.min(0), w.max(0)


def junction_point(core, si, dist, sp):
    touch = si & (dist <= JUNCTION_MM)
    if touch.any():
        return np.argwhere(touch).mean(0), "contact"
    # no contact: midpoint of the closest SI voxel and its nearest cecum voxel
    si_idx = np.argwhere(si)
    s = si_idx[np.argmin(dist[si])]
    _, ind = ndimage.distance_transform_edt(~core, sampling=sp, return_indices=True)
    c = ind[:, s[0], s[1], s[2]]
    return (s + c) / 2.0, "closest_pair"


def process(task):
    row, out_dir, stray_mm, overwrite = task
    cid = int(row["case_id"])
    img = nib.load(DATA / row["image"])
    lab = np.asarray(nib.load(DATA / row["label"]).dataobj)
    sp = np.array(img.header.get_zooms()[:3], float)
    vml = float(np.prod(sp)) / 1000.0
    core, stray_vox, stray_pieces = cecum_core(lab, sp, stray_mm)
    si = lab == SMALL_INTESTINE
    dist = ndimage.distance_transform_edt(~core, sampling=sp)

    res = {"case_id": cid, "case": row["case"], "image": row["image"], "label": row["label"],
           "spacing": "x".join(f"{s:g}" for s in sp), "shape": "x".join(map(str, lab.shape)),
           "cecum_ml": round(core.sum() * vml, 2), "cecum_stray_vox_ignored": stray_vox,
           "cecum_stray_pieces_ignored": stray_pieces}
    J, how = junction_point(core, si, dist, sp)
    Jw = nib.affines.apply_affine(img.affine, J)
    res.update({"ic_vox": "x".join(f"{v:.1f}" for v in J), "ic_method": how,
                "ic_world_x": round(Jw[0], 2), "ic_world_y": round(Jw[1], 2), "ic_world_z": round(Jw[2], 2)})

    boxes = {"cecum": bbox(core)}
    for R in RADII:
        near = si & (dist <= R)
        boxes[f"a{R}"] = bbox(core | near)
        res[f"a{R}_si_ml"] = round(near.sum() * vml, 2)
        for cs in TI_CROSS_SECTION_CM2:
            res[f"a{R}_ti_equiv_cm_at_{cs:g}cm2"] = round(near.sum() * vml / cs, 1)

    c_lo, c_hi = boxes["cecum"]
    for name, (lo, hi) in boxes.items():
        size = (hi - lo) * sp
        wmin, wmax = world_extent(img.affine, lo, hi)
        res.update({f"{name}_lo_vox": "x".join(map(str, lo)), f"{name}_hi_vox": "x".join(map(str, hi)),
                    f"{name}_size_x_mm": round(size[0], 1), f"{name}_size_y_mm": round(size[1], 1),
                    f"{name}_size_z_mm": round(size[2], 1), f"{name}_vol_ml": round(float(np.prod(size)) / 1000, 1),
                    **{f"{name}_world_min_{a}": round(v, 2) for a, v in zip("xyz", wmin)},
                    **{f"{name}_world_max_{a}": round(v, 2) for a, v in zip("xyz", wmax)}})
        if name != "cecum":
            g = np.r_[(c_lo - lo) * sp, (hi - c_hi) * sp]
            res.update({f"{name}_{f}_mm": round(v, 1) for (f, _), v in zip(FACES, g[[0, 3, 1, 4, 2, 5]])})

    # checks
    a20, a40 = boxes["a20"], boxes["a40"]
    res["check_nested"] = bool(np.all(a40[0] <= a20[0]) and np.all(a20[1] <= a40[1])
                               and np.all(a20[0] <= c_lo) and np.all(c_hi <= a20[1]))
    res["check_inside_volume"] = bool(np.all(a40[0] >= 0) and np.all(a40[1] <= lab.shape))
    res["check_ic_in_a20"] = bool(np.all(J >= a20[0] - 0.5) and np.all(J <= a20[1] - 0.5))
    res["check_cecum_in_cecum_box"] = bool(core[tuple(slice(a, b) for a, b in zip(c_lo, c_hi))].sum() == core.sum())

    path = out_dir / "box_masks" / f"case_{cid:03d}.nii.gz"
    if overwrite or not path.exists():
        m = np.zeros(lab.shape, np.uint8)
        for val, name in ((1, "a40"), (2, "a20"), (3, "cecum")):
            lo, hi = boxes[name]
            m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = val
        mi = nib.Nifti1Image(m, img.affine)
        mi.set_qform(img.affine, code=1)
        mi.set_sform(img.affine, code=1)
        nib.save(mi, path)
    res["box_mask"] = str(path.relative_to(out_dir))

    # J relative to the body (for an anatomical-prior baseline later)
    body = np.asarray(nib.load(DATA / row["mask"]).dataobj).astype(bool)
    b_lo, b_hi = bbox(body)
    rel = (J - b_lo) / np.maximum(b_hi - b_lo, 1)
    res.update({f"ic_rel_body_{a}": round(float(v), 3) for a, v in zip("xyz", rel)})
    return res


# ---------------------------------------------------------------- figures

def draw_case(ax, r, view="coronal", zoom=True, title=True):
    x = np.asarray(nib.load(DATA / r["image"]).dataobj, np.float32)
    lab = np.asarray(nib.load(DATA / r["label"]).dataobj)
    sp = [float(s) for s in r["spacing"].split("x")]
    box = {n: (np.array(r[f"{n}_lo_vox"].split("x"), int), np.array(r[f"{n}_hi_vox"].split("x"), int))
           for n in ("cecum", "a20", "a40")}
    J = np.array(r["ic_vox"].split("x"), float)
    c = ((box["cecum"][0] + box["cecum"][1]) // 2)
    if view == "coronal":   # axis 0 x axis 1, slice through the cecum centre
        img, ce, si, a, b = x[:, :, c[2]], (lab == CECUM).any(2), (lab == SMALL_INTESTINE)[:, :, c[2]], 0, 1
    else:                   # depth: axis 0 x axis 2 through the cecum-centre row
        img, ce, si, a, b = x[:, c[1], :], (lab == CECUM).any(1), (lab == SMALL_INTESTINE)[:, c[1], :], 0, 2
    ax.imshow(img.T, cmap="gray", origin="lower", aspect=sp[b] / sp[a], vmin=-1.5, vmax=2.5, interpolation="nearest")
    ax.contour(si.T, levels=[0.5], colors=[SI_COLOR], linewidths=0.6)
    ax.contour(ce.T, levels=[0.5], colors=[BOX_COLORS["cecum"]], linewidths=1.1)
    for n, ls in (("cecum", "--"), ("a20", "-"), ("a40", "-")):
        lo, hi = box[n]
        ax.add_patch(plt.Rectangle((lo[a] - 0.5, lo[b] - 0.5), hi[a] - lo[a], hi[b] - lo[b], fill=False,
                                   ec=BOX_COLORS[n], lw=0.9 if n == "cecum" else 1.4, ls=ls))
    ax.plot(J[a], J[b], "x", color=J_COLOR, ms=6, mew=1.5)
    if zoom:
        lo, hi = box["a40"]
        pad = (30, 30, 6)
        ax.set_xlim(max(lo[a] - pad[a], 0), min(hi[a] + pad[a], x.shape[a]))
        ax.set_ylim(max(lo[b] - pad[b], 0), min(hi[b] + pad[b], x.shape[b]))
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(str(r["case_id"]), fontsize=7, pad=2, color=INK)


LEGEND = [plt.Line2D([], [], color=BOX_COLORS["cecum"], lw=1.1, ls="--", label="tight cecum box"),
          plt.Line2D([], [], color=BOX_COLORS["a20"], lw=1.5, label="a20 box"),
          plt.Line2D([], [], color=BOX_COLORS["a40"], lw=1.5, label="a40 box"),
          plt.Line2D([], [], color=SI_COLOR, lw=1, label="small intestine (slice)"),
          plt.Line2D([], [], marker="x", ls="", color=J_COLOR, label="cecum–SI interface centre")]


def grid_figure(rows, out: Path, cols=14):
    n = len(rows)
    nr = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(cols * 1.5, nr * 1.7), facecolor=SURFACE)
    for ax, r in zip(axes.ravel(), rows):
        draw_case(ax, r)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.legend(handles=LEGEND, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Ileocecal boxes, coronal slice through the cecum centre (cecum outline = projection over all slices; "
                 "head up, patient right on image left)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / "grid_all_cases.png", dpi=85, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def closeup_figure(rows, ids, out: Path, name, title):
    by = {r["case_id"]: r for r in rows}
    ids = [i for i in ids if i in by]
    fig, axes = plt.subplots(2, len(ids), figsize=(2.7 * len(ids), 6.4), facecolor=SURFACE, squeeze=False)
    for j, cid in enumerate(ids):
        r = by[cid]
        draw_case(axes[0, j], r, "coronal")
        draw_case(axes[1, j], r, "depth", title=False)
        axes[0, j].set_title(f"case {cid}\na20 {r['a20_size_x_mm']:.0f}x{r['a20_size_y_mm']:.0f}x{r['a20_size_z_mm']:.0f}  "
                             f"a40 {r['a40_size_x_mm']:.0f}x{r['a40_size_y_mm']:.0f}x{r['a40_size_z_mm']:.0f} mm",
                             fontsize=7, color=INK)
    axes[0, 0].set_ylabel("coronal", fontsize=8, color=MUTED)
    axes[1, 0].set_ylabel("depth (front-back)", fontsize=8, color=MUTED)
    fig.legend(handles=LEGEND, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / name, dpi=95, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def style(ax):
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e6e5e0", linewidth=0.6)


def size_figure(df, out: Path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, (col, lab) in zip(axes, (("size_x_mm", "left-right (mm)"), ("size_y_mm", "head-foot (mm)"),
                                     ("size_z_mm", "front-back (mm)"), ("vol_ml", "box volume (mL)"))):
        for k, n in enumerate(("cecum", "a20", "a40")):
            v = df[f"{n}_{col}"]
            ax.scatter(k + (rng.random(len(v)) - 0.5) * 0.35, v, s=9, c=BOX_COLORS[n], linewidths=0, alpha=0.75)
            ax.scatter([k], [v.median()], s=180, marker="_", c=INK, linewidths=2)
        ax.set_xticks(range(3), ["cecum", "a20", "a40"], fontsize=8, color=INK)
        ax.set_title(lab, fontsize=10, color=INK, loc="left")
        style(ax)
    fig.suptitle("Box size per case (dash = median)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out / "box_sizes.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def growth_figure(df, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor=SURFACE, sharey=True)
    for ax, n in zip(axes, ("a20", "a40")):
        data = [df[f"{n}_{f}_mm"] for f, _ in FACES]
        bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor(BOX_COLORS[n])
            p.set_alpha(0.35)
            p.set_edgecolor(BOX_COLORS[n])
        for m in bp["medians"]:
            m.set_color(INK)
        ax.set_yticks(range(1, 7), [lab for _, lab in FACES], fontsize=8, color=INK)
        ax.set_xlabel("growth beyond the tight cecum box (mm)", fontsize=8, color=MUTED)
        ax.set_title(f"{n}: where the box grows", fontsize=10, color=INK, loc="left")
        style(ax)
    fig.savefig(out / "growth_per_face.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def ti_figure(df, out: Path):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    lengths = np.arange(0, 41)
    for n in ("a20", "a40"):
        for cs, ls in zip(TI_CROSS_SECTION_CM2, ("-", "--")):
            v = df[f"{n}_ti_equiv_cm_at_{cs:g}cm2"]
            ax.plot(lengths, [(v >= L).mean() * 100 for L in lengths], color=BOX_COLORS[n], ls=ls, lw=2,
                    label=f"{n}, {cs:g} cm² cross-section")
    ax.axvline(30, color=MUTED, lw=0.8, ls=":")
    ax.text(30.3, 95, "30 cm", fontsize=7, color=MUTED)
    ax.set_xlabel("terminal-ileum length equivalent (cm, upper bound)", fontsize=8, color=MUTED)
    ax.set_ylabel("cases reaching it (%)", fontsize=8, color=MUTED)
    ax.set_title("How much ileum each box can cover", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.savefig(out / "ti_equivalent_coverage.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def junction_figure(df, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), facecolor=SURFACE)
    # x_rel: 0 = patient right edge of body, 1 = left; y_rel: 0 = inferior, 1 = superior; z_rel: 0 = anterior
    axes[0].scatter(df.ic_rel_body_x, df.ic_rel_body_y, s=14, c=J_COLOR, linewidths=0, alpha=0.8)
    axes[0].set_xlim(0, 1), axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("patient right  →  left (fraction of body width)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("foot  →  head (fraction of FOV height)", fontsize=8, color=MUTED)
    axes[0].set_title("Cecum–small intestine interface centre within the body (coronal)", fontsize=10, color=INK, loc="left")
    axes[1].scatter(df.ic_rel_body_x, df.ic_rel_body_z, s=14, c=J_COLOR, linewidths=0, alpha=0.8)
    axes[1].set_xlim(0, 1), axes[1].set_ylim(1, 0)
    axes[1].set_xlabel("patient right  →  left", fontsize=8, color=MUTED)
    axes[1].set_ylabel("front  →  back (fraction of body depth)", fontsize=8, color=MUTED)
    axes[1].set_title("… and in depth", fontsize=10, color=INK, loc="left")
    for a in axes:
        a.set_aspect("equal")
        style(a)
    fig.savefig(out / "interface_centre_position.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--stray-mm", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    an = args.out / "analysis"
    for d in ("box_masks", "analysis/closeups"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    log = Log(an / "boxes_log.txt")

    man = pd.read_csv(args.manifest)
    log(f"step1_ileocecal_boxes  cases={len(man)}  radii={RADII} mm  stray cecum > {args.stray_mm} mm ignored")
    tasks = [(r, args.out, args.stray_mm, args.overwrite) for r in man.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = sorted(ex.map(process, tasks), key=lambda r: r["case_id"])
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "boxes.csv", index=False)

    log()
    log("== checks")
    for c in [c for c in df if c.startswith("check_")]:
        bad = df.loc[~df[c], "case_id"].tolist()
        log(f"  {c[6:]:<22} {int(df[c].sum())}/{len(df)}" + (f"   FAIL: {bad}" if bad else ""))
    log("== cecum core")
    log(f"  stray cecum pieces ignored in {int((df.cecum_stray_pieces_ignored > 0).sum())} cases "
        f"(median {df.loc[df.cecum_stray_vox_ignored > 0, 'cecum_stray_vox_ignored'].median():.0f} voxels)")
    log(f"  interface centre by contact: {int((df.ic_method == 'contact').sum())}, by closest pair: "
        f"{df.loc[df.ic_method != 'contact', 'case_id'].tolist()}")
    log("== box size, median [min-max]")
    summ = []
    for n in ("cecum", "a20", "a40"):
        s = {a: df[f"{n}_size_{a}_mm"] for a in "xyz"}
        v = df[f"{n}_vol_ml"]
        log(f"  {n:<6} left-right {s['x'].median():.0f} [{s['x'].min():.0f}-{s['x'].max():.0f}]  "
            f"head-foot {s['y'].median():.0f} [{s['y'].min():.0f}-{s['y'].max():.0f}]  "
            f"front-back {s['z'].median():.0f} [{s['z'].min():.0f}-{s['z'].max():.0f}] mm   "
            f"volume {v.median():.0f} mL [{v.min():.0f}-{v.max():.0f}]")
        summ.append({"box": n, **{f"{a}_median_mm": s[a].median() for a in "xyz"}, "vol_median_ml": v.median()})
    pd.DataFrame(summ).to_csv(an / "box_size_summary.csv", index=False)
    log("== growth beyond the cecum box, median mm (cases that grew)")
    for n in ("a20", "a40"):
        log("  " + n + ": " + "  ".join(f"{lab} {df[f'{n}_{f}_mm'].median():.0f} ({int((df[f'{n}_{f}_mm'] > 0).sum())})"
                                       for f, lab in FACES))
    log("== small intestine kept and terminal-ileum equivalent (upper bound)")
    ti_rows = []
    for n in ("a20", "a40"):
        v = df[f"{n}_si_ml"]
        log(f"  {n}: SI kept median {v.median():.0f} mL [IQR {v.quantile(.25):.0f}-{v.quantile(.75):.0f}]")
        for L in (5, 10, 20, 30):
            cnt = [int((df[f"{n}_ti_equiv_cm_at_{cs:g}cm2"] >= L).sum()) for cs in TI_CROSS_SECTION_CM2]
            log(f"      >= {L:2d} cm: {cnt[0]:3d} cases at 5 cm2, {cnt[1]:3d} at 7 cm2")
            ti_rows.append({"box": n, "ti_cm": L, "cases_5cm2": cnt[0], "cases_7cm2": cnt[1], "n": len(df)})
    pd.DataFrame(ti_rows).to_csv(an / "ti_equivalent_coverage.csv", index=False)
    log("== interface-centre position within the body (fraction: x 0=patient right, y 0=inferior, z 0=anterior)")
    for a in "xyz":
        v = df[f"ic_rel_body_{a}"]
        log(f"  {a}: median {v.median():.2f}  IQR {v.quantile(.25):.2f}-{v.quantile(.75):.2f}")

    grid_figure(rows, an)
    size_figure(df, an)
    growth_figure(df, an)
    ti_figure(df, an)
    junction_figure(df, an)
    no_contact = df.loc[df.ic_method != "contact", "case_id"].tolist()
    ids = list(dict.fromkeys(no_contact + [74, 2]
                             + df.nlargest(2, "a40_vol_ml").case_id.tolist() + df.nsmallest(2, "a20_vol_ml").case_id.tolist()
                             + df.loc[df.cecum_stray_pieces_ignored > 0].nlargest(2, "cecum_stray_vox_ignored").case_id.tolist()))
    closeup_figure(rows, ids, an / "closeups", "closeups.png",
                   "Close-ups: no-contact cases, 74, reference 2, largest a40, smallest a20, most stray cecum voxels")
    log(f"  close-ups: {ids}")
    log(f"wrote boxes.csv, {len(df)} box masks, analysis/ in {args.out}")


if __name__ == "__main__":
    main()
