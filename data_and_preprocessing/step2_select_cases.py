"""
case selection: keep a case only if both structures of the
ileocecal region (cecum and small intestine) are present in the label.

Rule (both must hold)
  1. cecum present as a real structure: largest connected cecum component
     >= --min-cecum-ml (default 1.0 mL) - excludes absent cecum and stray specks
  2. small intestine present: >= --min-si-ml (default 1.0 mL)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "preprocessed_data"

CECUM, SMALL_INTESTINE = 5, 3
CLASS_NAMES = {0: "background", 1: "stomach", 2: "duodenum", 3: "small_intestine",
               4: "appendix", 5: "cecum", 6: "ascending_colon", 7: "transverse_colon",
               8: "descending_colon", 9: "sigmoid_colon", 10: "rectum"}
CLASS_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4",
                6: "#008300", 7: "#6250d6", 8: "#e34948", 9: "#104281", 10: "#8a4a1f"}
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
EXCLUDE_COLOR, CONTACT_COLOR = "#d03b3b", "#fab219"

FACE_3D = ndimage.generate_binary_structure(3, 1)
CROSS_2D = np.zeros((3, 3, 3), bool)
CROSS_2D[:, :, 1] = ndimage.generate_binary_structure(2, 1)  # in-plane only (axis 2 = slice)


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


def junction_metrics(lab: np.ndarray, voxel_ml: float) -> tuple[dict, np.ndarray, np.ndarray]:
    ce, si = lab == CECUM, lab == SMALL_INTESTINE
    direct = ce & ndimage.binary_dilation(si, FACE_3D)
    near_si = ndimage.binary_dilation(si, CROSS_2D, iterations=2) | ndimage.binary_dilation(si, FACE_3D)
    tol = ce & near_si
    cc, k = ndimage.label(ce, np.ones((3, 3, 3)))
    largest = int(np.bincount(cc.ravel())[1:].max()) if k else 0
    m = {
        "cecum_vox": int(ce.sum()),
        "cecum_ml": round(ce.sum() * voxel_ml, 3),
        "cecum_n_comp": int(k),
        "cecum_largest_vox": largest,
        "cecum_largest_ml": round(largest * voxel_ml, 3),
        "si_vox": int(si.sum()),
        "si_ml": round(si.sum() * voxel_ml, 3),
        "contact_direct_vox": int(direct.sum()),
        "contact_tol_vox": int(tol.sum()),
        "contact_slices": int(tol.any(axis=(0, 1)).sum()),
    }
    return m, direct, tol


def decide(m: dict, min_cecum_ml: float, min_si_ml: float) -> tuple[bool, str]:
    reasons = []
    if m["cecum_vox"] == 0:
        reasons.append("no cecum")
    elif m["cecum_largest_ml"] < min_cecum_ml:
        reasons.append(f"cecum largest component {m['cecum_largest_ml']:.3f} mL < {min_cecum_ml} mL")
    if m["si_ml"] < min_si_ml:
        reasons.append(f"small intestine {m['si_ml']:.3f} mL < {min_si_ml} mL")
    return (not reasons), "; ".join(reasons)


def junction_figure(row, lab, x, tol, m, include, reason, out: Path, n_slices=4):
    per_z = (lab == CECUM).sum(axis=(0, 1)) + 5 * tol.sum(axis=(0, 1))
    zs = sorted(int(z) for z in np.argsort(per_z)[::-1][:n_slices] if per_z[z] > 0)
    if not zs:  # no cecum at all: show where small intestine meets the right colon region
        si_z = (lab == SMALL_INTESTINE).sum(axis=(0, 1))
        zs = sorted(int(z) for z in np.argsort(si_z)[::-1][:n_slices])
    focus = np.isin(lab, [CECUM]) if (lab == CECUM).any() else np.isin(lab, [6, SMALL_INTESTINE])
    pts = np.argwhere(focus)
    if (lab == CECUM).any() is False or pts.size == 0:
        pts = np.argwhere(lab > 0)
    # centre on the junction if it exists, else on the cecum / right lower quadrant
    centre = np.argwhere(tol).mean(0) if tol.any() else pts.mean(0)
    if not (lab == CECUM).any():
        right = pts[pts[:, 0] < np.median(pts[:, 0])]  # patient right = low axis-0
        centre = right.mean(0)
    c0, c1 = int(centre[0]), int(centre[1])
    h0, h1 = int(45 / row.sx), int(45 / row.sy)
    w0 = slice(max(c0 - h0, 0), min(c0 + h0, lab.shape[0]))
    w1 = slice(max(c1 - h1, 0), min(c1 + h1, lab.shape[1]))
    lo, hi = np.percentile(x[x > 0], [0.5, 99.5])
    xn = np.clip((x - lo) / (hi - lo), 0, 1)

    fig, axes = plt.subplots(2, len(zs), figsize=(3.1 * len(zs), 6.6), facecolor=SURFACE, squeeze=False)
    for j, z in enumerate(zs):
        full, zoom = axes[0, j], axes[1, j]
        full.imshow(xn[:, :, z].T, cmap="gray", aspect=row.sy / row.sx)
        full.add_patch(plt.Rectangle((w0.start, w1.start), w0.stop - w0.start, w1.stop - w1.start,
                                     fill=False, ec=CONTACT_COLOR, lw=1.0))
        full.set_title(f"slice {z}", fontsize=8, color=INK)
        zoom.imshow(xn[w0, w1, z].T, cmap="gray", aspect=row.sy / row.sx, interpolation="nearest")
        sl = lab[w0, w1, z]
        for c in np.unique(sl):
            if c:
                lw = 1.6 if c in (CECUM, SMALL_INTESTINE) else 0.6
                zoom.contour((sl == c).T, levels=[0.5], colors=[CLASS_COLORS[c]], linewidths=lw)
                if c in (CECUM, SMALL_INTESTINE) and (sl == c).sum() >= 5:
                    cy, cx = ndimage.center_of_mass(sl == c)
                    zoom.text(cy, cx, CLASS_NAMES[c].replace("_", " "), fontsize=7, color=INK, ha="center",
                              bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
        ys, xs = np.nonzero(tol[w0, w1, z].T)
        zoom.scatter(xs, ys, s=7, c=CONTACT_COLOR, marker="s", linewidths=0)
        zoom.set_title(f"{tol[:, :, z].sum()} contact vox", fontsize=8, color=MUTED)
        for a in (full, zoom):
            a.set_xticks([]), a.set_yticks([])
    verdict = "INCLUDE" if include else "EXCLUDE"
    fig.suptitle(f"case {row.case_id:03d} — {verdict}"
                 + (f" ({reason})" if reason else "")
                 + f"\ncecum {m['cecum_ml']:.2f} mL (largest piece {m['cecum_largest_ml']:.2f}), "
                   f"contact {m['contact_tol_vox']} vox (direct {m['contact_direct_vox']}) "
                   f"on {m['contact_slices']} slices",
                 fontsize=10, color=EXCLUDE_COLOR if not include else INK, x=0.01, ha="left")
    handles = [plt.Line2D([], [], color=CLASS_COLORS[CECUM], lw=2, label="cecum"),
               plt.Line2D([], [], color=CLASS_COLORS[SMALL_INTESTINE], lw=2, label="small intestine"),
               plt.Line2D([], [], marker="s", ls="", color=CONTACT_COLOR, label="junction contact voxels")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(out / f"case_{row.case_id:03d}.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def contact_strip(df: pd.DataFrame, out: Path):
    d = df.sort_values("contact_tol_vox").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 3.8), facecolor=SURFACE)
    xs = np.arange(len(d))
    ok = d.include.values
    ax.scatter(xs[ok], d.contact_tol_vox[ok], s=14, c="#2a78d6", linewidths=0, label="included")
    ax.scatter(xs[~ok], d.contact_tol_vox[~ok], s=40, c=EXCLUDE_COLOR, marker="X", linewidths=0, label="excluded")
    for i in np.where(~ok)[0]:
        ax.annotate(str(d.case_id[i]), (xs[i], d.contact_tol_vox[i]), xytext=(4, 6),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(bottom=0)
    ax.set_xticks([])
    ax.set_xlabel("cases, sorted by contact", fontsize=9, color=MUTED)
    ax.set_ylabel("cecum voxels touching small intestine", fontsize=9, color=MUTED)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("Cecum–small intestine contact per case (reference only, not a selection criterion)",
                 fontsize=11, color=INK, loc="left")
    fig.savefig(out / "junction_contact_strip.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="preprocessed_data folder")
    ap.add_argument("--min-cecum-ml", type=float, default=1.0)
    ap.add_argument("--min-si-ml", type=float, default=1.0)
    ap.add_argument("--borderline", type=int, default=100,
                    help="included cases with contact below this get a close-up figure (info only)")
    args = ap.parse_args()
    sel_dir = args.out / "step2_selection"
    (sel_dir / "cases").mkdir(parents=True, exist_ok=True)
    log = Log(sel_dir / "selection_log.txt")

    man = pd.read_csv(args.out / "step1_manifest.csv")
    log(f"step2_select_cases  cases in={len(man)}  rule: cecum largest component >= "
        f"{args.min_cecum_ml} mL AND small intestine >= {args.min_si_ml} mL (contact not used)")
    rows, cache = [], {}
    for i, row in enumerate(man.itertuples(), 1):
        lab = np.asarray(nib.load(HERE / row.label).dataobj)
        m, _, tol = junction_metrics(lab, row.sx * row.sy * row.sz / 1000.0)
        include, reason = decide(m, args.min_cecum_ml, args.min_si_ml)
        rows.append({"case_id": row.case_id, **m, "include": include, "exclude_reason": reason})
        cache[row.case_id] = tol
        print(f"\r[{i}/{len(man)}] case {row.case_id}", end="", flush=True)
    print()
    met = pd.DataFrame(rows)
    met.to_csv(sel_dir / "junction_metrics.csv", index=False)

    out = man.merge(met[["case_id", "include", "exclude_reason", "cecum_ml", "cecum_largest_ml",
                         "si_ml", "contact_direct_vox", "contact_tol_vox"]], on="case_id")
    out.to_csv(args.out / "step2_manifest.csv", index=False)

    log()
    log(f"contact (tolerant) over all cases: median {met.contact_tol_vox.median():.0f}, "
        f"IQR {met.contact_tol_vox.quantile(.25):.0f}-{met.contact_tol_vox.quantile(.75):.0f}")
    log(f"INCLUDED: {int(met.include.sum())}   EXCLUDED: {int((~met.include).sum())}")
    for r in met[~met.include].itertuples():
        log(f"  excluded case {r.case_id}: {r.exclude_reason}")
    border = met[met.include & (met.contact_tol_vox < args.borderline)].sort_values("contact_tol_vox")
    log(f"low-contact included (contact < {args.borderline}, info only): {len(border)}")
    for r in border.itertuples():
        log(f"  case {r.case_id}: contact {r.contact_tol_vox} (direct {r.contact_direct_vox}), "
            f"cecum {r.cecum_ml:.2f} mL, {r.contact_slices} slices")

    figs = pd.concat([met[~met.include], border])
    for r in figs.itertuples():
        row = man.set_index("case_id").loc[r.case_id]
        row = row.rename({"label": "label"}); row["case_id"] = r.case_id
        img = nib.load(HERE / row["image"]).get_fdata(dtype=np.float32)
        lab = np.asarray(nib.load(HERE / row["label"]).dataobj)
        junction_figure(pd.Series(row).to_frame().T.itertuples().__next__(), lab, img,
                        cache[r.case_id], r._asdict(), r.include, r.exclude_reason, sel_dir / "cases")
    contact_strip(met, sel_dir)
    log()
    log(f"wrote {args.out / 'step2_manifest.csv'}")
    log(f"figures: {len(figs)} close-ups in {sel_dir / 'cases'}, junction_contact_strip.png")


if __name__ == "__main__":
    main()
