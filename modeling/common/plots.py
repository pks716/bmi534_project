"""
shared report figures for every localization method. `df` is a
per-case metrics table with columns split (cv / test), fold, case_id, method,
box, and the metrics of common.metrics. Several methods are drawn side by side.

  1_summary_scores.png     IoU, GT-box coverage, cecum coverage, centre error:
                           CV mean +- SD over folds, fold means, test
  2_where_it_misses.png    median per-axis centre error (CV)
  3_case_distribution.png  share of cases reaching at least a given IoU / cecum coverage
  4_test_examples.png      worst / typical / best case boxes (drawn by the caller's predictions)
  0a-0d_per_fold_*.png     one file per metric: per fold (fold 0 .. 4), CV mean +- SD and test, per box
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

from metrics import BOXES, DATA

BOX_LABEL = {"cecum": "cecum box", "a20": "a20 box", "a40": "a40 box"}
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
BOX_COLORS = {"cecum": "#e87ba4", "a20": "#eda100", "a40": "#6250d6"}
CECUM_OUTLINE, IC_COLOR = "#d55181", "#d03b3b"
# methods: first = reference (muted), others in fixed order
METHOD_HATCH = [None, None, "//", "..", "xx"]
METHOD_ALPHA = [0.35, 0.95, 0.95, 0.95, 0.95]


def style(ax, grid_axis="y"):
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def summary_figure(df: pd.DataFrame, methods: list[str], out: Path, title: str):
    panels = [("iou", "How well does the box overlap the true box?", "IoU (1 = perfect)", True),
              ("box_coverage", "How much of the true box does it contain?", "fraction of true box inside", True),
              ("cecum_coverage", "How much of the cecum does it contain?", "fraction of cecum inside", True),
              ("center_err_mm", "How far off is the box centre?", "centre error (mm, lower = better)", False)]
    nm = len(methods)
    w = 0.8 / nm
    fig, axes = plt.subplots(1, 4, figsize=(18 + 1.5 * (nm - 1), 5), facecolor=SURFACE)
    rng = np.random.default_rng(1)
    for ax, (col, q, ylab, frac) in zip(axes, panels):
        for k, b in enumerate(BOXES):
            for mi, m in enumerate(methods):
                d = df[(df.method == m) & (df.box == b)]
                fm = d[d.split == "cv"].groupby("fold")[col].mean()
                x = k + (mi - (nm - 1) / 2) * w
                if len(fm):
                    ax.bar(x, fm.mean(), w * 0.9, color=BOX_COLORS[b], alpha=METHOD_ALPHA[mi], hatch=METHOD_HATCH[mi],
                           edgecolor=SURFACE if METHOD_HATCH[mi] is None else INK, linewidth=0.8 if METHOD_HATCH[mi] else 2)
                    if len(fm) > 1:
                        ax.errorbar(x, fm.mean(), yerr=fm.std(), color=INK, capsize=3, lw=1)
                    ax.scatter(x - w * 0.15 + rng.random(len(fm)) * w * 0.3, fm, s=10, c=SURFACE, edgecolors=INK,
                               linewidths=0.7, zorder=3)
                    top = fm.mean() + (fm.std() if len(fm) > 1 else 0)
                    ax.text(x, top + (0.02 if frac else 1.2), f"{fm.mean():.2f}" if frac else f"{fm.mean():.0f}",
                            ha="center", va="bottom", fontsize=7.5, color=INK)
                t = d[d.split == "test"][col]
                if len(t):
                    ax.scatter([x], [t.mean()], s=40, marker="D", c=INK, zorder=4)
        ax.set_xticks(range(3), [BOX_LABEL[b] for b in BOXES], fontsize=9, color=INK)
        if frac:
            ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylab, fontsize=8, color=MUTED)
        ax.set_title(q, fontsize=10, color=INK, loc="left")
        style(ax)
    handles = []
    for mi, m in enumerate(methods):
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#8a8984", alpha=METHOD_ALPHA[mi], hatch=METHOD_HATCH[mi],
                                     edgecolor=INK if METHOD_HATCH[mi] else "none", label=f"{m}: CV mean ± SD over folds"))
    handles += [plt.Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK, label="one fold's mean"),
                plt.Line2D([], [], marker="D", ls="", color=INK, label="held-out test")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(out / "1_summary_scores.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def miss_figure(df: pd.DataFrame, methods: list[str], out: Path, split: str = "cv"):
    d = df[df.split == split]
    axes_names = [("err_x_mm", "left-right"), ("err_y_mm", "head-foot"), ("err_z_mm", "front-back")]
    nm = len(methods)
    fig, axes = plt.subplots(1, nm, figsize=(7.5 * nm, 4), facecolor=SURFACE, sharex=True, squeeze=False)
    h = 0.26
    for ax, m in zip(axes[0], methods):
        for k, b in enumerate(BOXES):
            for j, (col, _) in enumerate(axes_names):
                v = d[(d.method == m) & (d.box == b)][col]
                y = j + (1 - k) * h
                ax.barh(y, v.median(), h * 0.9, color=BOX_COLORS[b], label=BOX_LABEL[b] if j == 0 else None)
                ax.plot([v.quantile(.25), v.quantile(.75)], [y, y], color=INK, lw=1)
                ax.text(v.quantile(.75) + 0.8, y, f"{v.median():.0f} mm", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(3), [n for _, n in axes_names], fontsize=10, color=INK)
        ax.invert_yaxis()
        ax.set_xlabel("centre error along this axis (mm) — bar = median, line = middle 50% of cases", fontsize=8, color=MUTED)
        ax.set_title(f"{m}: where does the box miss? ({'CV' if split == 'cv' else 'test'})", fontsize=11,
                     color=INK, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        style(ax, "x")
    fig.savefig(out / f"2_where_it_misses{'' if split == 'cv' else '_' + split}.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def distribution_figure(df: pd.DataFrame, methods: list[str], out: Path, split: str = "cv"):
    sname = "CV" if split == "cv" else split
    styles = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    xs = np.linspace(0, 1, 101)
    for ax, col, xl, q in ((axes[0], "iou", "IoU at least …", f"In how many {sname} cases is the overlap at least x?"),
                           (axes[1], "cecum_coverage", "fraction of cecum inside at least …",
                            f"In how many {sname} cases does the box contain at least x of the cecum?")):
        for b in BOXES:
            for mi, m in enumerate(methods):
                v = df[(df.method == m) & (df.box == b) & (df.split == split)][col].values
                if len(v):
                    ax.plot(xs, [(v >= x).mean() * 100 for x in xs], color=BOX_COLORS[b], ls=styles[mi % 4], lw=2,
                            alpha=0.55 if (mi == 0 and len(methods) > 1) else 1, label=f"{BOX_LABEL[b]} — {m}")
        ax.set_xlabel(xl, fontsize=9, color=MUTED)
        ax.set_ylabel("% of cases", fontsize=9, color=MUTED)
        ax.set_ylim(0, 102)
        ax.set_title(q, fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].axvline(0.5, color=MUTED, lw=0.8, ls=":")
    axes[0].text(0.51, 95, "IoU 0.5", fontsize=8, color=MUTED)
    axes[1].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.savefig(out / f"3_case_distribution{'' if split == 'cv' else '_' + split}.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def example_figure(df: pd.DataFrame, cases: pd.DataFrame, preds: dict, method: str, split: str, out: Path,
                   ref_preds: dict | None = None, ref_name: str = "average box"):
    """Worst / typical / best a20 IoU in `split` for `method`. preds[(case_id, box)] = (lo, hi)."""
    d = df[(df.method == method) & (df.split == split) & (df.box == "a20")].sort_values("iou").reset_index(drop=True)
    picks = [("Worst", d.case_id.iloc[0]), ("Typical", d.case_id.iloc[len(d) // 2]), ("Best", d.case_id.iloc[-1])]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5), facecolor=SURFACE, gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (tag, cid) in enumerate(picks):
        case = cases.loc[cid]
        x = np.asarray(nib.load(DATA / case.image).dataobj, np.float32)
        lab = np.asarray(nib.load(DATA / case.label).dataobj)
        c = ((case.a40_lo + case.a40_hi) / 2).astype(int)
        for i, (a, b, sl, ce) in enumerate(((0, 1, x[:, :, c[2]], (lab == 5).any(2)), (0, 2, x[:, c[1], :], (lab == 5).any(1)))):
            ax = axes[i, j]
            ax.imshow(sl.T, cmap="gray", origin="lower", aspect=case.sp[b] / case.sp[a], vmin=-1.5, vmax=2.5)
            ax.contour(ce.T, levels=[0.5], colors=[CECUM_OUTLINE], linewidths=1.0)
            for bx in ("a20", "a40"):
                g_lo, g_hi = case[f"{bx}_lo"], case[f"{bx}_hi"]
                ax.add_patch(plt.Rectangle((g_lo[a] - .5, g_lo[b] - .5), g_hi[a] - g_lo[a], g_hi[b] - g_lo[b],
                                           fill=False, ec=BOX_COLORS[bx], lw=2))
                p_lo, p_hi = preds[(cid, bx)]
                ax.add_patch(plt.Rectangle((p_lo[a] - .5, p_lo[b] - .5), p_hi[a] - p_lo[a], p_hi[b] - p_lo[b],
                                           fill=False, ec=BOX_COLORS[bx], lw=2, ls=(0, (4, 3))))
                if ref_preds is not None:
                    r_lo, r_hi = ref_preds[(cid, bx)]
                    ax.add_patch(plt.Rectangle((r_lo[a] - .5, r_lo[b] - .5), r_hi[a] - r_lo[a], r_hi[b] - r_lo[b],
                                               fill=False, ec=MUTED, lw=1, ls=":"))
            ax.plot(case.ic[a], case.ic[b], "x", color=IC_COLOR, ms=7, mew=1.8)
            ax.set_xticks([]), ax.set_yticks([])
        r = d.set_index("case_id").loc[cid]
        r40 = df[(df.method == method) & (df.split == split) & (df.case_id == cid) & (df.box == "a40")].iloc[0]
        axes[0, j].set_title(f"{tag}: {split} case {cid}\na20 IoU {r.iou:.2f} · a40 IoU {r40.iou:.2f} · "
                             f"centre off by {r.center_err_mm:.0f} mm", fontsize=10, color=INK)
    axes[0, 0].set_ylabel("coronal slice  (head up, patient right on the left)", fontsize=9, color=MUTED)
    axes[1, 0].set_ylabel("depth view  (front at the bottom)", fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], color=BOX_COLORS["a20"], lw=2, label="true a20"),
               plt.Line2D([], [], color=BOX_COLORS["a20"], lw=2, ls=(0, (4, 3)), label=f"{method} a20"),
               plt.Line2D([], [], color=BOX_COLORS["a40"], lw=2, label="true a40"),
               plt.Line2D([], [], color=BOX_COLORS["a40"], lw=2, ls=(0, (4, 3)), label=f"{method} a40")]
    if ref_preds is not None:
        handles.append(plt.Line2D([], [], color=MUTED, lw=1, ls=":", label=ref_name))
    handles += [plt.Line2D([], [], color=CECUM_OUTLINE, lw=1.2, label="cecum (all slices)"),
                plt.Line2D([], [], marker="x", ls="", color=IC_COLOR, mew=1.8, label="cecum–SI interface centre")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{method} on {'held-out test' if split == 'test' else 'CV validation'} patients "
                 f"(solid = truth, dashed = prediction)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(out / f"4_{split}_examples.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


FOLD_PANELS = [
    ("iou", "0a_per_fold_iou.png", "How well does the box overlap the true box?",
     "IoU = overlap ÷ (predicted ∪ true). 1 = identical boxes. Penalises both missing the true box and "
     "being too big.", "IoU (1 = perfect)", True),
    ("box_coverage", "0b_per_fold_box_coverage.png", "How much of the true box does the prediction contain?",
     "Coverage = overlap ÷ true box. 1 = the whole true box is inside the prediction. Does NOT penalise a "
     "prediction that is too big.", "fraction of the true box inside", True),
    ("cecum_coverage", "0c_per_fold_cecum_coverage.png", "How much of the cecum does the prediction contain?",
     "Fraction of the cecum's voxels inside the predicted box (label-defined, no landmark needed).",
     "fraction of the cecum inside", True),
    ("center_err_mm", "0d_per_fold_centre_error.png", "How far off is the box centre?",
     "3D distance between the predicted and the true box centre.", "centre error (mm, lower = better)", False),
]


def fold_figure(df: pd.DataFrame, method: str, ref: str, out: Path, title: str,
                test_label: str = "test (5-fold ensemble)"):
    """Per-fold bar plots, one file per metric: groups = fold 0..K, CV mean (+- SD over folds), test;
    within a group one pair of bars per box: reference (light) and method (solid, labelled)."""
    (out / "0_per_fold_scores.png").unlink(missing_ok=True)  # superseded combined figure
    folds = sorted(df[df.split == "cv"].fold.unique())
    groups = [f"fold {k}" for k in folds] + ["CV mean ± SD", test_label]
    has_test = (df.split == "test").any()
    if not has_test:
        groups = groups[:-1]
    pair_w, gap = 0.13, 0.02
    for col, fname, q, expl, ylab, frac in FOLD_PANELS:
        fig, ax = plt.subplots(figsize=(15, 5.2), facecolor=SURFACE)
        for gi, g in enumerate(groups):
            for bi, b in enumerate(BOXES):
                for mi, (m, alpha) in enumerate(((ref, 0.3), (method, 0.95))):
                    d = df[(df.method == m) & (df.box == b)]
                    if g.startswith("fold"):
                        v, sd = d[(d.split == "cv") & (d.fold == int(g.split()[1]))][col].mean(), None
                    elif g.startswith("CV"):
                        fm = d[d.split == "cv"].groupby("fold")[col].mean()
                        v, sd = fm.mean(), fm.std()
                    else:
                        v, sd = d[d.split == "test"][col].mean(), None
                    x = gi + (bi - 1) * (2 * pair_w + gap) + (mi - 0.5) * pair_w
                    ax.bar(x, v, pair_w * 0.92, color=BOX_COLORS[b], alpha=alpha,
                           edgecolor=INK if g.startswith("test") and mi else "none", linewidth=0.8)
                    if sd is not None:
                        ax.errorbar(x, v, yerr=sd, color=INK, capsize=2, lw=0.9)
                    if mi == 1:
                        ax.text(x, v + (sd or 0) + (0.015 if frac else 0.8), f"{v:.2f}" if frac else f"{v:.0f}",
                                ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90 if frac else 0)
        for gi in range(len(groups) - 1):
            ax.axvline(gi + 0.5, color=GRID, lw=1)
        ax.axvline(len(folds) - 0.5, color=MUTED, lw=1, ls="--")
        ax.set_xticks(range(len(groups)), groups, fontsize=10, color=INK)
        ax.set_xlim(-0.55, len(groups) - 0.45)
        if frac:
            ax.set_ylim(0, 1.12)
        ax.set_ylabel(ylab, fontsize=9, color=MUTED)
        ax.set_title(f"{q}\n", fontsize=12, color=INK, loc="left")
        ax.text(0, 1.015, expl, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
        style(ax)
        handles = [plt.Rectangle((0, 0), 1, 1, color=BOX_COLORS[b], alpha=a, label=f"{BOX_LABEL[b]} — {m}")
                   for m, a in ((method, 0.95), (ref, 0.3)) for b in BOXES]
        fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, frameon=False,
                   bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(title, fontsize=10, color=MUTED, x=0.01, ha="left", y=1.04)
        fig.savefig(out / fname, dpi=110, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
