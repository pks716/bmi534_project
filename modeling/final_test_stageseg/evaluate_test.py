"""
held-out test set (22 patients, never used for training, model or
epoch selection)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
MODELING = HERE.parent
SEQ = MODELING / "unet2d_sequential"
RUN = SEQ / "ctx1_100ep_full_a40seg_stageseg"  
sys.path.insert(0, str(MODELING / "common"))
sys.path.insert(0, str(MODELING / "unet2d_det"))
from data import load_volumes, pad2d 
from detection import OUT_CHANNELS 
from metrics import DATA, fit_average_box, load_cases, metrics, predict_average_box 


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


seq = _load("seq_train", SEQ / "train.py")
from train import boxes_mask 

BOXES = ("a40", "a20", "cecum")
AXES = ("x", "y", "z")
AXIS_LABEL = {"x": "left-right", "y": "head-foot", "z": "front-back"}
ENS, ALL, ENS_LAST, AVG = "5-fold ensemble", "all-90 model", "5-fold ensemble (last epoch)", "average box"
FOLD_MODELS = [f"fold {k} model" for k in range(5)]
MAIN = [ENS, ALL, ENS_LAST, AVG]            # table / figure order
SEG_CLASSES = ((3, "small intestine"), (5, "cecum"), (6, "ascending colon"))
N_BOOT, SEED, BETTER = 10_000, 0, 0.02

INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
COLORS = {ENS: "#2a78d6", ALL: "#eb6834", ENS_LAST: "#1baf7a", AVG: "#8a8984", "fold models": "#eda100"}
MARKERS = {ENS: "s", ALL: "D", ENS_LAST: "^", AVG: "o", "fold models": "v"}
BOX_COLORS = {"cecum": "#e87ba4", "a20": "#eda100", "a40": "#6250d6"}
SEG_COLORS = {3: "#1baf7a", 5: "#e87ba4", 6: "#2a78d6"}

for d in ("data", "tables", "figures", "visuals", "predictions"):
    (HERE / d).mkdir(exist_ok=True)
_logf = open(HERE / "report_log.txt", "w")


def log(msg=""):
    print(msg, flush=True)
    _logf.write(msg + "\n")


def style(ax, grid_axis="y"):
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name, folder="figures", dpi=200):
    fig.savefig(HERE / folder / name, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fmt(v) -> str:
    return "x".join(f"{x:g}" for x in v)


def fmt_p(p) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- models

def cfg() -> argparse.Namespace:
    c = {"a40_seg": True, "a40_pos": False, "seg_classes": "si,cecum,asc", "crop": "full",
         **json.load(open(RUN / "fold_0" / "a40" / "config.json"))}
    c["crop"] = "full"
    # inner-stage seg heads (from the a20 / cecum configs of the stage-seg run)
    c["a20_seg_classes"] = json.load(open(RUN / "fold_0" / "a20" / "config.json"))["a20_seg_classes"]
    c["cecum_seg_classes"] = json.load(open(RUN / "fold_0" / "cecum" / "config.json"))["cecum_seg_classes"]
    assert (c["a20_seg_classes"], c["cecum_seg_classes"]) == ("cecum,si", "cecum,asc")
    assert seq.seg_classes(argparse.Namespace(**c)) == SEG_CLASSES
    return argparse.Namespace(**{k: c[k] for k in ("a40_seg", "a40_pos", "crop", "arch", "seg_classes", "tau",
                                                  "a20_seg_classes", "cecum_seg_classes")})


def load_models(folder: Path, ckpt: str, args, device) -> dict:
    out = {}
    for box, _, parent in seq.STAGES:
        m = seq.stage_model(args, parent).to(device)
        m.load_state_dict(torch.load(folder / box / ckpt, map_location=device)["model"])
        out[box] = m.eval()
    return out


def cascade(models: dict, vols, ids, cases, args, device):
    """{box: {cid: (lo, hi)}} chained on predicted parents, and {box: ...} from the true parent."""
    pred, tp, parents = {}, {}, None
    for box, li, parent in seq.STAGES:
        pred[box] = seq.predict_boxes(models[box], vols, ids, li, parents, device, args.tau, args.crop)
        if parent is not None:
            tp[box] = seq.predict_boxes(models[box], vols, ids, li, seq.true_parents(cases, ids, parent),
                                        device, args.tau, args.crop)
        parents = pred[box]
    return pred, tp


@torch.no_grad()
def predict_seg(models: list, v: dict, device, batch=16) -> np.ndarray:
    """a40 seg head argmax (as GI label values) of the softmax averaged over `models`."""
    X, Y, Z = v["img"].shape
    out = np.zeros((X, Y, Z), np.uint8)
    lut = np.array([0] + [lab for lab, _ in SEG_CLASSES], np.uint8)
    for s in range(0, Z, batch):
        ks = range(s, min(s + batch, Z))
        x = torch.from_numpy(np.stack([pad2d(v["img"][:, :, k][None], v["bg"]) for k in ks])).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            prob = torch.stack([m(x)[:, OUT_CHANNELS:].float().softmax(1) for m in models]).mean(0)
        out[:, :, s:s + len(ks)] = lut[np.moveaxis(prob.argmax(1)[:, :X, :Y].cpu().numpy(), 0, 2)]
    return out


# ---------------------------------------------------------------- metrics

def row(case, method, setting, box, lo, hi) -> dict:
    g_lo, g_hi, sp = case[f"{box}_lo"], case[f"{box}_hi"], case.sp
    m = metrics(case, box, lo, hi)
    r = {"method": method, "case_id": int(case.name), "setting": setting, "box": box, **m,
         "lo_vox": fmt(lo), "hi_vox": fmt(hi), "gt_lo_vox": fmt(g_lo), "gt_hi_vox": fmt(g_hi)}
    for a, ax in enumerate(AXES):
        r[f"gt_size_{ax}_mm"] = (g_hi[a] - g_lo[a]) * sp[a]
        r[f"pred_size_{ax}_mm"] = (hi[a] - lo[a]) * sp[a]
        r[f"size_ratio_{ax}"] = r[f"pred_size_{ax}_mm"] / r[f"gt_size_{ax}_mm"]
        r[f"shift_{ax}_mm"] = ((lo[a] + hi[a]) - (g_lo[a] + g_hi[a])) / 2 * sp[a]
        r[f"wall_{ax}_lo_mm"] = (g_lo[a] - lo[a]) * sp[a]
        r[f"wall_{ax}_hi_mm"] = (hi[a] - g_hi[a]) * sp[a]
    r["vol_ratio"] = m["pred_vol_ml"] / m["gt_vol_ml"]
    r["precision"] = m["box_coverage"] * m["gt_vol_ml"] / m["pred_vol_ml"]
    return r


def boot_ci(x, rng) -> tuple[float, float]:
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def wil(d) -> float:
    d = np.asarray(d)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


# ---------------------------------------------------------------- main

def main():
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda")
    splits = json.load(open(MODELING / "splits" / "splits.json"))
    test_ids = splits["test"]
    trainval = sorted(c for f in splits["folds"] for c in f["val"])
    assert not set(test_ids) & set(trainval) and len(test_ids) == 22
    cases = load_cases()
    vols = load_volumes(cases, test_ids)
    labels = {c: np.asarray(nib.load(DATA / cases.loc[c].label).dataobj) for c in test_ids}
    args = cfg()
    assert (RUN / "fold_all" / "cecum" / "best.pt").exists(), "train the all-90 model first (train.py --fold -1)"

    folds = [load_models(RUN / f"fold_{k}", "best.pt", args, device) for k in range(5)]
    folds_last = [load_models(RUN / f"fold_{k}", "ckpt_ep100.pt", args, device) for k in range(5)]
    all90 = load_models(RUN / "fold_all", "best.pt", args, device)
    method_models = {ENS: {b: [f[b] for f in folds] for b in BOXES}, ALL: all90,
                     ENS_LAST: {b: [f[b] for f in folds_last] for b in BOXES},
                     **{FOLD_MODELS[k]: folds[k] for k in range(5)}}

    rows, preds = [], {}
    for method, models in method_models.items():
        pred, tp = cascade(models, vols, test_ids, cases, args, device)
        preds[method] = pred
        for c in test_ids:
            for box in BOXES:
                rows.append(row(cases.loc[c], method, "cascade", box, *pred[box][c]))
                if box in tp:
                    rows.append(row(cases.loc[c], method, "true parent", box, *tp[box][c]))
        log(f"predicted: {method}")
    fb = fit_average_box(cases, trainval)
    preds[AVG] = {b: {c: predict_average_box(cases.loc[c], fb[b]) for c in test_ids} for b in BOXES}
    for c in test_ids:
        for box in BOXES:
            rows.append(row(cases.loc[c], AVG, "cascade", box, *preds[AVG][box][c]))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(HERE / "data" / "per_case_metrics.csv", index=False)

    # seg head on test + saved predictions
    seg = {ENS: [f["a40"] for f in folds], ALL: [all90["a40"]]}
    srows, segs = [], {}
    for method in (ENS, ALL, ENS_LAST, AVG):
        od = HERE / "predictions" / method.replace(" ", "_").replace("(", "").replace(")", "")
        od.mkdir(exist_ok=True)
        for c in test_ids:
            aff = nib.load(DATA / cases.loc[c].image).affine
            bx = {b: preds[method][b][c] for b in BOXES}
            nib.save(nib.Nifti1Image(boxes_mask(vols[c]["img"].shape, bx), aff), od / f"case_{c:03d}_boxes.nii.gz")
            if method in seg:
                s = predict_seg(seg[method], vols[c], device)
                segs[(method, c)] = s
                nib.save(nib.Nifti1Image(s, aff), od / f"case_{c:03d}_a40seg.nii.gz")
                vml = np.prod(cases.loc[c].sp) / 1000
                for lab, name in SEG_CLASSES:
                    p, t = s == lab, labels[c] == lab
                    srows.append({"method": method, "case_id": c, "class": name,
                                  "dice": 2 * (p & t).sum() / max(p.sum() + t.sum(), 1),
                                  "pred_ml": p.sum() * vml, "true_ml": t.sum() * vml})
    sd = pd.DataFrame(srows)
    sd.round(4).to_csv(HERE / "data" / "seg_dice_test.csv", index=False)
    json.dump({"test_ids": test_ids, "n_trainval": len(trainval), "run": str(RUN.relative_to(MODELING)),
               "checkpoints": {ENS: "fold_k/<stage>/best.pt (k = 0..4)", ALL: "fold_all/<stage>/best.pt (= epoch 100)",
                               ENS_LAST: "fold_k/<stage>/ckpt_ep100.pt"}, "tau": args.tau,
               "seg_classes": args.seg_classes}, open(HERE / "data" / "run_info.json", "w"), indent=2)

    analyse(df, sd, rng)
    visuals(df, preds, segs, cases, vols, labels, test_ids)
    log("\nwritten: data/ tables/ figures/ visuals/ predictions/ report.md")


# ---------------------------------------------------------------- analysis

def analyse(df, sd, rng):
    cas = df[df.setting == "cascade"].copy()
    pp = cas.pivot_table(index=["method", "case_id"], columns="box", values="iou").reset_index()
    pp["mean"] = pp[list(BOXES)].mean(axis=1)
    pp = pp[["method", "case_id", *BOXES, "mean"]]
    pp.round(4).to_csv(HERE / "data" / "per_case_summary.csv", index=False)
    W = {m: pp.pivot(index="case_id", columns="method", values=m) for m in (*BOXES, "mean")}
    W = {m: w.assign(**{"fold models": w[FOLD_MODELS].mean(axis=1)}) for m, w in W.items()}
    shown = MAIN + ["fold models"]

    # T1 scores
    t1 = []
    for meth in shown:
        r = {"method": meth if meth != "fold models" else "fold models (mean of the 5 single models)"}
        for m in ("a40", "a20", "cecum", "mean"):
            x = W[m][meth].to_numpy()
            lo, hi = boot_ci(x, rng)
            r.update({f"{m}_iou": x.mean(), f"{m}_ci_lo": lo, f"{m}_ci_hi": hi, f"{m}_median": np.median(x)})
        if meth != "fold models":
            for b in BOXES:
                d = cas[(cas.method == meth) & (cas.box == b)]
                r.update({f"{b}_true_box_inside": d.box_coverage.mean(), f"{b}_cecum_inside": d.cecum_coverage.mean(),
                          f"{b}_centre_err_mm": d.center_err_mm.mean(), f"{b}_iou_ge_0.5_pct": 100 * (d.iou >= 0.5).mean()})
        t1.append(r)
    t1 = pd.DataFrame(t1)
    t1.round(4).to_csv(HERE / "tables" / "T1_test_scores.csv", index=False)
    log("T1  test IoU, mean over 22 patients [95% CI]")
    for r in t1.itertuples():
        log(f"  {r.method:44s} " + "  ".join(
            f"{m} {getattr(r, f'{m}_iou'):.3f} [{getattr(r, f'{m}_ci_lo'):.3f}-{getattr(r, f'{m}_ci_hi'):.3f}]"
            for m in ("a40", "a20", "cecum", "mean")))

    # T2 paired tests
    pairs = [(ENS, ALL, "primary"), (ENS, ENS_LAST, "best vs last epoch"), (ALL, ENS_LAST, "data (90 vs 5 x 72), same epoch rule"),
             (ENS, "fold models", "ensemble vs its members"), (ALL, "fold models", "90 vs 72 patients, single model"),
             (ENS, AVG, "vs reference"), (ALL, AVG, "vs reference")]
    t2 = []
    for a, b, why in pairs:
        for m in ("mean", "a40", "a20", "cecum"):
            d = (W[m][a] - W[m][b]).to_numpy()
            lo, hi = boot_ci(d, rng)
            t2.append({"a": a, "b": b, "question": why, "metric": f"{m} IoU", "delta_a_minus_b": d.mean(),
                       "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": wil(d),
                       "patients_a_better": int((d > BETTER).sum()), "patients_b_better": int((d < -BETTER).sum())})
    t2 = pd.DataFrame(t2)
    t2.round(5).to_csv(HERE / "tables" / "T2_paired_tests.csv", index=False)
    log("\nT2  paired comparisons on test (Wilcoxon signed-rank, 95% bootstrap CI)")
    for r in t2.itertuples():
        log(f"  {r.a:28s} - {r.b:28s} {r.metric:10s} {r.delta_a_minus_b:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  "
            f"p {fmt_p(r.wilcoxon_p)}  patients +{r.patients_a_better}/-{r.patients_b_better}")

    # T3 size factors, T4 axis errors
    t3, t4 = [], []
    for meth in MAIN:
        for b in BOXES:
            d = cas[(cas.method == meth) & (cas.box == b)]
            lr = np.log(d.vol_ratio)
            t3.append({"method": meth, "box": b, "vol_ratio_of_means": d.pred_vol_ml.mean() / d.gt_vol_ml.mean(),
                       "vol_ratio_geomean": np.exp(lr.mean()), "vol_ratio_median": d.vol_ratio.median(),
                       "vol_ratio_q25": d.vol_ratio.quantile(.25), "vol_ratio_q75": d.vol_ratio.quantile(.75),
                       "pct_over_125": 100 * (d.vol_ratio > 1.25).mean(), "pct_under_080": 100 * (d.vol_ratio < 0.8).mean(),
                       "oversize_p": wil(lr),
                       **{f"size_ratio_{ax}_geomean": np.exp(np.log(d[f"size_ratio_{ax}"]).mean()) for ax in AXES},
                       "precision": d.precision.mean(), "recall": d.box_coverage.mean(), "cecum_inside": d.cecum_coverage.mean()})
            t4.append({"method": meth, "box": b, "centre_err_mm": d.center_err_mm.mean(),
                       **{f"abs_shift_{ax}_mm": d[f"shift_{ax}_mm"].abs().mean() for ax in AXES},
                       **{f"signed_shift_{ax}_mm_median": d[f"shift_{ax}_mm"].median() for ax in AXES}})
    t3, t4 = pd.DataFrame(t3), pd.DataFrame(t4)
    t3.round(4).to_csv(HERE / "tables" / "T3_box_size_factors.csv", index=False)
    t4.round(2).to_csv(HERE / "tables" / "T4_axis_errors.csv", index=False)
    log("\nT3  box size factors on test (predicted / true; geometric means)")
    for r in t3.itertuples():
        log(f"  {r.method:28s} {r.box:6s} volume x{r.vol_ratio_geomean:.2f} (median x{r.vol_ratio_median:.2f})  "
            f"extent LR/HF/AP x{r.size_ratio_x_geomean:.2f}/x{r.size_ratio_y_geomean:.2f}/x{r.size_ratio_z_geomean:.2f}  "
            f"precision {r.precision:.2f}  recall {r.recall:.2f}  cecum inside {r.cecum_inside:.2f}")
    log("\nT4  mean |centre shift| per axis on test (mm)")
    for r in t4.itertuples():
        log(f"  {r.method:28s} {r.box:6s} LR {r.abs_shift_x_mm:5.1f}  HF {r.abs_shift_y_mm:5.1f}  AP {r.abs_shift_z_mm:5.1f}")

    # T5 cascade vs true parent
    t5 = (df[df.box != "a40"].groupby(["method", "box", "setting"]).iou.mean().unstack("setting").reset_index()
          .rename(columns={"true parent": "true_parent"}))
    t5 = t5[t5.method.isin([ENS, ALL, ENS_LAST])]
    t5["propagation_loss"] = t5.true_parent - t5.cascade
    t5.round(4).to_csv(HERE / "tables" / "T5_cascade_vs_true_parent.csv", index=False)
    log("\nT5  stage IoU from the true parent vs in the cascade (test)")
    for r in t5.itertuples():
        log(f"  {r.method:28s} {r.box:6s} true parent {r.true_parent:.3f}  cascade {r.cascade:.3f}  loss {r.propagation_loss:.3f}")

    # T6 fold models individually
    t6 = pp[pp.method.isin(FOLD_MODELS + [ENS, ALL])].groupby("method")[[*BOXES, "mean"]].mean().reset_index()
    t6.round(4).to_csv(HERE / "tables" / "T6_fold_models.csv", index=False)
    log("\nT6  each model alone on test (mean IoU)")
    for r in t6.itertuples():
        log(f"  {r.method:28s} a40 {r.a40:.3f}  a20 {r.a20:.3f}  cecum {r.cecum:.3f}  mean {r.mean:.3f}")

    # T7 seg Dice
    t7 = sd.groupby(["method", "class"]).dice.agg(["mean", "std", "median"]).reset_index()
    t7.round(4).to_csv(HERE / "tables" / "T7_seg_dice.csv", index=False)
    log("\nT7  a40 seg head 3D Dice on test")
    for r in t7.itertuples():
        log(f"  {r.method:28s} {r._2:16s} {r.mean:.3f} ± {r.std:.3f}")

    # T8 front-back extent per method incl. each fold model: ensembling the per-slice confidences
    # narrows the slice-voting run (edge slices where the models disagree fall below tau x max)
    t8 = (cas.groupby(["method", "box"])["size_ratio_z"].apply(lambda s: np.exp(np.log(s).mean()))
          .unstack("box")[list(BOXES)].reset_index())
    t8.round(4).to_csv(HERE / "tables" / "T8_front_back_extent.csv", index=False)
    log("\nT8  front-back extent, predicted / true (geometric mean): ensembling narrows the depth")
    for r in t8.itertuples():
        log(f"  {r.method:28s} a40 x{r.a40:.2f}  a20 x{r.a20:.2f}  cecum x{r.cecum:.2f}")

    figures(W, cas, df, t1, t2, t5, t6, sd, shown)
    report(t1, t2, t3, t4, t5, t6, t7, t8)


def figures(W, cas, df, t1, t2, t5, t6, sd, shown):
    titles = {"a40": "a40 box", "a20": "a20 box", "cecum": "cecum box", "mean": "mean of the 3 boxes"}
    xs = np.arange(len(shown))
    labels = [s if s != "fold models" else "single fold\nmodels (mean)" for s in shown]

    # F1 IoU per method with patients
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), facecolor=SURFACE, sharey=True)
    t1i = t1.set_index(t1.method.str.replace(" (mean of the 5 single models)", "", regex=False))
    for ax, m in zip(axes, ("a40", "a20", "cecum", "mean")):
        for i, meth in enumerate(shown):
            y = W[m][meth].to_numpy()
            ax.scatter(i + np.random.default_rng(i).uniform(-0.18, 0.18, len(y)), y, s=9, color=COLORS[meth], alpha=0.35)
            r = t1i.loc[meth]
            ax.errorbar(i, r[f"{m}_iou"], yerr=[[r[f"{m}_iou"] - r[f"{m}_ci_lo"]], [r[f"{m}_ci_hi"] - r[f"{m}_iou"]]],
                        fmt=MARKERS[meth], color=COLORS[meth], ms=8, capsize=4, lw=2, mec=INK, mew=0.6, zorder=3)
            ax.text(i + 0.3, r[f"{m}_iou"], f"{r[f'{m}_iou']:.3f}", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(xs, labels, rotation=35, ha="right", fontsize=8, color=INK)
        ax.set_title(titles[m], fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1)
        if m == "a40":
            ax.set_ylabel("3D IoU (test)", fontsize=8, color=MUTED)
        style(ax)
    fig.suptitle("Held-out test set (22 patients): marker = mean, bar = 95% CI, dots = patients", fontsize=10,
                 color=INK, x=0.01, ha="left")
    save(fig, "F1_test_iou.png")

    # F2 paired: ensemble vs all-90 per patient
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), facecolor=SURFACE)
    for ax, m in zip(axes, ("a40", "a20", "cecum", "mean")):
        a, b = W[m][ALL].to_numpy(), W[m][ENS].to_numpy()
        ax.scatter(a, b, s=22, color=COLORS[ENS], edgecolors=INK, linewidths=0.4)
        lim = (min(a.min(), b.min()) - 0.03, max(a.max(), b.max()) + 0.03)
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(lim), ax.set_ylim(lim)
        r = t2[(t2.a == ENS) & (t2.b == ALL) & (t2.metric == f"{m} IoU")].iloc[0]
        ax.set_title(f"{titles[m]}: ensemble - all-90 {r.delta_a_minus_b:+.3f}\n"
                     f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], p={fmt_p(r.wilcoxon_p)}, "
                     f"+{r.patients_a_better}/-{r.patients_b_better} patients", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("all-90 model IoU", fontsize=8, color=MUTED)
        ax.set_ylabel("5-fold ensemble IoU" if m == "a40" else "", fontsize=8, color=MUTED)
        ax.set_aspect("equal")
        style(ax, "both")
    fig.suptitle("Ensemble vs all-90 model, one dot per test patient (above the line = ensemble better)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, "F2_ensemble_vs_all90.png")

    # F3 forest of all paired comparisons (mean IoU)
    sub = t2[t2.metric == "mean IoU"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURFACE)
    for j, r in sub.iterrows():
        ax.errorbar(r.delta_a_minus_b, j, xerr=[[r.delta_a_minus_b - r.ci_lo], [r.ci_hi - r.delta_a_minus_b]],
                    fmt="o", color=COLORS.get(r.a, INK), ms=7, capsize=3, lw=2, mec=INK, mew=0.5)
        ax.text(r.ci_hi + 0.004, j, f"p={fmt_p(r.wilcoxon_p)}", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(sub)), [f"{r.a}  −  {r.b if r.b != 'fold models' else 'single fold models'}" for r in sub.itertuples()],
                  fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("difference in mean IoU of the 3 boxes (test, 95% CI)", fontsize=8, color=MUTED)
    ax.set_title("Paired comparisons on the test set", fontsize=10, color=INK, loc="left")
    style(ax, "x")
    save(fig, "F3_paired_comparisons.png")

    # F4 size factors per axis + volume
    cols = [("size_ratio_x", "left-right extent"), ("size_ratio_y", "head-foot extent"),
            ("size_ratio_z", "front-back extent"), ("vol_ratio", "volume")]
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), facecolor=SURFACE)
    mx = np.arange(len(MAIN))
    for i, b in enumerate(BOXES):
        for j, (c, lab) in enumerate(cols):
            ax = axes[i, j]
            data = [cas[(cas.method == m) & (cas.box == b)][c].to_numpy() for m in MAIN]
            bp = ax.boxplot(data, positions=mx, widths=0.6, patch_artist=True, showfliers=False,
                            medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
            for p, m in zip(bp["boxes"], MAIN):
                p.set(facecolor=COLORS[m], alpha=0.8, edgecolor=SURFACE)
            for k, dd in enumerate(data):
                ax.scatter(k + np.random.default_rng(k).uniform(-0.15, 0.15, len(dd)), dd, s=6, color=INK, alpha=0.4, zorder=3)
            ax.set_yscale("log")
            lim = (0.5, 2.0) if j < 3 else (0.25, 4.0)
            ax.set_ylim(*lim)
            for k, dd in enumerate(data):
                ax.text(k, lim[1] * 0.97, f"x{np.exp(np.log(dd).mean()):.2f}", ha="center", va="top", fontsize=7.5, color=INK)
            ax.axhline(1, color=INK, lw=1, ls=":")
            ticks = [0.5, 0.7, 1, 1.4, 2] if j < 3 else [0.25, 0.5, 1, 2, 4]
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.set_xticks(mx, MAIN if i == 2 else [""] * len(MAIN), rotation=35, ha="right", fontsize=8, color=INK)
            ax.set_title(f"{b} box: {lab}", fontsize=9.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("predicted / true (log scale)", fontsize=8, color=MUTED)
            style(ax)
    fig.suptitle("Box size factors on test (label = geometric mean; > 1 = predicted box too big)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    save(fig, "F4_size_factors.png")

    # F5 signed centre shift per axis
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), facecolor=SURFACE, sharey="row")
    for i, b in enumerate(BOXES):
        for j, a in enumerate(AXES):
            ax = axes[i, j]
            data = [cas[(cas.method == m) & (cas.box == b)][f"shift_{a}_mm"].to_numpy() for m in MAIN]
            bp = ax.boxplot(data, positions=mx, widths=0.6, patch_artist=True, showfliers=False,
                            medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
            for p, m in zip(bp["boxes"], MAIN):
                p.set(facecolor=COLORS[m], alpha=0.8, edgecolor=SURFACE)
            for k, dd in enumerate(data):
                ax.scatter(k + np.random.default_rng(k).uniform(-0.15, 0.15, len(dd)), dd, s=6, color=INK, alpha=0.4, zorder=3)
            ax.axhline(0, color=INK, lw=1, ls=":")
            ax.set_xticks(mx, MAIN if i == 2 else [""] * len(MAIN), rotation=35, ha="right", fontsize=8, color=INK)
            ax.set_title(f"{b} box: {AXIS_LABEL[a]} centre shift" + (" (+ = toward head)" if a == "y" else ""),
                         fontsize=9.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("predicted - true centre (mm)", fontsize=8, color=MUTED)
            style(ax)
    fig.suptitle("Where the boxes miss on test", fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, "F5_centre_shift_per_axis.png")

    # F6 single fold models vs ensemble vs all-90
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
    order = FOLD_MODELS + [ENS, ALL]
    t6i = t6.set_index("method")
    w = 0.2
    for k, b in enumerate(("a40", "a20", "cecum", "mean")):
        for i, m in enumerate(order):
            col = COLORS["fold models"] if m in FOLD_MODELS else COLORS[m]
            ax.bar(k + (i - 3) * w * 0.55, t6i.loc[m, b], w * 0.5, color=col, edgecolor=SURFACE)
        ax.text(k, t6i[b].max() + 0.015, f"ens {t6i.loc[ENS, b]:.3f} | all-90 {t6i.loc[ALL, b]:.3f}\n"
                f"folds {t6i.loc[FOLD_MODELS, b].min():.3f}-{t6i.loc[FOLD_MODELS, b].max():.3f}",
                ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(4), ["a40", "a20", "cecum", "mean of 3"], fontsize=9, color=INK)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("mean test IoU", fontsize=8, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["fold models"], label="fold 0..4 model alone"),
               plt.Rectangle((0, 0), 1, 1, color=COLORS[ENS], label=ENS),
               plt.Rectangle((0, 0), 1, 1, color=COLORS[ALL], label=ALL)]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper right", ncol=3)
    ax.set_title("Each single model vs the ensemble vs the all-90 model (test)", fontsize=10, color=INK, loc="left")
    style(ax)
    save(fig, "F6_single_vs_ensemble.png")

    # F7 cascade vs true parent + seg Dice
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), facecolor=SURFACE)
    ax = axes[0]
    w = 0.25
    for i, m in enumerate((ENS, ALL, ENS_LAST)):
        for k, b in enumerate(("a20", "cecum")):
            r = t5[(t5.method == m) & (t5.box == b)].iloc[0]
            x = k + (i - 1) * w
            ax.bar(x - w * 0.22, r.true_parent, w * 0.42, color=COLORS[m], alpha=0.4, edgecolor=SURFACE)
            ax.bar(x + w * 0.22, r.cascade, w * 0.42, color=COLORS[m], edgecolor=SURFACE)
            ax.text(x, r.true_parent + 0.01, f"{r.true_parent:.2f}/{r.cascade:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks([0, 1], ["a20 box", "cecum box"], fontsize=9, color=INK)
    ax.set_ylim(0, 0.85)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[m], label=m) for m in (ENS, ALL, ENS_LAST)],
              fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("Faint = from the true parent, solid = in the cascade (test)", fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax = axes[1]
    classes = [n for _, n in SEG_CLASSES]
    for i, m in enumerate((ENS, ALL)):
        for k, c in enumerate(classes):
            d = sd[(sd.method == m) & (sd["class"] == c)].dice.to_numpy()
            x = k + (i - 0.5) * 0.3
            ax.scatter(x + np.random.default_rng(k).uniform(-0.06, 0.06, len(d)), d, s=9, color=COLORS[m], alpha=0.5)
            ax.errorbar(x, d.mean(), yerr=d.std(), fmt=MARKERS[m], color=INK, mfc=COLORS[m], ms=7, capsize=3)
            ax.text(x + 0.08, d.mean(), f"{d.mean():.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(3), classes, fontsize=9, color=INK)
    ax.set_ylim(0, 1)
    ax.set_ylabel("3D Dice", fontsize=8, color=MUTED)
    ax.legend(handles=[plt.Line2D([], [], marker=MARKERS[m], ls="", mfc=COLORS[m], mec=INK, label=m) for m in (ENS, ALL)],
              fontsize=8, frameon=False, loc="lower right")
    ax.set_title("a40 seg head on test (dots = patients, marker = mean ± SD)", fontsize=9.5, color=INK, loc="left")
    style(ax)
    save(fig, "F7_propagation_and_seg.png")


# ---------------------------------------------------------------- visuals

def zoom(ax, case, sp, h, v, ext, margin_mm=30):
    """Show the true a40 box + margin, clipped to the image."""
    ax.set_xlim(max(case.a40_lo[h] * sp[h] - margin_mm, ext[0]), min(case.a40_hi[h] * sp[h] + margin_mm, ext[1]))
    ax.set_ylim(max(case.a40_lo[v] * sp[v] - margin_mm, ext[2]), min(case.a40_hi[v] * sp[v] + margin_mm, ext[3]))


def visuals(df, preds, segs, cases, vols, labels, test_ids):
    """Per patient: 2 rows (boxes / seg) x 3 views through the true cecum box centre, in mm."""
    cas = df[df.setting == "cascade"]
    piv = cas.pivot_table(index=["method", "case_id"], columns="box", values="iou")
    for c in test_ids:
        case = cases.loc[c]
        img = np.asarray(nib.load(DATA / case.image).dataobj, np.float32)
        lab, sp = labels[c], np.array(case.sp, float)
        ctr = ((case.cecum_lo + case.cecum_hi) / 2).astype(int)
        X, Y, Z = img.shape
        # view: (name, 2D image (rows = vertical axis), horizontal axis, vertical axis, slicer)
        views = [("coronal", lambda a: a[:, :, ctr[2]].T, 0, 1),
                 ("sagittal", lambda a: a[ctr[0], :, :], 2, 1),
                 ("axial", lambda a: a[:, ctr[1], :].T, 0, 2)]
        fig, axes = plt.subplots(2, 3, figsize=(17, 11), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [X * sp[0], Z * sp[2], X * sp[0]]})
        for j, (vname, cut, h, v) in enumerate(views):
            ext = [-0.5 * sp[h], (img.shape[h] - 0.5) * sp[h], -0.5 * sp[v], (img.shape[v] - 0.5) * sp[v]]
            for i in range(2):
                ax = axes[i, j]
                ax.imshow(cut(img), cmap="gray", origin="lower", extent=ext, vmin=-1.5, vmax=2.5, aspect="equal",
                          interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
            ax = axes[0, j]
            ax.contour(cut(lab == 5), levels=[0.5], colors=["#ffffff"], linewidths=0.8, extent=ext, origin="lower")
            for b in BOXES:
                for meth, ls, lw in (("truth", "-", 2.2), (ENS, (0, (5, 2)), 1.8), (ALL, ":", 1.8)):
                    lo, hi = (case[f"{b}_lo"], case[f"{b}_hi"]) if meth == "truth" else preds[meth][b][c]
                    ax.add_patch(plt.Rectangle(((lo[h] - 0.5) * sp[h], (lo[v] - 0.5) * sp[v]), (hi[h] - lo[h]) * sp[h],
                                               (hi[v] - lo[v]) * sp[v], fill=False, ec=BOX_COLORS[b], ls=ls, lw=lw))
            for i in range(2):
                zoom(axes[i, j], case, sp, h, v, ext)
            ax.set_title(f"{vname}: boxes", fontsize=9, color=INK, loc="left")
            ax = axes[1, j]
            s = segs[(ENS, c)]
            over = np.zeros((*cut(s).shape, 4))
            for labv, col in SEG_COLORS.items():
                over[cut(s) == labv] = (*matplotlib.colors.to_rgb(col), 0.45)
                ax.contour(cut(lab == labv), levels=[0.5], colors=[col], linewidths=1.0, extent=ext, origin="lower")
            ax.imshow(over, origin="lower", extent=ext, aspect="equal", interpolation="nearest")
            ax.set_title(f"{vname}: seg head", fontsize=9, color=INK, loc="left")
        handles_ls = [plt.Line2D([], [], color=INK, lw=2, label="true box"),
                      plt.Line2D([], [], color=INK, lw=1.8, ls=(0, (5, 2)), label="5-fold ensemble"),
                      plt.Line2D([], [], color=INK, lw=1.8, ls=":", label="all-90 model")]
        hdr = "  |  ".join(f"{m}: " + " ".join(f"{b} {piv.loc[(m, c), b]:.2f}" for b in BOXES) for m in (ENS, ALL))
        handles = ([plt.Line2D([], [], color=BOX_COLORS[b], lw=2, label=f"{b} box") for b in BOXES]
                   + handles_ls + [plt.Line2D([], [], color=SEG_COLORS[k], lw=4, alpha=0.6, label=n) for k, n in SEG_CLASSES])
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(f"Test case {c} — IoU {hdr}\nslices through the true cecum box centre; coronal: patient right on "
                     "the left, head up; sagittal: front on the left; axial: front at the bottom\n"
                     "bottom row: seg head of the ensemble (filled) vs the labels (outlines); white outline = cecum",
                     fontsize=10, color=INK, x=0.01, ha="left")
        save(fig, f"case_{c:03d}.png", "visuals", dpi=110)
    log(f"visuals: {len(test_ids)} patients")

    # summary figure: worst / typical / best by ensemble mean IoU, coronal + sagittal
    m = piv.loc[ENS].mean(axis=1).sort_values()
    picks = [("worst", m.index[0]), ("typical", m.index[len(m) // 2]), ("best", m.index[-1])]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), facecolor=SURFACE)
    for j, (tag, c) in enumerate(picks):
        case = cases.loc[c]
        img = np.asarray(nib.load(DATA / case.image).dataobj, np.float32)
        sp = np.array(case.sp, float)
        ctr = ((case.cecum_lo + case.cecum_hi) / 2).astype(int)
        for i, (cut, h, v, vn) in enumerate(((lambda a: a[:, :, ctr[2]].T, 0, 1, "coronal"),
                                              (lambda a: a[ctr[0], :, :], 2, 1, "sagittal"))):
            ax = axes[i, j]
            ext = [-0.5 * sp[h], (img.shape[h] - 0.5) * sp[h], -0.5 * sp[v], (img.shape[v] - 0.5) * sp[v]]
            ax.imshow(cut(img), cmap="gray", origin="lower", extent=ext, vmin=-1.5, vmax=2.5, aspect="equal")
            ax.contour(cut(labels[c] == 5), levels=[0.5], colors=["#ffffff"], linewidths=0.8, extent=ext, origin="lower")
            for b in BOXES:
                for meth, ls, lw in (("truth", "-", 2.2), (ENS, (0, (5, 2)), 1.8)):
                    lo, hi = (case[f"{b}_lo"], case[f"{b}_hi"]) if meth == "truth" else preds[meth][b][c]
                    ax.add_patch(plt.Rectangle(((lo[h] - 0.5) * sp[h], (lo[v] - 0.5) * sp[v]), (hi[h] - lo[h]) * sp[h],
                                               (hi[v] - lo[v]) * sp[v], fill=False, ec=BOX_COLORS[b], ls=ls, lw=lw))
            zoom(ax, case, sp, h, v, ext)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{tag}: case {c}, {vn} — " + " ".join(f"{b} {piv.loc[(ENS, c), b]:.2f}" for b in BOXES),
                         fontsize=9.5, color=INK, loc="left")
    fig.legend(handles=[plt.Line2D([], [], color=BOX_COLORS[b], lw=2, label=f"{b} box") for b in BOXES]
               + [plt.Line2D([], [], color=INK, lw=2, label="true (solid)"),
                  plt.Line2D([], [], color=INK, lw=1.8, ls=(0, (5, 2)), label="5-fold ensemble (dashed)")],
               loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Test examples (5-fold ensemble): worst / typical / best patient by mean IoU; white = cecum",
                 fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, "F8_test_examples.png")


# ---------------------------------------------------------------- report

def report(t1, t2, t3, t4, t5, t6, t7, t8):
    def ci(r, m):
        return f"{r[f'{m}_iou']:.3f} ({r[f'{m}_ci_lo']:.3f}–{r[f'{m}_ci_hi']:.3f})"

    L = ["# Held-out test results: locked v1 + stage seg heads (a40: SI + cecum + asc; a20: cecum + SI; cecum: cecum + asc)", "",
         "22 test patients, never used for training, model selection or epoch selection. 2D UNet sequential "
         "cascade, `--crop full`, fully chained (each stage inside the box predicted by the previous one).", "",
         "## Methods compared", "",
         f"- **{ENS}** (primary): the 5 cross-validation models of each stage, raw outputs averaged; each fold's "
         "checkpoint = its best validation epoch.",
         f"- **{ALL}**: one model per stage trained on all 90 train/val patients with the same regime "
         "(100 epochs, AdamW, cosine, EMA); no validation set, so the last epoch is used.",
         f"- **{ENS_LAST}**: the same 5 models at epoch 100 — same checkpoint rule as the all-90 model, "
         "so ensemble-vs-all-90 differences here are due to ensembling / data, not epoch selection.",
         "- **single fold models**: each cross-validation model alone (mean of the 5 reported).",
         f"- **{AVG}**: median body-relative box of the 90 train/val patients (reference).", "",
         "Statistics: per-patient paired differences (n = 22), 95 % bootstrap CI (10 000 resamples), "
         "two-sided Wilcoxon signed-rank test. Ensemble vs all-90 was the pre-specified comparison; "
         "the others are descriptive and not corrected for multiplicity.", "",
         "## IoU on the test set (mean, 95 % CI)", "",
         "| Method | a40 | a20 | cecum | mean of 3 |", "|---|---|---|---|---|"]
    for _, r in t1.iterrows():
        L.append(f"| {r.method} | {ci(r, 'a40')} | {ci(r, 'a20')} | {ci(r, 'cecum')} | **{ci(r, 'mean')}** |")
    L += ["", "Coverage, cecum inside, centre error and % IoU ≥ 0.5 per box: `tables/T1_test_scores.csv`.", "",
          "## Paired comparisons (mean IoU of the 3 boxes)", "",
          "| A − B | question | Δ (95 % CI) | p | patients A / B better |", "|---|---|---|---|---|"]
    for r in t2[t2.metric == "mean IoU"].itertuples():
        b = "single fold models" if r.b == "fold models" else r.b
        L.append(f"| {r.a} − {b} | {r.question} | {r.delta_a_minus_b:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}) | "
                 f"{fmt_p(r.wilcoxon_p)} | {r.patients_a_better} / {r.patients_b_better} |")
    L += ["", "Per box: `tables/T2_paired_tests.csv`.", "", "## Each model alone", "",
          "| Model | a40 | a20 | cecum | mean |", "|---|---|---|---|---|"]
    for r in t6.itertuples():
        L.append(f"| {r.method} | {r.a40:.3f} | {r.a20:.3f} | {r.cecum:.3f} | {r.mean:.3f} |")
    L += ["", "## Box size factors (predicted / true, geometric mean)", "",
          "| Method | Box | volume | median [IQR] | LR / HF / AP extent | precision | recall | cecum inside |",
          "|---|---|---|---|---|---|---|---|"]
    for r in t3.itertuples():
        L.append(f"| {r.method} | {r.box} | ×{r.vol_ratio_geomean:.2f} | ×{r.vol_ratio_median:.2f} "
                 f"[{r.vol_ratio_q25:.2f}–{r.vol_ratio_q75:.2f}] | ×{r.size_ratio_x_geomean:.2f} / "
                 f"×{r.size_ratio_y_geomean:.2f} / ×{r.size_ratio_z_geomean:.2f} | {r.precision:.2f} | {r.recall:.2f} | "
                 f"{r.cecum_inside:.2f} |")
    L += ["", "## Centre error per axis (mean |shift|, mm)", "", "| Method | Box | left-right | head-foot | front-back |",
          "|---|---|---|---|---|"]
    for r in t4.itertuples():
        L.append(f"| {r.method} | {r.box} | {r.abs_shift_x_mm:.1f} | {r.abs_shift_y_mm:.1f} | {r.abs_shift_z_mm:.1f} |")
    L += ["", "## Error propagation (stage IoU from the true parent vs in the cascade)", "",
          "| Method | Box | true parent | cascade | loss |", "|---|---|---|---|---|"]
    for r in t5.itertuples():
        L.append(f"| {r.method} | {r.box} | {r.true_parent:.3f} | {r.cascade:.3f} | {r.propagation_loss:.3f} |")
    L += ["", "## Note: ensembling narrows the front-back extent", "",
          "Each single model makes the a40 box slightly too deep (front-back), as in cross-validation, but the "
          "5-fold ensemble makes it too shallow. The ensemble averages the per-slice outputs before slice voting; "
          "on the edge slices where the 5 models disagree the averaged confidence falls below tau x max, so fewer "
          "slices are kept. The effect is stronger for the epoch-100 checkpoints. This was found on the test set and "
          "is reported, not corrected (any other ensembling rule would have to be chosen without the test set).", "",
          "| Method | a40 | a20 | cecum |", "|---|---|---|---|"]
    for r in t8.itertuples():
        L.append(f"| {r.method} | ×{r.a40:.2f} | ×{r.a20:.2f} | ×{r.cecum:.2f} |")
    L += ["", "## a40 seg head, 3D Dice on test", "", "| Method | Class | mean ± SD |", "|---|---|---|"]
    for r in t7.itertuples():
        L.append(f"| {r.method} | {r._2} | {r.mean:.3f} ± {r.std:.3f} |")
    L += ["", "## Files", "",
          "| Path | Content |", "|---|---|",
          "| `data/per_case_metrics.csv` | every method × patient × box × setting (cascade / true parent): predicted and true "
          "boxes, IoU, coverage, precision, centre error, per-axis size ratio, signed shift, wall errors, volumes |",
          "| `data/per_case_summary.csv` | IoU per box and mean, per method and patient |",
          "| `data/seg_dice_test.csv` | seg head Dice and volumes per patient and class |",
          "| `data/run_info.json` | test ids, checkpoints used |",
          "| `tables/T1..T7` | the tables above in full |",
          "| `figures/F1..F8` | test IoU, ensemble vs all-90 per patient, paired comparisons, size factors, centre "
          "shifts, single vs ensemble, propagation + seg Dice, worst / typical / best examples |",
          "| `visuals/case_NNN.png` | every test patient: coronal / sagittal / axial, boxes and seg head |",
          "| `predictions/<method>/` | predicted box masks (1 a40, 2 a20, 3 cecum) and seg masks (GI labels) as NIfTI |", "",
          "Regenerate: `python evaluate_test.py` (GPU, a few minutes; needs `unet2d_sequential/ctx1_100ep_full_a40seg/"
          "fold_0..4` and `fold_all`)."]
    (HERE / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
