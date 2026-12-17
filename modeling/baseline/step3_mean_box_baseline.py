"""
"average box" baseline: every patient gets the same
box, placed relative to their own body. Any learned model has to beat this.

"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MODELING = HERE.parent
sys.path.insert(0, str(MODELING / "common"))
from metrics import BOXES, fit_average_box, load_cases, metrics, predict_average_box, summarize
import plots

VARIANTS = ("rel_scaled", "rel_center_mm")
PRIMARY = "rel_scaled"
METHOD = "average box"


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    an = args.out / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    for old in an.glob("*.png"):
        old.unlink()
    log = Log(an / "baseline_log.txt")

    cases = load_cases()
    splits = json.load(open(MODELING / "splits" / "splits.json"))
    jobs = [("cv", f["fold"], f["train"], f["val"]) for f in splits["folds"]]
    jobs.append(("test", -1, sorted(set().union(*[set(f["val"]) for f in splits["folds"]])), splits["test"]))
    log(f"step3_mean_box_baseline  cases={len(cases)}  folds={len(splits['folds'])}  test={len(splits['test'])}")

    rows, preds = [], {}
    for split, fold, train, evals in jobs:
        assert not set(train) & set(evals)
        model = fit_average_box(cases, train)
        for v in VARIANTS:
            for cid in evals:
                for b in BOXES:
                    lo, hi = predict_average_box(cases.loc[cid], model[b], v)
                    if split == "test" and v == PRIMARY:
                        preds[(cid, b)] = (lo, hi)
                    rows.append({"split": split, "fold": fold, "case_id": cid, "variant": v, "box": b,
                                 **metrics(cases.loc[cid], b, lo, hi)})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(args.out / "per_case_metrics.csv", index=False)
    sm = summarize(df, ("variant", "box"))
    sm.drop(columns="n_folds").round(4).to_csv(args.out / "summary.csv", index=False)

    log()
    log("CV = mean ± SD over the 5 fold means; test = mean over the 22 held-out cases")
    for v in VARIANTS:
        log(f"== {v}" + ("  (primary)" if v == PRIMARY else ""))
        log(f"  {'box':<6} {'IoU CV':>15} {'test':>6} {'box cov CV':>15} {'test':>6} {'cecum cov CV':>15} {'test':>6} "
            f"{'centre mm CV':>14} {'test':>6} {'ic hit CV':>12} {'test':>6}")
        for r in sm[sm.variant == v].itertuples():
            log(f"  {r.box:<6} {r.cv_iou_mean:6.3f} ± {r.cv_iou_sd:5.3f} {r.test_iou_mean:6.3f} "
                f"{r.cv_box_coverage_mean:6.3f} ± {r.cv_box_coverage_sd:5.3f} {r.test_box_coverage_mean:6.3f} "
                f"{r.cv_cecum_coverage_mean:6.3f} ± {r.cv_cecum_coverage_sd:5.3f} {r.test_cecum_coverage_mean:6.3f} "
                f"{r.cv_center_err_mm_mean:6.1f} ± {r.cv_center_err_mm_sd:4.1f} {r.test_center_err_mm_mean:6.1f} "
                f"{r.cv_ic_hit_mean * 100:5.0f}% ± {r.cv_ic_hit_sd * 100:3.0f} {r.test_ic_hit_mean * 100:5.0f}%")
        log("  median per-axis centre error, CV (left-right / head-foot / front-back, mm):")
        for b in BOXES:
            d = df[(df.variant == v) & (df.box == b) & (df.split == "cv")]
            log(f"    {b:<6} {d.err_x_mm.median():5.1f} / {d.err_y_mm.median():5.1f} / {d.err_z_mm.median():5.1f}")
    d = df[(df.variant == PRIMARY) & (df.split == "cv")]
    log("== share of CV validation cases (primary): IoU >= 0.5 | cecum >= 90% inside")
    for b in BOXES:
        g = d[d.box == b]
        log(f"  {b:<6} {(g.iou >= 0.5).mean() * 100:5.1f}%  |  {(g.cecum_coverage >= 0.9).mean() * 100:5.1f}%")

    p = df[df.variant == PRIMARY].assign(method=METHOD)
    plots.summary_figure(p, [METHOD], an, "Average-box baseline: the same box for every patient, placed relative "
                                          "to the body. A learned model must beat these numbers.")
    plots.miss_figure(p, [METHOD], an)
    plots.distribution_figure(p, [METHOD], an)
    plots.example_figure(p, cases, preds, METHOD, "test", an)
    log(f"wrote per_case_metrics.csv, summary.csv, analysis/ in {args.out}")


if __name__ == "__main__":
    main()
