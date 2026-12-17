"""
step2_make_splits.py - patient-level data split for modeling: one held-out test
set (22 cases) + 5-fold cross-validation on the remaining 90 (18 validation
cases per fold, 72 training).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
MODELING = HERE.parent
DATA = MODELING.parent / "data_and_preprocessing"

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
STRATA_COLORS = {"fine | small": "#86b6ef", "fine | medium": "#2a78d6", "fine | large": "#184f95",
                 "coarse | small": "#f2a887", "coarse | medium": "#eb6834", "coarse | large": "#a8401b"}


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


def load_cases() -> pd.DataFrame:
    boxes = pd.read_csv(MODELING / "box_engineering" / "boxes.csv")
    s7 = pd.read_csv(DATA / "preprocessed_data_after_norm" / "step7_manifest.csv")
    s0 = pd.read_csv(DATA / "preprocessed_data" / "step0_index.csv")[["case_id", "vox_c4"]]
    df = boxes[["case_id", "case", "a20_vol_ml", "a40_vol_ml", "ic_rel_body_x", "ic_rel_body_y", "ic_rel_body_z"]]
    df = df.merge(s7[["case_id", "spacing_in"]], on="case_id").merge(s0, on="case_id")
    sx = df.spacing_in.str.split("x").str[0].astype(float)
    df["spacing_group"] = np.where(sx > 1.3, "coarse", "fine")
    df["appendix"] = df.vox_c4 > 0
    df["size_tertile"] = pd.qcut(df.a20_vol_ml, 3, labels=["small", "medium", "large"]).astype(str)
    return df.drop(columns=["spacing_in", "vox_c4"]).sort_values("case_id").reset_index(drop=True)


def balance_figure(df: pd.DataFrame, out: Path):
    order = ["test"] + [f"fold {k}" for k in range(5)]
    df = df.assign(group=np.where(df.split == "test", "test", "fold " + df.fold.astype("Int64").astype(str)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), facecolor=SURFACE)
    bottom = np.zeros(len(order))
    palette = STRATA_COLORS if df.stratum.isin(STRATA_COLORS).all() else dict(zip(sorted(df.stratum.unique()),
              ["#2a78d6", "#86b6ef", "#eb6834", "#f2a887"]))
    for s, col in palette.items():
        n = np.array([((df.group == g) & (df.stratum == s)).sum() for g in order])
        axes[0].bar(order, n, bottom=bottom, color=col, edgecolor=SURFACE, linewidth=2, label=s, width=0.65)
        bottom += n
    axes[0].set_title("Cases per split by stratum", fontsize=10, color=INK, loc="left")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[0].set_ylabel("cases", fontsize=8, color=MUTED)
    rng = np.random.default_rng(0)
    for ax, col, title in ((axes[1], "a20_vol_ml", "a20 box volume (mL)"), (axes[2], "ic_rel_body_z", "interface-centre depth (0 = front)")):
        for k, g in enumerate(order):
            v = df.loc[df.group == g, col]
            ax.scatter(k + (rng.random(len(v)) - 0.5) * 0.35, v, s=12, c="#2a78d6" if g != "test" else "#eb6834",
                       linewidths=0, alpha=0.8)
            ax.scatter([k], [v.median()], s=200, marker="_", c=INK, linewidths=2)
        ax.set_xticks(range(len(order)), order, fontsize=8, color=INK)
        ax.set_title(title + " per split (dash = median)", fontsize=10, color=INK, loc="left")
    for ax in axes:
        ax.tick_params(labelsize=7, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    fig.savefig(out / "split_balance.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-test", type=int, default=22)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strata", choices=["spacing_size", "spacing_appendix"], default="spacing_size")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    (args.out / "analysis").mkdir(parents=True, exist_ok=True)
    log = Log(args.out / "analysis" / "split_log.txt")

    df = load_cases()
    df["stratum"] = df.spacing_group + " | " + (df.size_tertile if args.strata == "spacing_size"
                                                else np.where(df.appendix, "appendix", "no appendix"))
    log(f"step2_make_splits  cases={len(df)}  test={args.n_test}  folds={args.n_folds}  seed={args.seed}")
    log(f"strata: {df.stratum.value_counts().to_dict()}")

    cv_ids, test_ids = train_test_split(df.case_id, test_size=args.n_test, stratify=df.stratum,
                                        random_state=args.seed)
    df["split"] = np.where(df.case_id.isin(test_ids), "test", "cv")
    df["fold"] = pd.array([pd.NA] * len(df), dtype="Int64")
    cv = df[df.split == "cv"].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    folds = []
    for k, (tr, va) in enumerate(skf.split(cv.case_id, cv.stratum)):
        df.loc[df.case_id.isin(cv.case_id.iloc[va]), "fold"] = k
        folds.append({"fold": k, "train": sorted(cv.case_id.iloc[tr].tolist()), "val": sorted(cv.case_id.iloc[va].tolist())})

    # checks
    test_set = set(test_ids)
    vals = [set(f["val"]) for f in folds]
    assert len(test_set) == args.n_test
    assert all(not (v & test_set) for v in vals) and all(not (set(f["train"]) & test_set) for f in folds)
    assert set().union(*vals) == set(cv.case_id) and sum(len(v) for v in vals) == len(cv)
    assert all(not (set(f["train"]) & set(f["val"])) for f in folds)

    splits = {"seed": args.seed, "stratified_by": ["spacing_group", "a20_volume_tertile"] if args.strata == "spacing_size"
              else ["spacing_group", "appendix_present"],
              "note": "case_id = patient; test is held out, never used for model selection",
              "test": sorted(int(i) for i in test_ids),
              "folds": [{"fold": f["fold"], "train": [int(i) for i in f["train"]], "val": [int(i) for i in f["val"]]}
                        for f in folds]}
    with open(args.out / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)
    df.to_csv(args.out / "split_assignment.csv", index=False)

    log()
    log("== checks: test disjoint from all folds, val sets partition the CV cases, train/val disjoint -> passed")
    log("== sizes")
    log(f"  test {len(test_set)}")
    for f in folds:
        log(f"  fold {f['fold']}: train {len(f['train'])}  val {len(f['val'])}")
    log("== balance")
    rows = []
    groups = [("test", df[df.split == "test"])] + [(f"fold {k}", df[df.fold == k]) for k in range(args.n_folds)]
    for name, g in groups:
        r = {"split": name, "n": len(g), "coarse": int((g.spacing_group == "coarse").sum()),
             "appendix": int(g.appendix.sum()), **{t: int((g.size_tertile == t).sum()) for t in ("small", "medium", "large")},
             "a20_vol_median": g.a20_vol_ml.median(), "a40_vol_median": g.a40_vol_ml.median(),
             "ic_x_median": g.ic_rel_body_x.median(), "ic_y_median": g.ic_rel_body_y.median(),
             "ic_z_median": g.ic_rel_body_z.median()}
        rows.append(r)
        log(f"  {name:<7} n={len(g):>2}  coarse {r['coarse']:>2}  appendix {r['appendix']:>2}  "
            f"small/med/large {r['small']}/{r['medium']}/{r['large']}"
            + f"  | a20 {r['a20_vol_median']:.0f} mL  a40 {r['a40_vol_median']:.0f} mL  "
              f"ic depth {r['ic_z_median']:.2f}")
    pd.DataFrame(rows).round(3).to_csv(args.out / "analysis" / "split_balance.csv", index=False)
    balance_figure(df, args.out / "analysis")
    log(f"  test cases: {splits['test']}")
    log(f"wrote {args.out / 'splits.json'}, split_assignment.csv, analysis/")


if __name__ == "__main__":
    main()
