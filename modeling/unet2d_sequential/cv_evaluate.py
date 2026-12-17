'''public 5-fold CV result of the final cascade, from the out-of-fold boxes written by train.py.

Input   <run>/fold_k/val_boxes.csv (k = 0..4), default run ctx1_100ep_full_a40seg_stageseg (run_final_cv.sh).
Output  printed table + <run>/cv_summary.csv: per box (a40, a20, cecum) and mean of the three boxes,
        mean IoU with a 95 % patient bootstrap CI (10 000 resamples, seed 0), and the mean of each fold.

Example
  python cv_evaluate.py
'''
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BOXES = ("a40", "a20", "cecum")


def boot_ci(v, n=10_000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    return np.percentile(v[rng.integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=HERE / "ctx1_100ep_full_a40seg_stageseg")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(a.run / f"fold_{k}" / "val_boxes.csv").assign(fold=k) for k in range(5)])
    iou = d.pivot_table(index=["fold", "case_id"], columns="box", values="iou")[list(BOXES)]
    iou["mean"] = iou.mean(axis=1)
    assert len(iou) == 90 and iou.index.get_level_values("case_id").is_unique, "expected 90 out-of-fold patients"
    rows = []
    for col in (*BOXES, "mean"):
        lo, hi = boot_ci(iou[col])
        fm = iou[col].groupby(level="fold").mean()
        rows.append({"box": col, "n": len(iou), "iou": iou[col].mean(), "ci_lo": lo, "ci_hi": hi,
                     **{f"fold_{k}": v for k, v in fm.items()}})
    S = pd.DataFrame(rows).round(4)
    S.to_csv(a.run / "cv_summary.csv", index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
