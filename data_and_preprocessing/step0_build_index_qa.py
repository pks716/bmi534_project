'''
Per case it records
  * resolved image/label file (each "N_data.nii" in the raw data is a FOLDER)
  * shape, spacing, orientation, dtype, image/label affine + shape agreement
  * intensity percentiles (whole volume and >0 voxels)
  * voxel count per label class, unexpected label values, non-integer labels
  * whether Data/ and Data_nii/ hold byte-identical files (md5)
  * slice coverage of the label (fraction of slices with any label)

Dependencies:  nibabel numpy pandas  (see requirements.txt)

Example
  python step0_build_index_qa.py
  python step0_build_index_qa.py --raw ../ComprehensiveDataset_Crohns_IBD --out preprocessed_data
'''
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE.parent / "ComprehensiveDataset_Crohns_IBD"
DEFAULT_OUT = HERE / "preprocessed_data"
CLASS_NAMES = {0: "background", 1: "stomach", 2: "duodenum", 3: "small_intestine",
               4: "appendix", 5: "cecum", 6: "ascending_colon", 7: "transverse_colon",
               8: "descending_colon", 9: "sigmoid_colon", 10: "rectum"}
EXPECTED_CLASSES = list(CLASS_NAMES)
PCTS = [0.5, 1, 50, 99, 99.5]


def md5(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def resolve(entry: Path, flags: list | None = None) -> Path | None:
    """Raw entries like 'N_data.nii' are folders containing the real file.

    If a folder holds several copies (e.g. both .nii and .nii.gz), they must
    contain identical voxels + affine; the uncompressed one is used and the
    case is flagged. Differing copies -> None (case needs manual review).
    """
    if entry.is_file():
        return entry
    if not entry.is_dir():
        return None
    files = sorted((p for p in entry.iterdir() if p.is_file() and ".nii" in p.name),
                   key=lambda p: p.name.endswith(".gz"))
    if len(files) <= 1:
        return files[0] if files else None
    ref = nib.load(files[0])
    same = all(np.allclose(ref.affine, nib.load(p).affine, atol=1e-3)
               and np.array_equal(np.asarray(ref.dataobj), np.asarray(nib.load(p).dataobj))
               for p in files[1:])
    if flags is not None:
        flags.append(f"{entry.name}_multiple_copies_{'identical' if same else 'DIFFER'}")
    return files[0] if same else None


def case_ids(raw: Path):
    ids = set()
    for p in (raw / "Data").iterdir():
        stem = p.name.split("_")[0]
        if stem.isdigit():
            ids.add(int(stem))
    return sorted(ids)


def inspect_case(cid: int, raw: Path, check_dup: bool) -> dict:
    r = {"case_id": cid, "flags": []}
    img_p = resolve(raw / "Data" / f"{cid}_data.nii", r["flags"])
    lab_p = resolve(raw / "Labels" / f"{cid}_label.nii", r["flags"])
    dup_p = resolve(raw / "Data_nii" / f"{cid}_data.nii", r["flags"])
    r["image_path"] = str(img_p) if img_p else None
    r["label_path"] = str(lab_p) if lab_p else None
    r["label_gz"] = bool(lab_p and lab_p.name.endswith(".gz"))
    r["mha_exists"] = (raw / "MHA" / f"{cid}_data.mha").exists()
    if img_p is None:
        r["flags"].append("missing_image")
    if lab_p is None:
        r["flags"].append("missing_label")
    if img_p is None or lab_p is None:
        return r

    if check_dup:
        if dup_p is None:
            r["data_nii_identical"] = None
            r["flags"].append("missing_data_nii_copy")
        else:
            r["data_nii_identical"] = md5(img_p) == md5(dup_p)
            if not r["data_nii_identical"]:
                r["flags"].append("data_vs_data_nii_differ")

    img, lab = nib.load(img_p), nib.load(lab_p)
    r["shape"] = "x".join(map(str, img.shape))
    r["label_shape"] = "x".join(map(str, lab.shape))
    sp = img.header.get_zooms()[:3]
    r["sx"], r["sy"], r["sz"] = (round(float(s), 4) for s in sp)
    r["anisotropy"] = round(max(sp) / min(sp), 2)
    r["orientation"] = "".join(nib.aff2axcodes(img.affine))
    r["label_orientation"] = "".join(nib.aff2axcodes(lab.affine))
    r["img_dtype"] = str(img.get_data_dtype())
    r["lab_dtype"] = str(lab.get_data_dtype())
    r["affine_match"] = bool(np.allclose(img.affine, lab.affine, atol=1e-3))
    r["shape_match"] = img.shape[:3] == lab.shape[:3]
    if img.ndim != 3:
        r["flags"].append(f"image_ndim_{img.ndim}")
    if not r["affine_match"]:
        r["flags"].append("affine_mismatch")
    if not r["shape_match"]:
        r["flags"].append("shape_mismatch")

    x = np.asarray(img.dataobj, dtype=np.float32)
    r["i_min"], r["i_max"] = float(x.min()), float(x.max())
    for q, v in zip(PCTS, np.percentile(x, PCTS)):
        r[f"i_p{q:g}"] = float(v)
    pos = x[x > 0]
    r["frac_nonzero"] = round(pos.size / x.size, 4)
    for q, v in zip(PCTS, np.percentile(pos, PCTS) if pos.size else [np.nan] * len(PCTS)):
        r[f"fg_p{q:g}"] = float(v)
    if r["i_min"] < 0:
        r["flags"].append("negative_intensity")

    a = np.asarray(lab.dataobj)
    if not np.allclose(a, np.round(a)):
        r["flags"].append("non_integer_label")
    a = np.round(a).astype(np.int64)
    vals, counts = np.unique(a, return_counts=True)
    cnt = dict(zip(vals.tolist(), counts.tolist()))
    for c in EXPECTED_CLASSES:
        r[f"vox_c{c}"] = cnt.get(c, 0)
    unexpected = sorted(set(cnt) - set(EXPECTED_CLASSES))
    r["unexpected_labels"] = ";".join(map(str, unexpected))
    if unexpected:
        r["flags"].append("unexpected_label_values")
    missing = [c for c in EXPECTED_CLASSES[1:] if c not in cnt]
    r["missing_classes"] = ";".join(map(str, missing))
    r["n_classes_present"] = 10 - len(missing)

    if r["shape_match"]:
        fg = a > 0
        per_slice = fg.reshape(-1, fg.shape[2]).any(0)
        r["label_slice_cov"] = round(float(per_slice.mean()), 3)
        z = np.where(per_slice)[0]
        r["label_z_first"], r["label_z_last"] = (int(z[0]), int(z[-1])) if z.size else (-1, -1)
        # labels on voxels the image says are zero suggests misregistration
        r["label_on_zero_img"] = int((fg & (x <= 0)).sum())
    return r


def summarize(df: pd.DataFrame) -> dict:
    s = {"n_cases": int(len(df))}
    s["orientations"] = df["orientation"].value_counts().to_dict()
    s["img_dtypes"] = df["img_dtype"].value_counts().to_dict()
    s["label_formats"] = {"nii.gz": int(df["label_gz"].sum()), "nii": int((~df["label_gz"]).sum())}
    s["spacing_groups"] = (df.groupby(["sx", "sy", "sz"]).size()
                           .rename("n").reset_index().to_dict("records"))
    s["shape_groups"] = df["shape"].value_counts().to_dict()
    s["spacing_median"] = [float(df[k].median()) for k in ("sx", "sy", "sz")]
    s["intensity_max_range"] = [float(df["i_max"].min()), float(df["i_max"].max())]
    s["fg_p99.5_range"] = [float(df["fg_p99.5"].min()), float(df["fg_p99.5"].max())]
    if "data_nii_identical" in df:
        dup = df["data_nii_identical"].dropna()
        s["data_nii_identical_all"] = bool(len(dup) == len(df) and dup.astype(bool).all())
    cls = {}
    for c in EXPECTED_CLASSES[1:]:
        v = df[f"vox_c{c}"]
        nz = v[v > 0]
        cls[c] = {"name": CLASS_NAMES[c], "present_pct": round(100 * float((v > 0).mean()), 1),
                  "median_vox": float(nz.median()) if len(nz) else 0.0,
                  "min_vox": int(nz.min()) if len(nz) else 0,
                  "max_vox": int(nz.max()) if len(nz) else 0}
    s["classes"] = cls
    s["label_slice_cov"] = {"median": float(df["label_slice_cov"].median()),
                            "min": float(df["label_slice_cov"].min())}
    s["flag_counts"] = dict(Counter(f for fl in df["flags"] for f in fl.split(";") if f))
    s["flagged_cases"] = df.loc[df["flags"] != "", ["case_id", "flags"]].to_dict("records")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw dataset folder")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    ap.add_argument("--no-dup-check", action="store_true", help="skip Data vs Data_nii md5")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ids = case_ids(args.raw)
    rows = []
    for i, cid in enumerate(ids, 1):
        rows.append(inspect_case(cid, args.raw, not args.no_dup_check))
        print(f"\r[{i}/{len(ids)}] case {cid}", end="", flush=True)
    print()

    df = pd.DataFrame(rows)
    df["flags"] = df["flags"].map(";".join)
    df.to_csv(args.out / "step0_index.csv", index=False)
    summary = summarize(df)
    with open(args.out / "step0_qa_report.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"cases: {summary['n_cases']}   orientations: {summary['orientations']}   "
          f"img dtypes: {summary['img_dtypes']}")
    print(f"label formats: {summary['label_formats']}   "
          f"Data == Data_nii: {summary.get('data_nii_identical_all')}")
    print("spacing groups:")
    for g in summary["spacing_groups"]:
        print(f"  {g['sx']:.4f} x {g['sy']:.4f} x {g['sz']:.4f} mm : {g['n']}")
    print(f"intensity max range: {summary['intensity_max_range']}   "
          f"fg p99.5 range: {summary['fg_p99.5_range']}")
    print("classes (present % | median / min / max voxels):")
    for c, v in summary["classes"].items():
        print(f"  {c:>2} {v['name']:<16}: {v['present_pct']:5.1f}% | {v['median_vox']:>9.0f} / "
              f"{v['min_vox']:>7} / {v['max_vox']:>7}")
    print(f"label slice coverage: {summary['label_slice_cov']}")
    print(f"flags: {summary['flag_counts'] or 'none'}")
    for fc in summary["flagged_cases"]:
        print(f"  case {fc['case_id']}: {fc['flags']}")
    print(f"wrote {args.out / 'step0_index.csv'} and {args.out / 'step0_qa_report.json'}")


if __name__ == "__main__":
    main()
