"""
reorganize the 114-patient dataset into one flat,
consistently named copy. Reorganization only: voxel values, geometry and
orientation are NOT changed (images are cast to float32 / labels to uint8, both
lossless for this data).

Input   preprocessed_data/step0_index.csv   (resolved raw paths from step 0)
Output  preprocessed_data/step1_standardized/images/case_NNN.nii.gz
        preprocessed_data/step1_standardized/labels/case_NNN.nii.gz
        preprocessed_data/step1_manifest.csv

Example
  python step1_standardize_layout.py
  python step1_standardize_layout.py --overwrite
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "preprocessed_data"

# from step 0 review: tiny/missing classes - possibly surgery, possibly label noise
REVIEW = {
    106: "cecum missing, ascending_colon 24 vox (right hemicolectomy?)",
    89: "cecum 7 vox",
    54: "rectum ~10x smaller than median",
    111: "appendix 1 vox",
    50: "appendix 2 vox",
    72: "appendix 10 vox",
    73: "appendix 23 vox",
    83: "appendix 25 vox",
}


def md5(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_nifti(src: nib.Nifti1Image, data: np.ndarray, dtype, out: Path):
    hdr = src.header.copy()
    hdr.set_data_dtype(dtype)
    img = nib.Nifti1Image(data.astype(dtype), src.affine, hdr)
    img.set_qform(*src.get_qform(coded=True))
    img.set_sform(*src.get_sform(coded=True))
    # data is written as-is; drop any scaling inherited from the source header
    img.header.set_slope_inter(1, 0)
    nib.save(img, out)


def verify(src_data: np.ndarray, src: nib.Nifti1Image, out: Path, dtype):
    w = nib.load(out)
    if w.get_data_dtype() != np.dtype(dtype):
        raise RuntimeError(f"{out.name}: dtype {w.get_data_dtype()} != {np.dtype(dtype)}")
    if not np.allclose(w.affine, src.affine, atol=1e-5):
        raise RuntimeError(f"{out.name}: affine changed")
    if "".join(nib.aff2axcodes(w.affine)) != "".join(nib.aff2axcodes(src.affine)):
        raise RuntimeError(f"{out.name}: orientation changed")
    if not np.array_equal(np.asarray(w.dataobj), src_data.astype(dtype)) \
            or not np.array_equal(np.asarray(w.dataobj).astype(np.float64), src_data):
        raise RuntimeError(f"{out.name}: voxel values changed")


def process(row, img_dir: Path, lab_dir: Path, overwrite: bool) -> dict:
    cid = int(row.case_id)
    name = f"case_{cid:03d}.nii.gz"
    img_out, lab_out = img_dir / name, lab_dir / name
    src_img, src_lab = nib.load(row.image_path), nib.load(row.label_path)
    # unscaled raw values: float64 holds every int16/uint16 value exactly
    img_data = np.asarray(src_img.dataobj, dtype=np.float64)
    lab_data = np.asarray(src_lab.dataobj, dtype=np.float64)
    if not np.array_equal(lab_data, np.round(lab_data)) or lab_data.min() < 0 or lab_data.max() > 255:
        raise RuntimeError(f"case {cid}: label values not representable as uint8")

    if overwrite or not img_out.exists():
        write_nifti(src_img, img_data, np.float32, img_out)
    if overwrite or not lab_out.exists():
        write_nifti(src_lab, lab_data, np.uint8, lab_out)
    verify(img_data, src_img, img_out, np.float32)
    verify(lab_data, src_lab, lab_out, np.uint8)

    return {
        "case_id": cid,
        "case": f"case_{cid:03d}",
        "image": str(img_out.relative_to(HERE)),
        "label": str(lab_out.relative_to(HERE)),
        "src_image": row.image_path,
        "src_label": row.label_path,
        "src_img_dtype": row.img_dtype,
        "image_md5": md5(img_out),
        "label_md5": md5(lab_out),
        "shape": row.shape,
        "sx": row.sx, "sy": row.sy, "sz": row.sz,
        "orientation": row.orientation,
        "step0_flags": row.flags if isinstance(row.flags, str) else "",
        "review": REVIEW.get(cid, ""),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="preprocessed_data folder")
    ap.add_argument("--overwrite", action="store_true", help="rewrite existing outputs")
    args = ap.parse_args()

    index = pd.read_csv(args.out / "step0_index.csv")
    if index[["image_path", "label_path"]].isna().any().any():
        raise SystemExit("step0_index.csv has cases without a resolved image/label; fix step 0 first")
    img_dir = args.out / "step1_standardized" / "images"
    lab_dir = args.out / "step1_standardized" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, row in enumerate(index.itertuples(), 1):
        rows.append(process(row, img_dir, lab_dir, args.overwrite))
        print(f"\r[{i}/{len(index)}] case {row.case_id}", end="", flush=True)
    print()

    man = pd.DataFrame(rows).sort_values("case_id")
    man.to_csv(args.out / "step1_manifest.csv", index=False)
    n_img, n_lab = len(list(img_dir.glob("*.nii.gz"))), len(list(lab_dir.glob("*.nii.gz")))
    print(f"cases written + verified: {len(man)}   files on disk: {n_img} images, {n_lab} labels")
    print(f"marked for review: {sorted(man.loc[man.review != '', 'case_id'].tolist())}")
    print(f"wrote {args.out / 'step1_manifest.csv'}")


if __name__ == "__main__":
    main()
