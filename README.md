# Ileocecal localization on MR enterography in Crohn's disease

Code for the BMI 534 (Emory, Fall 2026) project *"Automated localization of the ileocecal region on MR enterography
in Crohn's disease"*

A cascade of three 2D U-Nets finds three nested 3D boxes around the ileocecal region on a coronal T2 HASTE volume:
**a40** (cecum + small intestine within 40 mm), **a20** (within 20 mm) and the **cecum** box. Each stage has an
anchor-free per-pixel box head (FCOS-style), an auxiliary segmentation head and slice voting.

This repository contains only the training, cross-validation and test code for the final model on the public
dataset.

| Result (public data) | Mean IoU of the three boxes |
|---|---|
| 5-fold CV, n = 90 (out-of-fold) | 0.563 [0.519–0.606] (a40 0.631, a20 0.568, cecum 0.490) |
| Held-out test, n = 22, model trained on all 90 | 0.590 [0.510–0.670]; 0.546 on the 19 scans with no duplicate in training |
| Anatomical-average box (reference) | CV 0.255, test 0.289 |

## Layout

```
code/
├── data_and_preprocessing/       steps 0-7: QA index, layout, case selection, reorientation, body mask + crop,
│                                 N4, 1 x 1 mm in-plane resampling + z-scoring (review_n4_bias.py: helpers for 5-6)
├── modeling/
│   ├── box_engineering/          ground-truth cecum / a20 / a40 boxes from the segment labels
│   ├── splits/                   stratified 22-patient test set + 5 CV folds (writes splits.json)
│   ├── baseline/                 anatomical-average reference box
│   ├── common/                   data loading, nnU-Net-style 2D augmentation, metrics, plots
│   ├── unet2d_det/               U-Net builder, anchor-free box head, losses, slice voting (imported by the cascade)
│   ├── unet2d_sequential/        train.py (the cascade), run_final_cv.sh, run_final_all90.sh, cv_evaluate.py
│   └── final_test_stageseg/      evaluate_test.py: one-time held-out test
├── docs/DATA.md
└── requirements.txt
```

## Installation

Python 3.11 and a CUDA GPU (developed on one NVIDIA RTX 5000 Ada; one CV fold trains in under an hour).

```bash
conda create -n ileocecal python=3.11 -y
conda activate ileocecal
pip install torch --index-url https://download.pytorch.org/whl/cu126   # pick the wheel for your CUDA
pip install -r requirements.txt
```

The shell scripts call `${PYTHON:-python}`; set `PYTHON=/path/to/python` to choose an interpreter.

## Data

Download the public dataset (Zhong et al., Sci Data 2025; Zenodo 10.5281/zenodo.13839321, CC BY 4.0) into
`ComprehensiveDataset_Crohns_IBD/` at the repository root (a symlink is fine). See [docs/DATA.md](docs/DATA.md).
No images, labels or weights are in this repository.

## Run

Run each script from its own folder. Every script's docstring lists its inputs and outputs.

**1. Preprocess**
```bash
cd data_and_preprocessing
python step0_build_index_qa.py
python step1_standardize_layout.py
python step2_select_cases.py              # 112 / 114 cases have cecum and small intestine
python step4_orient.py                    # repair synthetic headers, reorient to LSP
python step5_mask_crop.py --workers 8
python step6_n4.py --workers 8
python step7_resample_norm.py --workers 8
```

**2. Targets, split, reference box**
```bash
cd modeling/box_engineering && python step1_ileocecal_boxes.py --workers 12
cd ../splits && python step2_make_splits.py
cd ../baseline && python step3_mean_box_baseline.py
```

**3. Train and evaluate on 5-fold CV**
```bash
cd modeling/unet2d_sequential
bash run_final_cv.sh        # trains folds 0-4
python cv_evaluate.py       # CV mean IoU per box with 95 % bootstrap CI and per-fold means
```

**4. Train the final model and test it once**
```bash
cd modeling/unet2d_sequential && bash run_final_all90.sh   # all 90 CV patients, last epoch kept
cd ../final_test_stageseg && python evaluate_test.py        # 22 held-out patients
```

Training recipe:
- **Seg heads:** the a40 stage has an SI + cecum + ascending-colon seg head, the a20 stage a cecum + SI head and the
  cecum stage a cecum + ascending-colon head.
- **Optimizer and schedule:** AdamW (lr 1e-3, weight decay 1e-2), 100 epochs, a 5-epoch warm-up and then a cosine
  schedule, EMA 0.999.

All flags are in the two run scripts.

## Notes

- **Duplicate scans:** 11 pairs of public cases are the same scan annotated twice. Three test cases have a twin in
  training, so test results are reported both with and without them.
- **Seeds:** the split, training (`--seed 0`) and the bootstraps (seed 0, 10,000 resamples) all use fixed seeds.

## Citation and attribution

Data: Zhong et al., *Sci Data* 2025;12:425 (doi:10.1038/s41597-025-04760-z). The code uses the MONAI U-Net and the
nnU-Net augmentation recipe.
