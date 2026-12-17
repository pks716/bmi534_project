# Data

No images, labels, weights or per-patient results are part of this repository. Place (or symlink) the raw data at
the repository root under the name below; every script resolves paths relative to its own location.

| Folder at repository root | Content | Access |
|---|---|---|
| `ComprehensiveDataset_Crohns_IBD/` | Public MRE dataset: 114 coronal HASTE volumes (3 T) with labels for 10 GI segments (stomach 1, duodenum 2, small intestine 3, appendix 4, cecum 5, ascending 6, transverse 7, descending 8, sigmoid colon 9, rectum 10) | Open, CC BY 4.0: Zhong et al., Sci Data 2025;12:425; Zenodo doi:10.5281/zenodo.13839321 |

## Public dataset notes
- The raw headers are synthetic (diagonal affine claiming LPS). The true array layout is left-inferior-posterior;
  `data_and_preprocessing/step4_orient.py` repairs the header and reorients to LSP without interpolation.
- 112 of 114 cases have both cecum and small intestine (`step2_select_cases.py`).
- 11 pairs of cases are the same scan annotated twice (101 unique scans): 4-36, 6-42, 7-24, 8-47, 10-35, 11-25,
  13-41, 15-44, 16-27, 17-37, 19-20. Test cases 10, 11 and 27 have their twin in the training folds.
