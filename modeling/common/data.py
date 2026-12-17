"""
in-memory cache of the preprocessed volumes + box-shape targets, and a
2.5D slice dataset (context = 1, 3, 5 ... slices stacked as channels).

  image   step 7 volume (1 x 1 x 4.8 mm, LSP, z-scored), axis 2 = coronal slice
  target  nested box mask from box_engineering/box_masks (0 background,
          1 = a40 only, 2 = a20, 3 = cecum box) - the innermost box per voxel
Slices are padded (after the image, i.e. bottom/right) to PAD_SHAPE with the
volume's background value; predictions are cropped back with [:X, :Y].
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from metrics import DATA, MODELING

PAD_SHAPE = (448, 464)  # >= largest step 7 slice (422 x 450), divisible by 16
N_CLASSES = 4


def load_volumes(cases, ids) -> dict:
    """cid -> {"img": float32 (X, Y, Z), "lab": uint8 (X, Y, Z), "bg": background value}."""
    vols = {}
    for cid in ids:
        c = cases.loc[cid]
        img = np.asarray(nib.load(DATA / c.image).dataobj, np.float32)
        lab = np.asarray(nib.load(MODELING / "box_engineering" / "box_masks" / f"case_{cid:03d}.nii.gz").dataobj, np.uint8)
        assert img.shape == lab.shape, cid
        vols[cid] = {"img": img, "lab": lab, "bg": float(img.min())}
    return vols


def slice_stack(img: np.ndarray, k: int, context: int) -> np.ndarray:
    """(context, X, Y) stack of slices k - n .. k + n, edges replicated."""
    n = context // 2
    idx = np.clip(np.arange(k - n, k + n + 1), 0, img.shape[2] - 1)
    return np.moveaxis(img[:, :, idx], 2, 0)


def pad2d(a: np.ndarray, value: float) -> np.ndarray:
    """Pad the last two axes to PAD_SHAPE (after the data)."""
    pw = [(0, 0)] * (a.ndim - 2) + [(0, PAD_SHAPE[0] - a.shape[-2]), (0, PAD_SHAPE[1] - a.shape[-1])]
    return np.pad(a, pw, constant_values=value)


class SliceDataset(Dataset):
    """Every slice of every case once per epoch; returns (C, H, W) image, (H, W) target."""

    def __init__(self, vols: dict, ids, context: int, augment=None):
        self.vols, self.context, self.augment = vols, context, augment
        self.items = [(cid, k) for cid in ids for k in range(vols[cid]["img"].shape[2])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cid, k = self.items[i]
        v = self.vols[cid]
        x = pad2d(slice_stack(v["img"], k, self.context), v["bg"])
        y = pad2d(v["lab"][:, :, k], 0)
        x, y = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y)).long()
        if self.augment is not None:
            x, y = self.augment(x, y)
        return x, y


def volume_batches(v: dict, context: int) -> torch.Tensor:
    """All slices of one volume as a (Z, C, H, W) inference batch."""
    z = v["img"].shape[2]
    return torch.from_numpy(np.stack([pad2d(slice_stack(v["img"], k, context), v["bg"]) for k in range(z)]))
