"""
sequential (cascade) box detection with the base 2D UNet: three models
trained one after another, each looking only inside the box found by the previous one.

  stage 1  a40    full coronal slice (as in ../unet2d_det)            -> a40 box
  stage 2  a20    input = slices cropped to the a40 box               -> a20 box inside a40
  stage 3  cecum  input = slices cropped to the a20 box               -> cecum box inside a20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.losses import DiceCELoss
from monai.networks.nets import AttentionUnet, UNet
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
MODELING = HERE.parent
sys.path.insert(0, str(MODELING / "common"))
sys.path.insert(0, str(MODELING / "unet2d_det"))
from augment import NNUNetAugment2D 
from data import PAD_SHAPE, SliceDataset, load_volumes, pad2d, slice_stack
from detection import MIN_POS_PER_SLICE, OUT_CHANNELS, _vote, decode_slices, detection_loss 
from metrics import BOXES, DATA, fit_average_box, load_cases, metrics, predict_average_box
import plots  
from train import boxes_mask, build_model, ema_avg_fn, lr_lambda, nnunet_2d, swin_unetr, unet_plus_plus, worker_init 

CANVAS = (256, 320)   # --crop pad canvas (left-right, head-foot) mm; largest true a40 is 123 x 174
STAGES = (("a40", 0, None), ("a20", 1, "a40"), ("cecum", 2, "a20"))   # (box, head level, parent box)
CHILD = {p: b for b, _, p in STAGES if p is not None}                    # parent box -> its stage
JITTER = (-0.10, 0.25)  # per-wall outward move of the training crop, fraction of the box size
VIS_EVERY = 10
GI_CLASSES = {"si": (3, "small intestine"), "cecum": (5, "cecum"), "asc": (6, "ascending colon")}   # --seg-classes


def seg_classes(args) -> tuple:
    """((GI label, name), ...) of the a40 seg head, in --seg-classes order (seg class 1, 2, ...)."""
    return tuple(GI_CLASSES[k] for k in args.seg_classes.split(","))


def stage_seg_classes(args, box) -> tuple:
    """Seg head classes of a stage, () = no seg head."""
    if box == "a40":
        return seg_classes(args) if args.a40_seg else ()
    spec = getattr(args, f"{box}_seg_classes", "") or ""
    return tuple(GI_CLASSES[k] for k in spec.split(",")) if spec else ()


def add_gi(vols, cases, classes, key="gi"):
    """vols[cid][key]: 0 = other, 1.. = `classes` (from the 10-class GI label)."""
    for cid, v in vols.items():
        lab = np.asarray(nib.load(DATA / cases.loc[cid].label).dataobj)
        gi = np.zeros(lab.shape, np.uint8)
        for k, (val, _) in enumerate(classes, 1):
            gi[lab == val] = k
        v[key] = gi


def masked_dice_ce(logits, target, mask, eps=1e-5):
    """Dice + CE of the seg channels counted only where mask (the parent box) is true.
    logits (B, C, H, W), target (B, H, W) long, mask (B, H, W) bool."""
    m = mask.float()
    ce = (torch.nn.functional.cross_entropy(logits, target, reduction="none") * m).sum() / m.sum().clamp(min=1)
    prob = logits.softmax(1) * m[:, None]
    onehot = torch.nn.functional.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float() * m[:, None]
    inter, tot = (prob * onehot).sum((0, 2, 3)), (prob + onehot).sum((0, 2, 3))
    return ce + (1 - (2 * inter + eps) / (tot + eps)).mean()


def pos_channels(case) -> np.ndarray:
    """(2, PAD_SHAPE) left-right / head-foot position relative to the body extent."""
    g = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in PAD_SHAPE], indexing="ij")
    return np.stack([(g[a] - case.body_lo[a]) / (case.body_hi[a] - case.body_lo[a]) for a in (0, 1)]).astype(np.float32)


class A40SliceDataset(Dataset):
    """Every slice once per epoch (stage 1) with the optional extras: input (1 [+2 pos], H, W),
    box target (H, W) and seg target (H, W) (zeros without --a40-seg)."""

    def __init__(self, vols, cases, ids, seg: bool, pos: bool, augment=None, context: int = 1):
        self.vols, self.seg, self.augment, self.context = vols, seg, augment, context
        self.pos = {cid: pos_channels(cases.loc[cid]) for cid in ids} if pos else None
        self.items = [(cid, k) for cid in ids for k in range(vols[cid]["img"].shape[2])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cid, k = self.items[i]
        v = self.vols[cid]
        x = pad2d(slice_stack(v["img"], k, self.context), v["bg"])
        if self.pos is not None:
            x = np.concatenate([x, self.pos[cid]])
        y = v["lab"][:, :, k].astype(np.int64)
        if self.seg:   # the seg target rides in the label map (x 4) for the same spatial augmentation
            y = y + 4 * v["gi"][:, :, k]
        x, y = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(pad2d(y, 0)).long()
        if self.augment is not None:
            x, y = self.augment.spatial(x, y)
            img = x[:self.context]
            for t in (self.augment.noise, self.augment.blur, self.augment.brightness, self.augment.contrast,
                      self.augment.low_res, self.augment.gamma):   # intensity transforms: image channel only
                img = t(img)
            x = torch.cat([img, x[self.context:]]).contiguous()
        return x, y % 4, y // 4


def crop_window(lo, hi, shape, canvas=None):
    """Integer crop [a, b) of a (float) box, rounded outward, inside the volume (and at most
    `canvas` in-plane, keeping the central part)."""
    a = np.maximum(np.floor(lo).astype(int), 0)
    b = np.minimum(np.ceil(hi).astype(int), shape)
    for ax in (0, 1):
        if canvas is not None and b[ax] - a[ax] > canvas[ax]:
            c = (a[ax] + b[ax]) // 2
            a[ax], b[ax] = c - canvas[ax] // 2, c - canvas[ax] // 2 + canvas[ax]
        if b[ax] <= a[ax]:
            b[ax] = min(a[ax] + 1, shape[ax])
            a[ax] = b[ax] - 1
    b[2] = max(b[2], a[2] + 1)
    return a, b


def pad_canvas(a: np.ndarray, value: float) -> np.ndarray:
    pw = [(0, 0)] * (a.ndim - 2) + [(0, CANVAS[0] - a.shape[-2]), (0, CANVAS[1] - a.shape[-1])]
    return np.pad(a, pw, constant_values=value)


def box_mask2d(shape, a, b) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    m[a[0]:b[0], a[1]:b[1]] = 1
    return m


class ParentSliceDataset(Dataset):
    """Slices of the (jittered) true parent box. crop "pad": cropped in-plane and padded to
    CANVAS -> (x, y); "full": whole slice + parent mask channel -> (x, y, inside-parent mask)."""

    def __init__(self, vols, cases, ids, parent: str, crop: str, augment=None, jitter=True, context: int = 1,
                 seg_key=None):
        self.vols, self.cases, self.parent, self.crop, self.context = vols, cases, parent, crop, context
        self.seg_key = seg_key   # crop full: also return the seg target vols[cid][seg_key]
        self.augment, self.jitter = augment, jitter
        self.rng = np.random.default_rng(0)
        self.items = []
        for cid in ids:
            lo, hi = cases.loc[cid][f"{parent}_lo"], cases.loc[cid][f"{parent}_hi"]
            Z = vols[cid]["img"].shape[2]
            z0, z1 = (max(int(lo[2]) - 1, 0), min(int(hi[2]) + 1, Z)) if jitter else (int(lo[2]), int(hi[2]))
            self.items += [(cid, k) for k in range(z0, z1)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cid, k = self.items[i]
        v = self.vols[cid]
        lo = np.array(self.cases.loc[cid][f"{self.parent}_lo"], float)
        hi = np.array(self.cases.loc[cid][f"{self.parent}_hi"], float)
        if self.jitter:
            rng = self.augment.rng if self.augment is not None else self.rng
            size = hi - lo
            lo[:2] -= rng.uniform(*JITTER, 2) * size[:2]
            hi[:2] += rng.uniform(*JITTER, 2) * size[:2]
        if self.crop == "pad":
            a, b = crop_window(lo, hi, v["img"].shape, CANVAS)
            x = pad_canvas(slice_stack(v["img"], k, self.context)[:, a[0]:b[0], a[1]:b[1]], v["bg"])
            y = pad_canvas(v["lab"][a[0]:b[0], a[1]:b[1], k], 0)
            x, y = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y)).long()
            if self.augment is not None:
                x, y = self.augment(x, y)
            return x, y
        a, b = crop_window(lo, hi, v["img"].shape)
        # the parent mask rides in the label map (+4) so it gets the same spatial augmentation
        # (nearest) and none of the intensity transforms
        y = v["lab"][:, :, k] + 4 * box_mask2d(v["img"].shape, a, b)
        if self.seg_key is not None:   # seg target too (x 8), same spatial augmentation
            y = y + 8 * v[self.seg_key][:, :, k].astype(np.int64)
        x = torch.from_numpy(np.ascontiguousarray(pad2d(slice_stack(v["img"], k, self.context), v["bg"])))
        y = torch.from_numpy(np.ascontiguousarray(pad2d(y, 0))).long()
        if self.augment is not None:
            x, y = self.augment(x, y)
        inside = (y // 4) % 2 == 1
        if self.seg_key is not None:
            return torch.cat([x, inside[None].float()]), y % 4, inside, y // 8
        return torch.cat([x, inside[None].float()]), y % 4, inside


@torch.no_grad()
def predict_stage(models, v: dict, li: int, parent, device, crop="pad", batch=16, pos=None, context=1):
    """Per-slice confidence (Z,) and box (Z, 4) [lo0, hi0, lo1, hi1] in volume voxels for level li.
    parent None: full slices; else (lo, hi) box - only its slices (conf 0 elsewhere), cropped
    in-plane and padded to CANVAS (crop "pad") or whole + parent mask channel, voting only
    inside the parent (crop "full").
    pos: (2, PAD_SHAPE) position channels appended to full slices (a40 stage with --a40-pos).
    Several models: raw outputs averaged before decoding (ensemble); seg channels are dropped."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    for m in models:
        m.eval()
    X, Y, Z = v["img"].shape
    inside = None
    if parent is None:
        a, b = np.array([0, 0, 0]), np.array([X, Y, Z])
        prep = lambda k: pad2d(slice_stack(v["img"], k, context), v["bg"]) if pos is None else \
            np.concatenate([pad2d(slice_stack(v["img"], k, context), v["bg"]), pos])
    elif crop == "pad":
        a, b = crop_window(parent[0], parent[1], v["img"].shape, CANVAS)
        prep = lambda k: pad_canvas(slice_stack(v["img"], k, context)[:, a[0]:b[0], a[1]:b[1]], v["bg"])
    else:
        pa, pb = crop_window(parent[0], parent[1], v["img"].shape)
        m2d = pad2d(box_mask2d(v["img"].shape, pa, pb), 0)
        inside = torch.from_numpy(m2d).bool().to(device)
        a, b = np.array([0, 0, pa[2]]), np.array([X, Y, pb[2]])
        prep = lambda k: np.concatenate([pad2d(slice_stack(v["img"], k, context), v["bg"]),
                                         m2d.astype(np.float32)[None]])
    conf, sb = np.zeros(Z), np.zeros((Z, 4))
    zs = list(range(a[2], b[2]))
    for s in range(0, len(zs), batch):
        x = torch.from_numpy(np.stack([prep(k) for k in zs[s:s + batch]]).astype(np.float32))
        with torch.autocast("cuda", dtype=torch.float16):
            x = x.to(device)
            raw = torch.stack([m(x)[:, :OUT_CHANNELS].float() for m in models]).mean(0)
        if inside is not None:   # only pixels inside the parent may vote
            raw[:, li] = raw[:, li].masked_fill(~inside, -1e4)
        c, bb = decode_slices(raw, b[0] - a[0], b[1] - a[1])
        conf[zs[s]:zs[s] + len(c)] = c[:, li].cpu().numpy()
        sb[zs[s]:zs[s] + len(c)] = bb[:, li].cpu().numpy() + np.array([a[0], a[0], a[1], a[1]])
    return conf, sb


def stage_box(conf, sb, tau, parent):
    """3D box from per-slice predictions: voting within the parent's slices, clipped to the parent."""
    if parent is None:
        z0, z1 = _vote(conf, tau)
    else:
        z0, z1 = _vote(conf, tau, int(parent[0][2]), int(parent[1][2]))
    med = np.median(sb[z0:z1 + 1], axis=0)
    lo, hi = np.array([med[0], med[2], z0], float), np.array([med[1], med[3], z1 + 1], float)
    if parent is not None:
        lo = np.clip(lo, parent[0], parent[1])
        hi = np.clip(hi, lo, parent[1])
    return lo, hi


def predict_boxes(models, vols, ids, li, parents, device, tau, crop="pad", cases=None, context=1):
    """{cid: (lo, hi)} of one stage; parents {cid: (lo, hi)} or None; cases given -> position
    channels for the a40 stage."""
    out = {}
    for cid in ids:
        p = None if parents is None else parents[cid]
        pos = pos_channels(cases.loc[cid]) if (cases is not None and p is None) else None
        conf, sb = predict_stage(models, vols[cid], li, p, device, crop, pos=pos, context=context)
        out[cid] = stage_box(conf, sb, tau, p)
    return out


def true_parents(cases, ids, parent):
    return {c: (np.array(cases.loc[c][f"{parent}_lo"], float), np.array(cases.loc[c][f"{parent}_hi"], float)) for c in ids}


def _rect(ax, lo, hi, color, ls="-", lw=2.0, axes=(0, 1)):
    i, j = axes
    ax.add_patch(plt.Rectangle((lo[i] - .5, lo[j] - .5), hi[i] - lo[i], hi[j] - lo[j], fill=False, ec=color, lw=lw, ls=ls))


def epoch_figure(stage: str, epoch: int, preds: dict, vols, cases, ids, out: Path):
    """Worst / typical / best validation case of `stage`, two rows each (coronal, sagittal);
    panels: truth vs cascade prediction for every stage trained so far, and for a20 / cecum the
    prediction from the TRUE parent vs from the PREDICTED parent.
    preds[box] = {"pred": {cid: (lo, hi)}, "tp": {...} or None}."""
    iou = {c: metrics(cases.loc[c], stage, *preds[stage]["pred"][c])["iou"] for c in ids}
    order = sorted(ids, key=iou.get)
    picks = [("worst", order[0]), ("typical", order[len(order) // 2]), ("best", order[-1])]
    parent_of = {b: p for b, _, p in STAGES}
    panels = [("cascade", b) for b, _, _ in STAGES if b in preds] + \
             [("parent", b) for b, _, p in STAGES if p is not None and b in preds]
    fig, axes = plt.subplots(6, len(panels), figsize=(3.6 * len(panels), 22), facecolor=plots.SURFACE, squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1.5] * 3})
    for r, (tag, cid) in enumerate(picks):
        case, img = cases.loc[cid], vols[cid]["img"]
        g40lo, g40hi = np.array(case.a40_lo, float), np.array(case.a40_hi, float)
        p40lo, p40hi = preds["a40"]["pred"][cid]
        wlo = np.maximum(np.minimum(g40lo, p40lo) - 15, 0).astype(int)
        whi = np.minimum(np.maximum(g40hi, p40hi) + 15, img.shape).astype(int)
        for k, (kind, b) in enumerate(panels):
            glo, ghi = np.array(case[f"{b}_lo"], float), np.array(case[f"{b}_hi"], float)
            c = ((glo + ghi) / 2).astype(int)
            plo, phi = preds[b]["pred"][cid]
            m = metrics(case, b, plo, phi)["iou"]
            # coronal (left-right x head-foot) through the true box centre; sagittal (depth x head-foot)
            for row, (sl, ax_ij, asp) in enumerate(((img[:, :, c[2]].T, (0, 1), case.sp[1] / case.sp[0]),
                                                    (img[c[0]], (2, 1), case.sp[1] / case.sp[2]))):
                ax = axes[2 * r + row, k]
                ax.imshow(sl, cmap="gray", origin="lower", aspect=asp, vmin=-1.5, vmax=2.5)
                _rect(ax, glo, ghi, plots.BOX_COLORS[b], axes=ax_ij)
                _rect(ax, plo, phi, plots.BOX_COLORS[b], (0, (4, 3)), axes=ax_ij)
                if kind == "parent":
                    pa = parent_of[b]
                    _rect(ax, np.array(case[f"{pa}_lo"], float), np.array(case[f"{pa}_hi"], float),
                          plots.BOX_COLORS[pa], lw=1, axes=ax_ij)
                    _rect(ax, *preds[pa]["pred"][cid], plots.BOX_COLORS[pa], (0, (4, 3)), lw=1, axes=ax_ij)
                    _rect(ax, *preds[b]["tp"][cid], plots.INK, ":", lw=1.8, axes=ax_ij)
                if b != "a40" or kind == "parent":
                    ax.set_xlim(wlo[ax_ij[0]] - .5, whi[ax_ij[0]] - .5)
                    ax.set_ylim(wlo[1] - .5, whi[1] - .5)
                if row:
                    ax.set_xlim(-.5, img.shape[2] - .5)
                ax.set_xticks([]), ax.set_yticks([])
            if kind == "cascade":
                title = f"{b}: truth vs cascade  IoU {m:.2f}"
            else:
                pa = parent_of[b]
                mt = metrics(case, b, *preds[b]["tp"][cid])["iou"]
                title = f"{b} from true {pa} {mt:.2f}\nvs predicted {pa} {m:.2f}"
            axes[2 * r, k].set_title(title, fontsize=8.5, color=plots.INK)
        axes[2 * r, 0].set_ylabel(f"{tag}: case {cid}\n{stage} IoU {iou[cid]:.2f}\ncoronal", fontsize=9, color=plots.INK)
        axes[2 * r + 1, 0].set_ylabel("sagittal\n(front left)", fontsize=8, color=plots.MUTED)
    handles = [plt.Line2D([], [], color=plots.MUTED, lw=2, label="truth (box colour)"),
               plt.Line2D([], [], color=plots.MUTED, lw=2, ls=(0, (4, 3)), label="cascade prediction (predicted parent)"),
               plt.Line2D([], [], color=plots.INK, lw=1.8, ls=":", label="prediction from the true parent"),
               plt.Line2D([], [], color=plots.MUTED, lw=1, label="parent box: thin (truth solid, prediction dashed)")]
    handles += [plt.Line2D([], [], color=plots.BOX_COLORS[b], lw=2, label=b) for b, _, _ in STAGES]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{stage} stage, epoch {epoch}: worst / typical / best validation case "
                 f"(slices through the centre of each true box; coronal: patient right on the left)",
                 fontsize=10, color=plots.INK, x=0.01, ha="left")
    (out / "visuals").mkdir(exist_ok=True)
    fig.savefig(out / "visuals" / f"ep{epoch:03d}.png", dpi=80, bbox_inches="tight", facecolor=plots.SURFACE)
    plt.close(fig)


def curves(log: pd.DataFrame, best_epoch: int, box: str, base: float, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor=plots.SURFACE)
    axes[0].plot(log.epoch, log.train_loss, color=plots.BOX_COLORS["a40"], lw=2, label="train loss")
    axes[0].plot(log.epoch, log.val_loss, color=plots.BOX_COLORS["a20"], lw=2,
                 label="validation loss (true-parent crops)")
    axes[0].set_title(f"Loss, {box} stage", fontsize=10, color=plots.INK, loc="left")
    axes[1].plot(log.epoch, log.monitor, color=plots.BOX_COLORS[box], lw=2, label=f"{box} box 3D IoU")
    if not np.isnan(base):
        axes[1].axhline(base, color=plots.BOX_COLORS[box], lw=1, ls=":", label="average box (this fold)")
    axes[1].set_title(f"Validation {box} IoU per epoch (predicted parents)", fontsize=10, color=plots.INK, loc="left")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.axvline(best_epoch, color=plots.MUTED, lw=0.8, ls=":")
        ax.set_xlabel("epoch", fontsize=8, color=plots.MUTED)
        ax.legend(fontsize=7, frameon=False)
        plots.style(ax)
    fig.savefig(out / "training_curves.png", dpi=110, bbox_inches="tight", facecolor=plots.SURFACE)
    plt.close(fig)


def in_channels(parent, crop: str, pos: bool = False, context: int = 1) -> int:
    if parent is None:
        return context + (2 if pos else 0)
    return context + (1 if crop == "full" else 0)


def stage_model(args, parent) -> torch.nn.Module:
    """build_model of ../unet2d_det, or for the a40 stage with extras the same UNet with
    position input channels and / or 4 seg output channels."""
    a40_extra = parent is None and (args.a40_seg or args.a40_pos)
    if parent is not None:
        n_seg = len(stage_seg_classes(args, CHILD[parent]))
        if n_seg:
            assert args.arch in ("unet", "nnunet2d") and args.crop == "full", \
                "inner-stage seg head: --arch unet or nnunet2d, --crop full only"
            if args.arch == "nnunet2d":
                return nnunet_2d(in_channels(parent, args.crop, context=getattr(args, "context", 1)), OUT_CHANNELS + 1 + n_seg)
            return UNet(spatial_dims=2, in_channels=in_channels(parent, args.crop, context=getattr(args, "context", 1)),
                        out_channels=OUT_CHANNELS + 1 + n_seg, channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2))
    if not a40_extra:
        return build_model(in_channels(parent, args.crop, context=getattr(args, "context", 1)), False, args.arch)
    if args.arch == "nnunet2d":
        return nnunet_2d(in_channels(None, args.crop, args.a40_pos, getattr(args, "context", 1)),
                         OUT_CHANNELS + (1 + len(seg_classes(args))) * args.a40_seg)
    if args.arch == "unetpp":
        return unet_plus_plus(in_channels(None, args.crop, args.a40_pos, getattr(args, "context", 1)),
                              OUT_CHANNELS + (1 + len(seg_classes(args))) * args.a40_seg)
    if args.arch == "swinunetr":
        return swin_unetr(in_channels(None, args.crop, args.a40_pos, getattr(args, "context", 1)),
                          OUT_CHANNELS + (1 + len(seg_classes(args))) * args.a40_seg)
    net = AttentionUnet if args.arch == "attention_unet" else UNet
    return net(spatial_dims=2, in_channels=in_channels(None, args.crop, args.a40_pos, getattr(args, "context", 1)),
                out_channels=OUT_CHANNELS + (1 + len(seg_classes(args))) * args.a40_seg,
                channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2))


def stage_cases(args, parent, cases):
    """cases for predict_boxes when the a40 stage uses position channels, else None."""
    return cases if (parent is None and args.a40_pos) else None


def ds_weights(n: int) -> list:
    """nnU-Net's deep-supervision weights: 1, 1/2, 1/4, ... with the lowest resolution at 0, summing to 1."""
    w = np.array([1 / 2 ** i for i in range(n)])
    w[-1] = 0
    return list(w / w.sum())


def _resize_target(t, shape, size):
    """Pad a (B, H, W) target at the bottom / right to `shape` (the padded network input) and downsample it
    (nearest, as nnU-Net does for segmentations) to `size`. bool stays bool."""
    if t is None:
        return None
    is_bool = t.dtype == torch.bool
    t = torch.nn.functional.pad(t.float(), (0, shape[1] - t.shape[-1], 0, shape[0] - t.shape[-2]))
    t = torch.nn.functional.interpolate(t[:, None], size=tuple(size), mode="nearest")[:, 0]
    return t > 0.5 if is_bool else t.long()


def stage_loss(raw, y, extra, li, parent, seg_loss, seg_weight, seg_y=None, min_pos=MIN_POS_PER_SLICE) -> dict:
    """Box loss of level li (+ seg loss on the extra channels for the a40 stage with --a40-seg).
    extra: inside-parent mask (crop full), seg target (a40 extras) or None.
    raw as a list (deep supervision): the losses of all outputs, averaged."""
    if isinstance(raw, list) and raw[0].shape[-2:] != raw[1].shape[-2:]:
        # nnU-Net deep supervision: decoder outputs at decreasing resolution; box / objectness / seg targets
        # rebuilt on the downsampled label map (distances in that level's pixels), the positive-count floor
        # scaled by the area, levels weighted 1, 1/2, 1/4 ... (lowest 0)
        full = raw[0].shape[-2:]
        parts, ws = [], ds_weights(len(raw))
        for r, w in zip(raw, ws):
            if w == 0:
                continue
            size = r.shape[-2:]
            area = (size[0] * size[1]) / (full[0] * full[1])
            q = stage_loss(r, _resize_target(y, full, size), _resize_target(extra, full, size), li, parent, seg_loss,
                           seg_weight, _resize_target(seg_y, full, size), min_pos=MIN_POS_PER_SLICE * area)
            parts.append((w, q))
        return {k: sum(w * q[k] for w, q in parts) for k in parts[0][1]}
    if isinstance(raw, list):
        parts = [stage_loss(r, y, extra, li, parent, seg_loss, seg_weight, seg_y) for r in raw]
        return {k: sum(q[k] for q in parts) / len(parts) for k in parts[0]}
    if parent is not None:
        if seg_y is None:
            return detection_loss(raw, y, levels=[li], valid=extra, min_pos=min_pos)
        ls = detection_loss(raw[:, :OUT_CHANNELS], y, levels=[li], valid=extra, min_pos=min_pos)
        l_seg = masked_dice_ce(raw[:, OUT_CHANNELS:].float(), seg_y, extra)
        return {**ls, "total": ls["total"] + seg_weight * l_seg, "seg": l_seg.detach()}
    ls = detection_loss(raw[:, :OUT_CHANNELS], y, levels=[li], min_pos=min_pos)
    if seg_loss is not None:
        l_seg = seg_loss(raw[:, OUT_CHANNELS:].float(), extra[:, None])
        ls = {**ls, "total": ls["total"] + seg_weight * l_seg, "seg": l_seg.detach()}
    return ls


def train_stage(args, box, li, parent, vols, cases, train_ids, val_ids, val_parents, base_iou, out, device, done):
    """done: {box: {"pred", "tp"}} of the stages before (for the visuals)."""
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "stage_box": box, "head_level": li, "parent": parent, "jitter": JITTER,
               "canvas": CANVAS if args.crop == "pad" else "full slice + parent mask channel",
               "train_ids": train_ids, "val_ids": val_ids,
               "network": ("monai FlexibleUNet 2D, pretrained efficientnet-b0, out 15" if args.arch == "flexunet_effb0"
                           else "monai AttentionUnet 2D, channels (32,64,128,256,512), strides (2,2,2,2), defaults, out 15"
                           if args.arch == "attention_unet" else "monai SwinUNETR 2D, feature size 24, input zero-padded to x32, out 15"
                           if args.arch == "swinunetr" else "monai BasicUNetPlusPlus 2D, features (32,32,64,128,256,32), defaults, deep supervision (loss averaged over X0,1..X0,4; eval = their mean), out 15"
                           if args.arch == "unetpp" else "nnU-Net v2 2d PlainConvUNet (nnUNetPlans 2d: 7 stages 32-512, instance norm, LeakyReLU, He init), deep supervision on box + seg (6 levels, nnU-Net weights, targets downsampled nearest), out 15"
                           if args.arch == "nnunet2d" else "monai UNet 2D, channels (32,64,128,256,512), strides (2,2,2,2), defaults, out 15")
                          + f" (loss on level {li} = {box} only)"
                          + (f" + seg head ({1 + len(seg_classes(args))} ch: other / "
                             + " / ".join(n for _, n in seg_classes(args)) + ")"
                             if parent is None and args.a40_seg else "")
                          + (f" + seg head inside the parent box ({1 + len(stage_seg_classes(args, box))} ch: other / "
                             + " / ".join(n for _, n in stage_seg_classes(args, box)) + ")"
                             if parent is not None and stage_seg_classes(args, box) else "")
                          + (" + 2 body-position input channels" if parent is None and args.a40_pos else "")},
              open(out / "config.json", "w"), indent=2)
    aug = NNUNetAugment2D(rng=np.random.default_rng(args.seed))
    a40_extra = parent is None and (args.a40_seg or args.a40_pos)
    if a40_extra:
        train_ds = A40SliceDataset(vols, cases, train_ids, args.a40_seg, args.a40_pos, aug, args.context)
        val_ds = A40SliceDataset(vols, cases, val_ids, args.a40_seg, args.a40_pos, None, args.context)
    elif parent is None:
        train_ds = SliceDataset(vols, train_ids, args.context, aug)
        val_ds = SliceDataset(vols, val_ids, args.context, None)
    else:
        key = f"gi_{box}" if stage_seg_classes(args, box) else None
        train_ds = ParentSliceDataset(vols, cases, train_ids, parent, args.crop, aug, jitter=True, context=args.context,
                                      seg_key=key)
        val_ds = ParentSliceDataset(vols, cases, val_ids, parent, args.crop, None, jitter=False, context=args.context,
                                    seg_key=key)
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                    worker_init_fn=worker_init, persistent_workers=True, pin_memory=True)
    vdl = DataLoader(val_ds, batch_size=args.batch * 2, shuffle=False, num_workers=4)
    model = stage_model(args, parent).to(device)
    seg_loss = DiceCELoss(to_onehot_y=True, softmax=True) if (parent is None and args.a40_seg) else None
    if parent is not None and stage_seg_classes(args, box):
        seg_loss = masked_dice_ce   # flag only: stage_loss uses masked_dice_ce for inner stages
    pcases = stage_cases(args, parent, cases)
    classes = stage_seg_classes(args, box) or seg_classes(args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(len(dl) * args.epochs, len(dl) * args.warmup_epochs,
                                                               args.lr, args.lr_min))
    ema = (torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=ema_avg_fn(args.ema, args.ema_ramp),
                                               use_buffers=True) if args.ema > 0 else None)
    net = ema.module if ema is not None else model
    scaler = torch.amp.GradScaler()
    print(f"stage {box} (parent {parent}): train {len(train_ds)} slices, {len(dl)} steps/epoch, "
          f"val {len(val_ids)} cases; average box on val {base_iou:.3f}", flush=True)

    log, best, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl = []
        for batch in dl:
            x, y, extra, seg_y = [t.to(device, non_blocking=True) for t in batch] + [None] * (4 - len(batch))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                raw = model(x)
            ls = stage_loss(raw, y, extra, li, parent, seg_loss, args.seg_weight, seg_y)
            scaler.scale(ls["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tl.append(float(ls["total"].detach()))
        net.eval()
        vl, inter, tot = [], np.zeros(1 + len(classes)), np.zeros(1 + len(classes))
        if not val_ids:   # --fold -1: no validation patients, the last epoch is kept as best.pt
            vl, monitor, improved = [np.nan], np.nan, True
            best, best_epoch = monitor, epoch
            torch.save({"model": net.state_dict(), "epoch": epoch, "monitor": monitor}, out / "best.pt")
            if epoch % args.ckpt_every == 0:
                torch.save({"model": net.state_dict(), "epoch": epoch, "monitor": monitor}, out / f"ckpt_ep{epoch:03d}.pt")
            log.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": np.mean(tl), "val_loss": np.nan,
                        "monitor": monitor, "best": best, "seconds": round(time.time() - t0, 1)})
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
            print(f"[{box}] ep {epoch:3d}  loss {np.mean(tl):.3f}  (no validation)  {time.time() - t0:.0f}s", flush=True)
            continue
        with torch.no_grad():
            for batch in vdl:
                x, y, extra, seg_y = [t.to(device) for t in batch] + [None] * (4 - len(batch))
                with torch.autocast("cuda", dtype=torch.float16):
                    raw = net(x)
                ls = stage_loss(raw, y, extra, li, parent, seg_loss, args.seg_weight, seg_y)
                vl.append(float(ls["total"]))
                if seg_loss is not None:   # Dice of the seg head (inner stages: inside the parent box only)
                    sp = raw[:, OUT_CHANNELS:].argmax(1)
                    t, keep = (extra, 1) if parent is None else (seg_y, extra)
                    for k in range(1, 1 + len(classes)):
                        inter[k] += float(((sp == k) & (t == k) & (keep > 0)).sum())
                        tot[k] += float((((sp == k) & (keep > 0)).sum() + ((t == k) & (keep > 0)).sum()))
        pred = predict_boxes(net, vols, val_ids, li, val_parents, device, args.tau, args.crop, pcases, args.context)
        monitor = float(np.mean([metrics(cases.loc[c], box, *pred[c])["iou"] for c in val_ids]))
        if epoch % VIS_EVERY == 0:
            tp = None if parent is None else predict_boxes(net, vols, val_ids, li, true_parents(cases, val_ids, parent),
                                                           device, args.tau, args.crop, context=args.context)
            epoch_figure(box, epoch, {**done, box: {"pred": pred, "tp": tp}}, vols, cases, val_ids, out)
        improved = monitor > best
        if improved:
            best, best_epoch = monitor, epoch
            torch.save({"model": net.state_dict(), "epoch": epoch, "monitor": monitor}, out / "best.pt")
        if epoch % args.ckpt_every == 0:
            torch.save({"model": net.state_dict(), "epoch": epoch, "monitor": monitor}, out / f"ckpt_ep{epoch:03d}.pt")
        seg_dice = {f"val_dice_{n.replace(' ', '_')}": 2 * inter[k] / max(tot[k], 1)
                    for k, (_, n) in enumerate(classes, 1)} if seg_loss is not None else {}
        log.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": np.mean(tl),
                    "val_loss": np.mean(vl), "monitor": monitor, "best": best, **seg_dice,
                    "seconds": round(time.time() - t0, 1)})
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        dice = ("  seg Dice " + "/".join(f"{d:.2f}" for d in seg_dice.values())) if seg_dice else ""
        print(f"[{box}] ep {epoch:3d}  loss {np.mean(tl):.3f}/{np.mean(vl):.3f}  IoU {monitor:.3f}"
              f"{' *' if improved else ''}{dice}  {time.time() - t0:.0f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (best {best:.3f} at epoch {best_epoch})")
            break
    curves(pd.DataFrame(log), best_epoch, box, base_iou, out)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    print(f"[{box}] best epoch {best_epoch}: IoU {best:.3f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--context", type=int, default=1, choices=[1, 3, 5], help="input slices per stage (k and neighbours)")
    ap.add_argument("--arch", default="unet", choices=["unet", "attention_unet", "flexunet_effb0", "swinunetr", "unetpp", "nnunet2d"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-ramp", type=float, default=2000)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--crop", default="pad", choices=["pad", "full"], help="parent input of stages 2, 3")
    ap.add_argument("--a40-seg", action="store_true", help="a40 stage: seg head (--seg-classes)")
    ap.add_argument("--a40-pos", action="store_true", help="a40 stage: body-relative position input channels")
    ap.add_argument("--seg-weight", type=float, default=1.0)
    ap.add_argument("--seg-classes", default="si,cecum,asc", help="a40 seg head classes, from: " + ", ".join(GI_CLASSES))
    ap.add_argument("--a20-seg-classes", default="", help="a20 stage seg head classes inside the parent (off if empty)")
    ap.add_argument("--cecum-seg-classes", default="", help="cecum stage seg head classes inside the parent (off if empty)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default="a40,a20,cecum",
                    help="stages to train; earlier stages not listed are loaded from their best.pt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    out = args.out / f"ctx{args.context}{args.tag}" / (f"fold_{args.fold}" if args.fold >= 0 else "fold_all")
    (out / "val_pred").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    splits = json.load(open(MODELING / "splits" / "splits.json"))
    if args.fold >= 0:
        fold = splits["folds"][args.fold]
        train_ids, val_ids = fold["train"], fold["val"]
    else:                # all train/val patients, no validation (final model for the test set)
        train_ids, val_ids = sorted(c for f in splits["folds"] for c in f["val"]), []
    assert not set(train_ids) & set(val_ids) and not set(splits["test"]) & set(train_ids + val_ids)
    cases = load_cases()
    vols = load_volumes(cases, train_ids + val_ids)
    if args.a40_seg and "a40" in args.stages.split(","):
        add_gi(vols, cases, seg_classes(args))
    for b in ("a20", "cecum"):
        if stage_seg_classes(args, b) and b in args.stages.split(","):
            add_gi(vols, cases, stage_seg_classes(args, b), key=f"gi_{b}")
    fb = fit_average_box(cases, train_ids)
    base = {b: np.mean([metrics(cases.loc[c], b, *predict_average_box(cases.loc[c], fb[b]))["iou"] for c in val_ids])
            if val_ids else np.nan for b in BOXES}
    todo = args.stages.split(",")

    pred, parents, done = {}, None, {}
    for box, li, parent in STAGES:
        if box in todo:
            model = train_stage(args, box, li, parent, vols, cases, train_ids, val_ids, parents, base[box],
                                out / box, device, done)
        elif not (out / box / "best.pt").exists():   # later stages not trained (yet): stop here
            print(f"no {box} model in {out / box}; cascade stops after {list(pred)}")
            return
        else:
            model = stage_model(args, parent).to(device)
            model.load_state_dict(torch.load(out / box / "best.pt", map_location=device)["model"])
        if not val_ids:
            continue
        pred[box] = predict_boxes(model, vols, val_ids, li, parents, device, args.tau, args.crop,
                                  stage_cases(args, parent, cases), args.context)
        pd.DataFrame([{"case_id": c, "lo_vox": "x".join(f"{v:g}" for v in pred[box][c][0]),
                       "hi_vox": "x".join(f"{v:g}" for v in pred[box][c][1]),
                       **metrics(cases.loc[c], box, *pred[box][c])} for c in val_ids]).round(4).to_csv(
            out / box / "val_stage_boxes.csv", index=False)
        done[box] = {"pred": pred[box], "tp": None if parent is None else predict_boxes(
            model, vols, val_ids, li, true_parents(cases, val_ids, parent), device, args.tau, args.crop,
            context=args.context)}
        parents = pred[box]
    if not val_ids:
        print(f"trained on all {len(train_ids)} train/val patients (no validation; last epoch kept): {out}")
        return

    rows = []
    for cid in val_ids:
        case = cases.loc[cid]
        bx = {b: pred[b][cid] for b in BOXES}
        for b in BOXES:
            rows.append({"case_id": cid, "rule": "sequential", "box": b, "fallback": False, **metrics(case, b, *bx[b]),
                         "lo_vox": "x".join(f"{v:g}" for v in bx[b][0]), "hi_vox": "x".join(f"{v:g}" for v in bx[b][1])})
        aff = nib.load(DATA / case.image).affine
        nib.save(nib.Nifti1Image(boxes_mask(vols[cid]["img"].shape, bx), aff), out / "val_pred" / f"case_{cid:03d}.nii.gz")
    vb = pd.DataFrame(rows)
    vb.round(4).to_csv(out / "val_boxes.csv", index=False)
    s = vb.groupby("box")[["iou", "pred_vol_ml", "gt_vol_ml"]].mean()
    print("sequential cascade, fold val: " + "  ".join(
        f"{b} IoU {s.loc[b, 'iou']:.3f} (size x{s.loc[b, 'pred_vol_ml'] / s.loc[b, 'gt_vol_ml']:.2f})" for b in BOXES))


if __name__ == "__main__":
    main()
