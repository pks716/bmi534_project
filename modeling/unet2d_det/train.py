"""
train.py - 2D / 2.5D MONAI UNet with a YOLO / FCOS-style anchor-free box head:
every pixel predicts, per box level (a40, a20, cecum), an objectness score and its
distances to the four box edges (detection.py). Same data, splits, augmentation,
schedule and 3D scoring as the box-segmentation model (../unet2d), so the two are
directly comparable.

  input       --context slices around slice k as channels, full slice at the stored
              1 x 1 mm in-plane resolution, padded to 448 x 464
  network     --arch unet: monai.networks.nets.UNet, base: channels (32, 64, 128, 256, 512),
              strides (2, 2, 2, 2), defaults; out_channels = 15 (3 levels x
              [objectness + 4 distances], 19 with --nested outside_in) - nothing else added
              --arch attention_unet: monai.networks.nets.AttentionUnet, same channels /
              strides, defaults (attention gates on the skip connections)
              --arch flexunet_effb0: monai.networks.nets.FlexibleUNet, ImageNet-pretrained
              EfficientNet-B0 encoder, default decoder; a 1-channel input is repeated to RGB
  positives   central region of each box (middle 50 % of width and height)
  loss        focal objectness + 2 x (1 - GIoU) + 1 x L1(distances / 32 mm)
  optimiser   AdamW lr 1e-3, weight decay --wd (1e-4); --warmup-epochs (1) linear warm-up,
              cosine to 1e-5 over --epochs; gradient-norm clip 1.0; mixed precision;
              optional EMA of the weights (--ema decay, 0 = off) - when on, validation,
              checkpoints and best.pt use the EMA weights; --ema-ramp T ramps the decay
              in as decay * (1 - exp(-step / T)) (YOLOv5), so early EMA weights are not
              dominated by the random initialisation (0 = constant decay)
  augment     nnU-Net 2D defaults (common/augment.py), no mirroring, rotation +-15;
              target boxes are recomputed from the transformed box mask
  epochs      up to 50, early stop after --patience = 15 epochs without improvement
              of the monitored score mean(a20 IoU, a40 IoU) on the fold's 18
              validation cases (3D, per patient); checkpoint every 5 epochs + best
  3D boxes    per slice: confidence + weighted-median box (top-64 pixels); across
              slices: confidence voting (3-slice median, tau = --tau) for depth,
              median of edges in-plane (detection.boxes_3d). --nested none: nesting
              measured only; --nested outside_in: a20 predicted inside a40 and the
              cecum inside a20 (detection.py), so nesting holds by construction

Output  <out>/ctx<C><tag>/fold_<k>/  config.json, train_log.csv, ckpt_ep005.pt ..., best.pt,
        val_boxes.csv, val_slices.csv (per-slice confidence / box / 2D IoU),
        val_pred/case_NNN.nii.gz (predicted nested boxes, for ITK-SNAP),
        training_curves.png

Example
  python train.py --context 1 --fold 0
  python train.py --context 1 --fold 0 --epochs 100 --warmup-epochs 5 --wd 1e-2 --ema 0.999 \
      --patience 100 --tag _100ep
"""
from __future__ import annotations

import argparse
import json
import math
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
from monai.networks.nets import AttentionUnet, BasicUNetPlusPlus, FlexibleUNet, SwinUNETR, UNet
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
MODELING = HERE.parent
sys.path.insert(0, str(MODELING / "common"))
sys.path.insert(0, str(HERE))
from augment import NNUNetAugment2D  
from data import SliceDataset, load_volumes, volume_batches  
from detection import LEVEL_NAMES, boxes_3d, decode_slices, detection_loss, out_channels  
from metrics import BOXES, DATA, fit_average_box, load_cases, metrics, predict_average_box 
import plots

INK, MUTED, SURFACE = plots.INK, plots.MUTED, plots.SURFACE


class GrayToRGB(torch.nn.Module):
    """Repeat a 1-channel input to 3 channels for an encoder pretrained on RGB images."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x)


class PadTo32(torch.nn.Module):
    """Zero-pad the slice to a multiple of 32 (SwinUNETR needs it; 448 x 464 -> 448 x 480) and crop
    the output back, so the network sees the same pixels at the same positions."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        y = self.net(torch.nn.functional.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)))
        return y[..., ph // 2: ph // 2 + h, pw // 2: pw // 2 + w]


def swin_unetr(in_ch: int, out_ch: int) -> torch.nn.Module:
    """monai SwinUNETR 2D (Swin transformer encoder, conv decoder), feature size 24, from scratch."""
    return PadTo32(SwinUNETR(in_channels=in_ch, out_channels=out_ch, feature_size=24, spatial_dims=2))


class DeepSupervisionOutputs(torch.nn.Module):
    """UNet++ with deep supervision (Zhou et al. 2018): in training, the list of the full-resolution
    outputs of the nested decoders X0,1..X0,4 (the loss is averaged over them); in eval, their mean
    (the paper's "accurate mode")."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        outs = self.net(x)
        return list(outs) if self.training else torch.stack(list(outs)).mean(0)


def unet_plus_plus(in_ch: int, out_ch: int) -> torch.nn.Module:
    """monai BasicUNetPlusPlus 2D (UNet++), defaults, with deep supervision."""
    return DeepSupervisionOutputs(BasicUNetPlusPlus(spatial_dims=2, in_channels=in_ch, out_channels=out_ch,
                                                    deep_supervision=True))


class NnUNetDeepSupervision(torch.nn.Module):
    """nnU-Net v2 PlainConvUNet with deep supervision. The slice is zero-padded at the bottom / right to a
    multiple of 64 (6 poolings). Training: the list of decoder outputs, full resolution first, still padded
    (the loss pads and downsamples its targets to match). Eval: the full-resolution output cropped back to the
    input size, so decoding is unchanged."""

    def __init__(self, net: torch.nn.Module, multiple: int = 64):
        super().__init__()
        self.net, self.multiple = net, multiple

    def forward(self, x):
        h, w = x.shape[-2:]
        x = torch.nn.functional.pad(x, (0, (-w) % self.multiple, 0, (-h) % self.multiple))
        self.net.decoder.deep_supervision = self.training
        y = self.net(x)
        return list(y) if self.training else y[..., :h, :w]


def nnunet_2d(in_ch: int, out_ch: int) -> torch.nn.Module:
    """The network nnU-Net v2 planned for this data in 2d (nnunet_baseline/nnUNet_preprocessed/.../nnUNetPlans.json:
    PlainConvUNet, 7 stages, features 32-64-128-256-512-512-512, 3x3 convs, 2 per stage, instance norm,
    LeakyReLU, conv bias), He initialisation as in nnU-Net, deep supervision on (see NnUNetDeepSupervision)."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    from dynamic_network_architectures.initialization.weight_init import InitWeights_He
    net = PlainConvUNet(input_channels=in_ch, n_stages=7, features_per_stage=[32, 64, 128, 256, 512, 512, 512],
                        conv_op=torch.nn.Conv2d, kernel_sizes=[[3, 3]] * 7, strides=[[1, 1]] + [[2, 2]] * 6,
                        n_conv_per_stage=[2] * 7, num_classes=out_ch, n_conv_per_stage_decoder=[2] * 6,
                        conv_bias=True, norm_op=torch.nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
                        dropout_op=None, dropout_op_kwargs=None, nonlin=torch.nn.LeakyReLU,
                        nonlin_kwargs={"inplace": True}, deep_supervision=True)
    net.apply(InitWeights_He(1e-2))
    return NnUNetDeepSupervision(net)


def build_model(context: int, nested: bool = False, arch: str = "unet") -> torch.nn.Module:
    if arch == "nnunet2d":
        return nnunet_2d(context, out_channels(nested))
    if arch == "unetpp":
        return unet_plus_plus(context, out_channels(nested))
    if arch == "swinunetr":
        return swin_unetr(context, out_channels(nested))
    if arch == "flexunet_effb0":
        net = FlexibleUNet(in_channels=max(context, 3), out_channels=out_channels(nested), backbone="efficientnet-b0",
                           pretrained=True, spatial_dims=2)
        return GrayToRGB(net) if context == 1 else net
    net = {"unet": UNet, "attention_unet": AttentionUnet}[arch]
    return net(spatial_dims=2, in_channels=context, out_channels=out_channels(nested),
               channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2))


@torch.no_grad()
def predict_raw_slices(models, v: dict, context: int, device, batch=16, nested=False):
    """Per-slice confidence (Z, 3) and boxes (Z, 3, 4) for one volume; outputs of
    several models are averaged before decoding (ensemble)."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    for m in models:
        m.eval()
    xb = volume_batches(v, context)
    X, Y, Z = v["img"].shape
    confs, boxes = [], []
    for s in range(0, Z, batch):
        x = xb[s:s + batch].to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            raw = torch.stack([m(x).float() for m in models]).mean(0)
        c, b = decode_slices(raw, X, Y, nested)
        confs.append(c.cpu().numpy())
        boxes.append(b.cpu().numpy())
    return np.concatenate(confs), np.concatenate(boxes)


def score_case(case, conf, sboxes, tau=0.5, nested=False):
    bx = boxes_3d(conf, sboxes, tau, nested)
    rows = [{"box": b, "fallback": False, **metrics(case, b, *bx[b])} for b in BOXES]
    return rows, bx


def slice_table(case, conf, sboxes):
    """Per slice and level: confidence, predicted 2D box, in-box truth, 2D IoU on in-box slices."""
    rows = []
    for li, b in enumerate(LEVEL_NAMES):
        lo, hi = case[f"{b}_lo"], case[f"{b}_hi"]
        for z in range(conf.shape[0]):
            inbox = lo[2] <= z < hi[2]
            p = sboxes[z, li]
            iw = max(0.0, min(p[1], hi[0]) - max(p[0], lo[0]))
            ih = max(0.0, min(p[3], hi[1]) - max(p[2], lo[1]))
            inter = iw * ih
            union = (p[1] - p[0]) * (p[3] - p[2]) + (hi[0] - lo[0]) * (hi[1] - lo[1]) - inter
            rows.append({"box": b, "z": z, "conf": float(conf[z, li]), "in_box": bool(inbox),
                         "iou2d": inter / union if (inbox and union > 0) else np.nan})
    return rows


def lr_lambda(total_steps, warm_steps, lr, lr_min):
    def f(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        t = (step - warm_steps) / max(total_steps - warm_steps, 1)
        return (lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * min(t, 1.0)))) / lr
    return f


def ema_avg_fn(decay: float, ramp: float):
    """multi_avg_fn for AveragedModel: EMA with the decay ramped in over ~ramp steps."""
    def f(avg, cur, n):
        d = decay * (1 - math.exp(-float(n) / ramp)) if ramp > 0 else decay
        if torch.is_floating_point(avg[0]):
            torch._foreach_lerp_(avg, cur, 1 - d)
        else:  # integer buffers (BatchNorm num_batches_tracked): take the current value
            for a, c in zip(avg, cur):
                a.copy_(c)
    return f


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.augment.reseed(info.seed % 2 ** 32)


def boxes_mask(shape, bx) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for val, name in ((1, "a40"), (2, "a20"), (3, "cecum")):
        lo, hi = np.floor(bx[name][0]).astype(int), np.ceil(bx[name][1]).astype(int)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, shape)
        m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = val
    return m


def curves_figure(log: pd.DataFrame, best_epoch: int, out: Path, baseline: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor=SURFACE)
    axes[0].plot(log.epoch, log.train_loss, color=plots.BOX_COLORS["a40"], lw=2, label="train loss")
    axes[0].plot(log.epoch, log.val_loss, color=plots.BOX_COLORS["a20"], lw=2, label="validation loss")
    for part, ls in (("obj", ":"), ("giou", "--")):
        axes[0].plot(log.epoch, log[f"val_{part}"], color=plots.BOX_COLORS["a20"], lw=1, ls=ls, label=f"val {part} part")
        axes[0].plot(log.epoch, log[f"train_{part}"], color=plots.BOX_COLORS["a40"], lw=1, ls=ls, label=f"train {part} part")
    axes[0].set_title("Loss (focal objectness + GIoU + L1)", fontsize=10, color=INK, loc="left")
    for b in BOXES:
        axes[1].plot(log.epoch, log[f"val_iou_{b}"], color=plots.BOX_COLORS[b], lw=2, label=f"{b} box IoU")
        axes[1].axhline(baseline[b], color=plots.BOX_COLORS[b], lw=1, ls=":")
    axes[1].plot(log.epoch, log.monitor, color=INK, lw=1.2, ls="--", label="monitored: mean(a20, a40)")
    axes[1].set_title("Validation 3D IoU per epoch (dotted = average-box baseline, this fold)", fontsize=10,
                      color=INK, loc="left")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.axvline(best_epoch, color=MUTED, lw=0.8, ls=":")
        ax.set_xlabel("epoch", fontsize=8, color=MUTED)
        ax.legend(fontsize=7, frameon=False)
        plots.style(ax)
    fig.savefig(out / "training_curves.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context", type=int, default=1, choices=[1, 3, 5])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights per step (0 = off)")
    ap.add_argument("--ema-ramp", type=float, default=0.0, help="EMA decay ramp-in steps (0 = constant decay)")
    ap.add_argument("--arch", default="unet", choices=["unet", "attention_unet", "flexunet_effb0", "swinunetr", "unetpp", "nnunet2d"])
    ap.add_argument("--nested", default="none", choices=["none", "outside_in"],
                    help="outside_in: a40, then a20 inside a40, then cecum inside a20")
    ap.add_argument("--tag", default="", help="run-folder suffix: <out>/ctx<C><tag>/fold_<k>")
    ap.add_argument("--tau", type=float, default=0.5, help="slice-voting threshold on the confidence profile")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    out = args.out / f"ctx{args.context}{args.tag}" / f"fold_{args.fold}"
    (out / "val_pred").mkdir(parents=True, exist_ok=True)
    nested = args.nested == "outside_in"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    splits = json.load(open(MODELING / "splits" / "splits.json"))
    fold = splits["folds"][args.fold]
    train_ids, val_ids = fold["train"], fold["val"]
    assert not set(train_ids) & set(val_ids) and not set(splits["test"]) & set(train_ids + val_ids)
    cases = load_cases()
    vols = load_volumes(cases, train_ids + val_ids)
    fb = fit_average_box(cases, train_ids)
    base_iou = {b: np.mean([metrics(cases.loc[c], b, *predict_average_box(cases.loc[c], fb[b]))["iou"]
                            for c in val_ids]) for b in BOXES}
    json.dump({**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "train_ids": train_ids, "val_ids": val_ids, "baseline_val_iou": base_iou,
               "network": (f"monai FlexibleUNet 2D, pretrained efficientnet-b0, out {out_channels(nested)}"
                           if args.arch == "flexunet_effb0" else
                           f"monai {'AttentionUnet' if args.arch == 'attention_unet' else 'UNet'} 2D, channels "
                           f"(32,64,128,256,512), strides (2,2,2,2), defaults, out {out_channels(nested)}"),
               "head": "anchor-free: objectness + 4 edge distances per level, central-50% positives"
                       + ("; outside-in nesting: a20 / cecum as softmax fractions of the parent box" if nested else ""),
               "loss": "focal + 2*(1-GIoU) + L1/32", "augment": "nnU-Net 2D defaults, no mirroring, rotation +-15 deg"},
              open(out / "config.json", "w"), indent=2)

    train_ds = SliceDataset(vols, train_ids, args.context, NNUNetAugment2D(rng=np.random.default_rng(args.seed)))
    val_ds = SliceDataset(vols, val_ids, args.context, None)
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                    worker_init_fn=worker_init, persistent_workers=True, pin_memory=True)
    vdl = DataLoader(val_ds, batch_size=args.batch * 2, shuffle=False, num_workers=4)

    model = build_model(args.context, nested, args.arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(len(dl) * args.epochs, len(dl) * args.warmup_epochs,
                                                                   args.lr, args.lr_min))
    ema = (torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=ema_avg_fn(args.ema, args.ema_ramp),
                                               use_buffers=True) if args.ema > 0 else None)
    net = ema.module if ema is not None else model   # the weights that are validated and saved
    scaler = torch.amp.GradScaler()
    print(f"det ctx{args.context} fold {args.fold}: train {len(train_ids)} cases / {len(train_ds)} slices, "
          f"val {len(val_ids)}, {len(dl)} steps/epoch, params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    print("average-box baseline on this fold's val: " + "  ".join(f"{b} {v:.3f}" for b, v in base_iou.items()))

    log, best, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        parts = {"total": [], "obj": [], "giou": [], "l1": []}
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                raw = model(x)
            ls = detection_loss(raw, y, nested)
            scaler.scale(ls["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            for k in parts:
                parts[k].append(float(ls[k].detach()))
        net.eval()
        vparts = {"total": [], "obj": [], "giou": [], "l1": []}
        with torch.no_grad():
            for x, y in vdl:
                with torch.autocast("cuda", dtype=torch.float16):
                    raw = net(x.to(device))
                ls = detection_loss(raw, y.to(device), nested)
                for k in vparts:
                    vparts[k].append(float(ls[k].detach()))
        rows = []
        for cid in val_ids:
            conf, sb = predict_raw_slices(net, vols[cid], args.context, device, nested=nested)
            r, _ = score_case(cases.loc[cid], conf, sb, args.tau, nested)
            rows += [{"case_id": cid, **x} for x in r]
        vm = pd.DataFrame(rows)
        iou = vm.groupby("box").iou.mean()
        monitor = float((iou["a20"] + iou["a40"]) / 2)
        improved = monitor > best
        if improved:
            best, best_epoch = monitor, epoch
            torch.save({"model": net.state_dict(), "epoch": epoch, "monitor": monitor}, out / "best.pt")
        if epoch % args.ckpt_every == 0:
            torch.save({"model": net.state_dict(), "epoch": epoch, "monitor": monitor}, out / f"ckpt_ep{epoch:03d}.pt")
        log.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"],
                    "train_loss": np.mean(parts["total"]), "val_loss": np.mean(vparts["total"]),
                    **{f"train_{k}": np.mean(parts[k]) for k in ("obj", "giou", "l1")},
                    **{f"val_{k}": np.mean(vparts[k]) for k in ("obj", "giou", "l1")},
                    **{f"val_iou_{b}": iou[b] for b in BOXES},
                    **{f"val_cecum_cov_{b}": vm[vm.box == b].cecum_coverage.mean() for b in BOXES},
                    "monitor": monitor, "best": best, "seconds": round(time.time() - t0, 1)})
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        print(f"ep {epoch:3d}  loss {np.mean(parts['total']):.3f}/{np.mean(vparts['total']):.3f}  "
              f"IoU cecum {iou['cecum']:.3f} a20 {iou['a20']:.3f} a40 {iou['a40']:.3f}  mon {monitor:.3f}"
              f"{' *' if improved else ''}  {time.time() - t0:.0f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (best {best:.3f} at epoch {best_epoch})")
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    rows, srows = [], []
    for cid in val_ids:
        case = cases.loc[cid]
        conf, sb = predict_raw_slices(model, vols[cid], args.context, device, nested=nested)
        r, bx = score_case(case, conf, sb, args.tau, nested)
        for x in r:
            b = x["box"]
            rows.append({"case_id": cid, "rule": "det-vote", **x, "lo_vox": "x".join(f"{v:g}" for v in bx[b][0]),
                         "hi_vox": "x".join(f"{v:g}" for v in bx[b][1])})
        srows += [{"case_id": cid, **s} for s in slice_table(case, conf, sb)]
        aff = nib.load(DATA / case.image).affine
        nib.save(nib.Nifti1Image(boxes_mask(vols[cid]["img"].shape, bx), aff), out / "val_pred" / f"case_{cid:03d}.nii.gz")
    pd.DataFrame(rows).round(4).to_csv(out / "val_boxes.csv", index=False)
    pd.DataFrame(srows).round(4).to_csv(out / "val_slices.csv", index=False)
    curves_figure(pd.DataFrame(log), best_epoch, out, base_iou)
    vb = pd.DataFrame(rows).groupby("box")[["iou", "pred_vol_ml", "gt_vol_ml"]].mean()
    print(f"best epoch {best_epoch}: " + "  ".join(
        f"{b} IoU {vb.loc[b, 'iou']:.3f} (size x{vb.loc[b, 'pred_vol_ml'] / vb.loc[b, 'gt_vol_ml']:.2f})" for b in BOXES))


if __name__ == "__main__":
    main()
