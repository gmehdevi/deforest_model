#!/usr/bin/env python3

import os
import sys
import glob
import argparse
import configparser
import random

import numpy as np
import torch
import segmentation_models_pytorch as smp

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from torchvision import transforms
from PIL import Image

MODEL_CKPT = "./unet_ft_enb7_dt_sa.pth"
DATA_DIR   = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/deforest_semi_automatic/images"
MASK_DIR   = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/deforest_semi_automatic/masks"  # or None
IMAGE_SIZE = 256
INIT_THR   = 0.5

def make_rgb(patch: np.ndarray) -> np.ndarray:
    C, H, W = patch.shape
    bands = patch[:3]
    if C < 3:
        bands = np.concatenate([bands[0:1]] * 3, axis=0)
    rgb = np.stack([
        (b).astype(np.uint8)
        for b in bands
    ], axis=-1)
    return rgb

def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    mtype   = ckpt["model_type"]
    enc     = ckpt["encoder_name"]
    weights = ckpt.get("encoder_weights", None)

    factories = {
        "deeplabv3+": lambda: smp.DeepLabV3Plus(
            encoder_name=enc, encoder_weights=weights,
            classes=1, activation=None
        ),
        "fpn": lambda: smp.FPN(
            encoder_name=enc, encoder_weights=weights,
            classes=1, activation=None
        ),
        "unet": lambda: smp.Unet(
            encoder_name=enc, encoder_weights=weights,
            classes=1, activation=None
        ),
    }
    if mtype not in factories:
        raise ValueError(f"Unknown model_type `{mtype}` in checkpoint")
    model = factories[mtype]()
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()

def prepare_patch(path: str, size: int) -> torch.Tensor:
    arr = np.load(path)
    img = np.moveaxis(arr, 0, -1)  # HWC
    pil = Image.fromarray(img.astype(np.uint8)).resize((size, size), Image.BILINEAR)
    arr2 = np.array(pil).astype(np.float32)
    return transforms.ToTensor()(arr2)  # C×H×W


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=MODEL_CKPT)
    p.add_argument("--data_dir",   default=DATA_DIR)
    p.add_argument("--mask_dir",   default=MASK_DIR)
    args = p.parse_args()

    size = IMAGE_SIZE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(args.checkpoint, device)

    img_paths = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
    if not img_paths:
        print("No .npy files found in", args.data_dir); sys.exit(1)

    mask_paths = None
    if args.mask_dir:
        mp = sorted(glob.glob(os.path.join(args.mask_dir, "*.npy")))
        if len(mp) == len(img_paths):
            mask_paths = mp
        else:
            print("Warning: mask_dir length differs; ignoring masks.")

    base = 1 + (mask_paths is not None) + 1 + 2  # img + maybe label + pred + 2 overlays
    fig, axes = plt.subplots(1, base, figsize=(4*base, 4))
    axs = list(axes) if isinstance(axes, np.ndarray) else [axes]
    idx_ax = 0
    ax_img = axs[idx_ax]; idx_ax += 1
    ax_label = None
    if mask_paths:
        ax_label = axs[idx_ax]; idx_ax += 1
    ax_pred = axs[idx_ax]; idx_ax += 1
    ax_cover = axs[idx_ax]; idx_ax += 1
    ax_back = axs[idx_ax]

    plt.subplots_adjust(bottom=0.15)
    ax_sl = plt.axes([0.25, 0.05, 0.50, 0.03])
    slider = Slider(ax_sl, "Threshold", 0.0, 1.0, valinit=INIT_THR)

    idx, thr = 0, INIT_THR

    def render(i, thr_val):
        ax_img.cla(); ax_pred.cla(); ax_cover.cla(); ax_back.cla()
        if ax_label: ax_label.cla()

        tensor = prepare_patch(img_paths[i], size)
        patch = tensor.cpu().numpy()
        ax_img.imshow(make_rgb(patch))
        ax_img.set_title("Image"); ax_img.axis("off")

        if mask_paths:
            lbl = np.load(mask_paths[i]).astype(np.uint8)
            ax_label.imshow(lbl, cmap="gray")
            ax_label.set_title("Label"); ax_label.axis("off")

        inp = tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            out  = model(inp)
            prob = torch.sigmoid(out)[0,0].cpu().numpy()
        pred = (prob > thr_val).astype(np.uint8)
        ax_pred.imshow(pred, cmap="gray")
        ax_pred.set_title("Pred"); ax_pred.axis("off")

        covered = (patch * pred[np.newaxis, ...]).astype(np.uint8)
        ax_cover.imshow(make_rgb(covered))
        ax_cover.set_title("Cover"); ax_cover.axis("off")

        back = (patch * (1-pred)[np.newaxis, ...]).astype(np.uint8)
        ax_back.imshow(make_rgb(back))
        ax_back.set_title("Background"); ax_back.axis("off")

        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal idx
        if event.key=="right":
            idx=(idx+1)%len(img_paths); render(idx, thr)
        elif event.key=="left":
            idx=(idx-1)%len(img_paths); render(idx, thr)
        elif event.key in ("escape","q"):
            plt.close(fig)

    def on_slider(val):
        nonlocal thr
        thr = val
        render(idx, thr)

    fig.canvas.mpl_connect("key_press_event", on_key)
    slider.on_changed(on_slider)

    render(idx, thr)
    plt.show()


if __name__ == "__main__":
    main()
