#!/usr/bin/env python3
import os
import glob
import sys
import argparse

import numpy as np
import torch
import segmentation_models_pytorch as smp

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

MODEL_CKPT = "best_model.pth"
DATA_DIR   = "/mnt/Gabriel/Ortofoto/deforest/images"
INIT_THR   = 0.5

def make_rgb(patch):
    C, H, W = patch.shape
    img = patch[:3]
    if C < 3:
        img = np.concatenate([img[0:1]]*3, axis=0)
    rgb = np.stack([
        ((b - b.min())/(b.max()-b.min())*255).astype(np.uint8)
        for b in img
    ], axis=-1)
    return rgb

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    mtype  = ckpt["model_type"]
    enc    = ckpt["encoder_name"]
    weights= ckpt.get("encoder_weights", None)
    fac = {
        "deeplabv3+": lambda: smp.DeepLabV3Plus(encoder_name=enc, encoder_weights=weights, classes=1, activation=None),
        "fpn":        lambda: smp.FPN(       encoder_name=enc, encoder_weights=weights, classes=1, activation=None),
        "unet":       lambda: smp.Unet(      encoder_name=enc, encoder_weights=weights, classes=1, activation=None),
    }
    if mtype not in fac:
        raise ValueError(f"Unknown model_type `{mtype}` in checkpoint")
    model = fac[mtype]()
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=MODEL_CKPT)
    p.add_argument("--data_dir",   default=DATA_DIR)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(args.checkpoint, device)

    img_paths = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
    if not img_paths:
        print("No .npy files found in", args.data_dir); sys.exit(1)

    idx = 0
    thr = INIT_THR

    fig, (ax_img, ax_mask) = plt.subplots(1,2, figsize=(10,5))
    plt.subplots_adjust(bottom=0.15)
    ax_slider = plt.axes([0.25, 0.05, 0.50, 0.03])
    slider = Slider(ax_slider, 'Threshold', 0.0, 1.0, valinit=INIT_THR)

    def render(i, thr_val):
        ax_img.clear(); ax_mask.clear()
        patch = np.load(img_paths[i]).astype(np.float32)
        if patch.max()>1: patch /= 255.0
        ax_img.imshow(make_rgb(patch))
        ax_img.set_title(f"Patch {i+1}/{len(img_paths)}")
        ax_img.axis("off")

        inp  = torch.from_numpy(patch).unsqueeze(0).to(device)
        with torch.no_grad():
            out  = model(inp)
            prob = torch.sigmoid(out)[0,0].cpu().numpy()
        mask = (prob > thr_val).astype(np.uint8)
        ax_mask.imshow(mask, cmap="gray")
        ax_mask.set_title(f"Mask @ thr={thr_val:.2f}")
        ax_mask.axis("off")
        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal idx
        if event.key=="right":
            idx = (idx+1)%len(img_paths); render(idx, thr)
        elif event.key=="left":
            idx = (idx-1)%len(img_paths); render(idx, thr)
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

if __name__=="__main__":
    main()
