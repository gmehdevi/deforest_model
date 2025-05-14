#!/usr/bin/env python3
"""
Predict a binary deforestation mask raster from a large GeoTIFF
by sliding a trained segmentation model over it in patches.
"""

import os
import sys
import argparse
import configparser

import torch
import numpy as np
import rasterio
from rasterio.windows import Window
import segmentation_models_pytorch as smp
from scipy.ndimage import binary_closing, gaussian_filter
from skimage.morphology import remove_small_objects
from torchvision.transforms import ToTensor
from PIL import Image
from tqdm import tqdm

MODEL_CHECKPOINT   = "dl_ft_tversky_nds.pth"
RASTER_IN          = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/mosaics/mosaic_7.tif"
OUT_MASK_TIF       = "./pred_mask_dl_ft_tversky_nds.tif"
PATCH_SIZE         = 256
OVERLAP            = 0
THRESHOLD          = 0.95
MIN_REGION_PIXELS  = 100000
CLOSING_SIZE       = 5

BLUR_ENABLED       = False
BLUR_SIGMA         = 3


def get_model_from_ckpt(ckpt: dict) -> torch.nn.Module:
    mtype   = ckpt["model_type"]
    enc     = ckpt["encoder_name"]
    weights = ckpt.get("encoder_weights", None)
    builders = {
        "deeplabv3+": lambda: smp.DeepLabV3Plus(
            encoder_name=enc, encoder_weights=weights, classes=1, activation=None
        ),
        "fpn":       lambda: smp.FPN(
            encoder_name=enc, encoder_weights=weights, classes=1, activation=None
        ),
        "unet":      lambda: smp.Unet(
            encoder_name=enc, encoder_weights=weights, classes=1, activation=None
        ),
    }
    if mtype not in builders:
        raise ValueError(f"Unknown model_type `{mtype}` in checkpoint")
    model = builders[mtype]()
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def main():
    p = argparse.ArgumentParser(
        description="Raster-wise prediction of deforestation mask using a trained model."
    )
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT,
                   help="Path to the .pth checkpoint")
    p.add_argument("--raster",     default=RASTER_IN,
                   help="Input GeoTIFF")
    p.add_argument("--out_mask",   default=OUT_MASK_TIF,
                   help="Output binary mask GeoTIFF")
    p.add_argument("--patch_size", type=int, default=PATCH_SIZE,
                   help="Size (in px) of each square patch")
    p.add_argument("--overlap",    type=float, default=OVERLAP,
                   help="Fractional overlap [0–1)")
    p.add_argument("--threshold",  type=float, default=THRESHOLD,
                   help="Probability threshold for binarization")
    p.add_argument("--min_region", type=int, default=MIN_REGION_PIXELS,
                   help="Drop connected components smaller than this (px)")
    p.add_argument("--closing",    type=int, default=CLOSING_SIZE,
                   help="Structuring element size for binary closing")
    args = p.parse_args()

    cfg = configparser.ConfigParser()
    cfg.read("config.ini")
    size = cfg["DEFAULT"].getint("image_size")

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt      = torch.load(args.checkpoint, map_location=device)
    model     = get_model_from_ckpt(ckpt).to(device).eval()
    to_tensor = ToTensor()

    with rasterio.open(args.raster) as src:
        height, width = src.height, src.width
        profile       = src.profile.copy()

        prob_sum = np.zeros((height, width), dtype=np.float32)
        count    = np.zeros((height, width), dtype=np.uint16)

        stride = max(1, int(args.patch_size * (1 - args.overlap)))
        rows = list(range(0, height - args.patch_size + 1, stride))
        if rows[-1] != height - args.patch_size:
            rows.append(height - args.patch_size)
        cols = list(range(0, width  - args.patch_size + 1, stride))
        if cols[-1] != width - args.patch_size:
            cols.append(width - args.patch_size)

        coords = [(r, c) for r in rows for c in cols]

        for idx, (r, c) in enumerate(tqdm(coords, desc="Patching", total=len(coords)), start=1):
            window    = Window(c, r, args.patch_size, args.patch_size)
            raw_patch = src.read(window=window)  # (bands, H, W)

            if np.all(raw_patch == 0):
                continue

            if BLUR_ENABLED and BLUR_SIGMA > 0:
                raw_patch = gaussian_filter(
                    raw_patch.astype(np.float32),
                    sigma=(0, BLUR_SIGMA, BLUR_SIGMA),
                )
                raw_patch = np.clip(raw_patch, 0, 255).astype(np.uint8)
            else:
                raw_patch = raw_patch.astype(np.uint8)

            img_hwc = np.moveaxis(raw_patch, 0, -1)  # CHW to HWC
            pil     = Image.fromarray(img_hwc).resize(
                          (args.patch_size, args.patch_size),
                          Image.BILINEAR
                      )
            arr     = np.array(pil).astype(np.float32)
            inp     = to_tensor(arr).unsqueeze(0).to(device)
            # ───────────────────────────────────────────────────────────────

            with torch.no_grad():
                out  = model(inp)
                prob = torch.sigmoid(out)[0, 0].cpu().numpy()

            prob_sum[r:r+args.patch_size, c:c+args.patch_size] += prob
            count   [r:r+args.patch_size, c:c+args.patch_size] += 1

        avg_prob    = prob_sum / np.maximum(count, 1)
        mask_bin    = avg_prob > args.threshold
        struct      = np.ones((args.closing, args.closing), dtype=bool)
        mask_closed = binary_closing(mask_bin, structure=struct)
        mask_clean  = remove_small_objects(mask_closed, min_size=args.min_region)

        profile.update({
            "driver": "GTiff",
            "count":  1,
            "dtype":  rasterio.uint8,
            "nodata": 255,
        })

    os.makedirs(os.path.dirname(args.out_mask) or ".", exist_ok=True)
    with rasterio.open(args.out_mask, "w", **profile) as dst:
        dst.write(mask_clean.astype(np.uint8), 1)

    print(f"Saved binary mask raster to {args.out_mask}")


if __name__ == "__main__":
    main()
