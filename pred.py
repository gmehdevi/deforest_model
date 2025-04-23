#!/usr/bin/env python3
"""
predict.py

Run a trained segmentation model (DeepLabV3+, FPN or U-Net via SMP) on a GeoTIFF,
stitch overlapping patch predictions into a single mask, vectorize into a continuous
polygon, and export as a Shapefile—with a tqdm patch‐level progress bar.
"""

import os
import sys
import argparse
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes
from shapely.geometry import shape
import geopandas as gpd
import segmentation_models_pytorch as smp
from tqdm import tqdm

# ─── GLOBAL DEFAULTS ─────────────────────────────────────────────────────────
MODEL_CHECKPOINT = "best_model.pth"
RASTER_IN        = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"
OUT_SHAPEFILE    = "./output.shp"
PATCH_SIZE       = 256
OVERLAP          = 0.5
THRESHOLD        = 0.25
# ─────────────────────────────────────────────────────────────────────────────

def get_model_from_ckpt(ckpt):
    """Reconstruct the SMP model from checkpoint metadata."""
    mtype   = ckpt['model_type']
    enc     = ckpt['encoder_name']
    weights = ckpt['encoder_weights']
    factory = {
        'deeplabv3+': lambda: smp.DeepLabV3Plus(
            encoder_name=enc, encoder_weights=weights,
            classes=1, activation=None),
        'fpn': lambda: smp.FPN(
            encoder_name=enc, encoder_weights=weights,
            classes=1, activation=None),
        'unet': lambda: smp.Unet(
            encoder_name=enc, encoder_weights=weights,
            classes=1, activation=None),
    }
    if mtype not in factory:
        raise ValueError(f"Unknown model_type `{mtype}` in checkpoint")
    model = factory[mtype]()
    model.load_state_dict(ckpt['model_state_dict'])
    return model

def main():
    p = argparse.ArgumentParser(description="Inference → shapefile with progress bar")
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT,
                   help="Path to .pth checkpoint")
    p.add_argument("--raster",     default=RASTER_IN,
                   help="Input GeoTIFF")
    p.add_argument("--out_shp",    default=OUT_SHAPEFILE,
                   help="Output Shapefile of deforested area")
    p.add_argument("--patch_size", type=int,   default=PATCH_SIZE)
    p.add_argument("--overlap",    type=float, default=OVERLAP,
                   help="Fraction [0-1) of patch overlap")
    p.add_argument("--threshold",  type=float, default=THRESHOLD,
                   help="Prediction threshold for binarization")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- LOAD CHECKPOINT & MODEL ---
    print("Loading model checkpoint...")
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model = get_model_from_ckpt(ckpt).to(device).eval()

    # --- OPEN RASTER & PREPARE OUTPUT MASK ---
    print("Opening raster and preparing inference...")
    with rasterio.open(args.raster) as src:
        height, width = src.height, src.width
        transform     = src.transform
        mask_full     = np.zeros((height, width), dtype=np.uint8)

        stride = max(1, int(args.patch_size * (1 - args.overlap)))
        rows   = list(range(0, height - args.patch_size + 1, stride))
        cols   = list(range(0, width  - args.patch_size + 1, stride))
        total  = len(rows) * len(cols)

        # patch‐level progress bar
        for r, c in tqdm([(r,c) for r in rows for c in cols],
                         desc="Patches", total=total):
            window = Window(c, r, args.patch_size, args.patch_size)
            patch  = src.read(window=window)
            inp    = torch.from_numpy(patch.astype(np.float32)/255.0)\
                          .unsqueeze(0).to(device)
            with torch.no_grad():
                out  = model(inp)
                prob = torch.sigmoid(out)[0,0].cpu().numpy()
            binarized = (prob > args.threshold).astype(np.uint8)
            mask_full[r:r+args.patch_size, c:c+args.patch_size] |= binarized

    # --- VECTORIZE & SAVE SHAPEFILE ---
    print("Vectorizing mask and saving shapefile...")
    shapes_gen = shapes(mask_full, transform=transform)
    geoms      = [shape(geom) for geom, v in shapes_gen if v==1]
    if not geoms:
        print("‼️ No deforested area predicted.")
        sys.exit(0)

    merged = gpd.GeoSeries(geoms).unary_union
    gdf    = gpd.GeoDataFrame({"geometry":[merged]}, crs=src.crs)
    os.makedirs(os.path.dirname(args.out_shp), exist_ok=True)
    gdf.to_file(args.out_shp)

    print("✅  Written deforestation polygon to", args.out_shp)


if __name__ == "__main__":
    main()
