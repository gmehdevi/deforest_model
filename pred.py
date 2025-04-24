#!/usr/bin/env python3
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

MODEL_CHECKPOINT = "best_model.pth"
RASTER_IN        = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"
OUT_SHAPEFILE    = "./output.shp"
PATCH_SIZE       = 256
OVERLAP          = 0.5
THRESHOLD        = 0.5

def get_model_from_ckpt(ckpt):
    mtype   = ckpt["model_type"]
    enc     = ckpt["encoder_name"]
    weights = ckpt.get("encoder_weights", None)
    models = {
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
    if mtype not in models:
        raise ValueError(f"Unknown model_type `{mtype}` in checkpoint")
    model = models[mtype]()
    model.load_state_dict(ckpt["model_state_dict"])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    parser.add_argument("--raster",     default=RASTER_IN)
    parser.add_argument("--out_shp",    default=OUT_SHAPEFILE)
    parser.add_argument("--patch_size", type=int,   default=PATCH_SIZE)
    parser.add_argument("--overlap",    type=float, default=OVERLAP)
    parser.add_argument("--threshold",  type=float, default=THRESHOLD)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(args.checkpoint, map_location=device)
    model  = get_model_from_ckpt(ckpt).to(device).eval()

    with rasterio.open(args.raster) as src:
        height, width = src.height, src.width
        transform     = src.transform
        mask_full     = np.zeros((height, width), dtype=np.uint8)

        stride = max(1, int(args.patch_size * (1 - args.overlap)))

        rows = list(range(0, height - args.patch_size + 1, stride))
        if rows[-1] != height - args.patch_size:
            rows.append(height - args.patch_size)
        cols = list(range(0, width  - args.patch_size + 1, stride))
        if cols[-1] != width - args.patch_size:
            cols.append(width - args.patch_size)

        total = len(rows) * len(cols)
        for r, c in tqdm([(r, c) for r in rows for c in cols],
                         desc="Patches", total=total):
            window = Window(c, r, args.patch_size, args.patch_size)
            patch  = src.read(window=window).astype(np.float32) / 255.0
            inp    = torch.from_numpy(patch).unsqueeze(0).to(device)

            with torch.no_grad():
                out  = model(inp)
                prob = torch.sigmoid(out)[0, 0].cpu().numpy()

            binarized = (prob > args.threshold).astype(np.uint8)
            mask_full[r:r+args.patch_size, c:c+args.patch_size] |= binarized

    shapes_gen = shapes(mask_full, transform=transform)
    geoms = [shape(geom) for geom, v in shapes_gen if v == 1]
    if not geoms:
        print("No deforested area predicted.")
        sys.exit(0)

    merged = gpd.GeoSeries(geoms).unary_union
    gdf    = gpd.GeoDataFrame({"geometry": [merged]}, crs=src.crs)
    os.makedirs(os.path.dirname(args.out_shp) or ".", exist_ok=True)
    gdf.to_file(args.out_shp)
    print("Saved deforestation polygon to", args.out_shp)

if __name__ == "__main__":
    main()
