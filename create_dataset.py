#!/usr/bin/env python3
import os
import argparse
import csv
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box as sbox
from shapely.ops import unary_union
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

# ─── GLOBAL CONSTANTS ─────────────────────────────────────────────────────────
RASTER_PATH      = "/mnt/Gabriel/Ortofoto/mosaic.tif"
VECTOR_PATH      = "~/train.gpkg"
OUTPUT_IMG_DIR   = "/mnt/Gabriel/Ortofoto/deforest/images"
OUTPUT_MASK_DIR  = "/mnt/Gabriel/Ortofoto/deforest/masks"
CRS              = "EPSG:5514"
PATCH_SIZE       = 128
OVERLAP          = 0.5
BLUR_ENABLED     = False   # ← flip to True to blur
BLUR_SIGMA       = 10
MIN_MASK_PIXELS  = 0       # unchanged
# ─────────────────────────────────────────────────────────────────────────────

def contrast_stretch(band):
    mn, mx = band.min(), band.max()
    if mx <= mn:
        return np.zeros_like(band, dtype=np.uint8)
    stretched = (band - mn) / (mx - mn) * 255.0
    return stretched.astype(np.uint8)

def save_png_patch(img_patch, mask_patch, pid, img_out_dir, mask_out_dir):
    # img_patch shape = (bands, H, W)
    # mask_patch = binary uint8 HxW
    bands, H, W = img_patch.shape
    if bands >= 3:
        rgb = np.dstack([
            contrast_stretch(img_patch[0]),
            contrast_stretch(img_patch[1]),
            contrast_stretch(img_patch[2]),
        ])
    else:
        b = contrast_stretch(img_patch[0])
        rgb = np.dstack([b,b,b])
    Image.fromarray(rgb).save(os.path.join(img_out_dir,   f"{pid}.png"))
    m = (mask_patch * 255).astype(np.uint8)
    Image.fromarray(m, mode="L").save(os.path.join(mask_out_dir, f"{pid}.png"))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raster",     default=RASTER_PATH)
    p.add_argument("--vector",     default=VECTOR_PATH)
    p.add_argument("--crs",        default=CRS)
    p.add_argument("--out_img_dir",default=OUTPUT_IMG_DIR)
    p.add_argument("--out_mask_dir",default=OUTPUT_MASK_DIR)
    p.add_argument("--patch_size", type=int, default=PATCH_SIZE)
    p.add_argument("--overlap",    type=float, default=OVERLAP)
    p.add_argument("--blur",       action="store_true",
                   help="Apply Gaussian blur BLUR_SIGMA")
    p.add_argument("--preview_png",action="store_true",
                   help="Save PNG instead of .npy")
    args = p.parse_args()

    os.makedirs(args.out_img_dir,  exist_ok=True)
    os.makedirs(args.out_mask_dir, exist_ok=True)

    # read & reproject vector
    gdf = gpd.read_file(os.path.expanduser(args.vector)).to_crs(args.crs)
    # pre‐rasterize ALL features into one “label” mask, with pixel values = feature_index+1
    with rasterio.open(args.raster) as src0:
        meta = src0.meta
    label_full = rasterize(
        shapes = ((geom, idx+1) for idx,geom in enumerate(gdf.geometry)),
        out_shape=(meta["height"], meta["width"]),
        transform=meta["transform"],
        fill=0,
        dtype=np.uint16
    )

    feature_counts = {i:0 for i in range(1, len(gdf)+1)}
    basename = os.path.splitext(os.path.basename(args.vector))[0]

    # for overall stats
    stats = []
    stats_writer = csv.writer(open(os.path.join(args.out_img_dir,"patch_stats.csv"),"w",newline=""))
    stats_writer.writerow(["pid","feature","def_pct"])

    stride = max(1, int(args.patch_size * (1-args.overlap)))

    for row in tqdm(range(0, meta["height"] - args.patch_size + 1, stride), desc="Rows"):
      for col in range(0, meta["width"]  - args.patch_size + 1, stride):
        window = Window(col, row, args.patch_size, args.patch_size)
        # cut out the slice of label_full
        lbl_patch = label_full[row:row+args.patch_size, col:col+args.patch_size]
        # find dominant feature in this patch
        vals, counts = np.unique(lbl_patch, return_counts=True)
        # ignore background (0)
        nonzero = vals!=0
        if not np.any(nonzero):
            continue
        vals = vals[nonzero]; counts=counts[nonzero]
        feat = int(vals[np.argmax(counts)])  # feature index (1-based)
        # read imagery
        with rasterio.open(args.raster) as src:
          img_patch = src.read(window=window)
        # mask = deforestation footprint (binary)
        mask_patch = (lbl_patch==feat).astype(np.uint8)

        def_pct = mask_patch.mean()
        stats_writer.writerow([f"{feat}_{basename}_{feature_counts[feat]+1:04d}",feat,f"{def_pct:.6f}"])

        if args.blur:
            img_patch = gaussian_filter(img_patch.astype(np.float32),
                                       sigma=(0,BLUR_SIGMA,BLUR_SIGMA)
                                      ).astype(img_patch.dtype)

        pid = f"{feat}_{basename}_{feature_counts[feat]+1:04d}"
        feature_counts[feat] += 1

        if args.preview_png:
            save_png_patch(img_patch, mask_patch, pid, args.out_img_dir, args.out_mask_dir)
        else:
            np.save(os.path.join( args.out_img_dir,  f"{pid}.npy"), img_patch)
            np.save(os.path.join(args.out_mask_dir, f"{pid}.npy"), mask_patch)

    print("Done. Patches and stats.csv written.")
    print("Images →", args.out_img_dir)
    print("Masks  →", args.out_mask_dir)

if __name__=="__main__":
    main()
