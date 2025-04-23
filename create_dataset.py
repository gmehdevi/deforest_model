#!/usr/bin/env python3.10
"""
Create paired image + mask patches for segmentation training from
a single GeoTIFF and a vector file (Shapefile or GeoPackage).
Patches are only generated where the vector geometry lies,
covering from its top-left to bottom-right.  
Each patch is saved either as .npy (default) or as previewable PNGs
(if --preview_png is passed).  A tqdm bar shows progress.
"""

import os
import argparse
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box as sbox
from PIL import Image
from tqdm import tqdm

# ─── GLOBAL DEFAULTS ────────────────────────────────────────────────────────
RASTER_PATH     = "/mnt/Gabriel/Ortofoto/mosaic.tif"
VECTOR_PATH     = "/home/pheuw/train.gpkg"
OUTPUT_IMG_DIR  = "/mnt/Gabriel/Ortofoto/deforest/images"
OUTPUT_MASK_DIR = "/mnt/Gabriel/Ortofoto/deforest/masks"
CRS             = "EPSG:5514"
PATCH_SIZE      = 256
OVERLAP         = 0.5
# ─────────────────────────────────────────────────────────────────────────────

def contrast_stretch(band):
    """Stretch a single-band array to 0–255 uint8."""
    mn, mx = band.min(), band.max()
    if mx <= mn:
        return np.zeros_like(band, dtype=np.uint8)
    stretched = (band - mn) / (mx - mn) * 255.0
    return stretched.astype(np.uint8)

def save_png_patch(img_patch, mask_patch, pid, img_out_dir, mask_out_dir):
    # IMAGE preview as RGB
    bands, h, w = img_patch.shape
    if bands >= 3:
        rgb = np.dstack([
            contrast_stretch(img_patch[0]),
            contrast_stretch(img_patch[1]),
            contrast_stretch(img_patch[2]),
        ])
    else:
        b = contrast_stretch(img_patch[0])
        rgb = np.dstack([b, b, b])
    Image.fromarray(rgb).save(os.path.join(img_out_dir, f"{pid}.png"))

    # MASK preview as grayscale
    m = (mask_patch * 255).astype(np.uint8)
    Image.fromarray(m, mode="L").save(os.path.join(mask_out_dir, f"{pid}.png"))

def main():
    p = argparse.ArgumentParser(
        description="Generate image+mask patches (npy or PNG) only over vector geometry extents."
    )
    p.add_argument("--raster",         default=RASTER_PATH,     help="Path to input GeoTIFF")
    p.add_argument("--vector",         default=VECTOR_PATH,     help="Path to mask vector (.shp or .gpkg)")
    p.add_argument("--crs",            default=CRS,             help="Target CRS for vector/reprojection")
    p.add_argument("--out_img_dir",    default=OUTPUT_IMG_DIR,  help="Directory for image patches")
    p.add_argument("--out_mask_dir",   default=OUTPUT_MASK_DIR, help="Directory for mask patches")
    p.add_argument("--patch_size",     type=int,   default=PATCH_SIZE, help="Patch size in pixels")
    p.add_argument("--overlap",        type=float, default=OVERLAP,    help="Overlap fraction [0–1)")
    p.add_argument("--preview_png",    action="store_true",      help="Save PNG previews instead of .npy")
    args = p.parse_args()

    os.makedirs(args.out_img_dir,  exist_ok=True)
    os.makedirs(args.out_mask_dir, exist_ok=True)

    # 1) load/reproject vector, get union bounds
    gdf = gpd.read_file(args.vector).to_crs(args.crs)
    union_geom = gdf.unary_union

    with rasterio.open(args.raster) as src:
        # 2) pixel-space extents of the union
        minx, miny, maxx, maxy = union_geom.bounds
        row_ul, col_ul = src.index(minx, maxy)
        row_lr, col_lr = src.index(maxx, miny)
        row_start = max(0, min(row_ul, row_lr))
        col_start = max(0, min(col_ul, col_lr))
        row_end   = min(src.height  - args.patch_size, max(row_ul, row_lr))
        col_end   = min(src.width   - args.patch_size, max(col_ul, col_lr))

        stride = max(1, int(args.patch_size * (1 - args.overlap)))
        rows = list(range(row_start, row_end + 1, stride))
        cols = list(range(col_start, col_end + 1, stride))

        for row in tqdm(rows, desc="Rows"):
            for col in cols:
                # world-space box for this patch
                t = src.window_transform(Window(col, row, args.patch_size, args.patch_size))
                west, north = t * (0, 0)
                east, south = t * (args.patch_size, args.patch_size)
                patch_box = sbox(west, south, east, north)
                if not patch_box.intersects(union_geom):
                    continue

                window     = Window(col, row, args.patch_size, args.patch_size)
                img_patch  = src.read(window=window)  # (bands, H, W)

                # rasterize mask for this window
                shapes     = ((geom, 1) for geom in gdf.geometry if geom is not None)
                mask_patch = rasterize(
                    shapes=shapes,
                    out_shape=(args.patch_size, args.patch_size),
                    transform=t,
                    fill=0,
                    dtype=np.uint8
                )

                pid = f"r{row:05d}_c{col:05d}"
                if args.preview_png:
                    save_png_patch(img_patch, mask_patch, pid, args.out_img_dir, args.out_mask_dir)
                else:
                    np.save(os.path.join(args.out_img_dir,  f"{pid}.npy"), img_patch)
                    np.save(os.path.join(args.out_mask_dir, f"{pid}.npy"), mask_patch)

    print("Done! Patches written to:")
    print("  Images:", args.out_img_dir)
    print("  Masks: ", args.out_mask_dir)

if __name__ == "__main__":
    main()
