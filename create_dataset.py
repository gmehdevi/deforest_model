#!/usr/bin/env python
"""
Generate paired image+mask patches for segmentation training from
 a folder of .zip files each containing a JPEG/GeoTIFF + its world file.
Supports optional global blur and skips patches without any mask pixels.
This version focuses patch generation per-polygon to maximize mask coverage,
and avoids GEOS topology errors by using a simple bounding-box test and
repairing invalid geometries.
"""

import os
import argparse
import zipfile

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

VECTOR_PATH     = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/new_train_semi_automatic.gpkg"
OUTPUT_IMG_DIR  = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/deforest_semi_automatic/images"
OUTPUT_MASK_DIR = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/deforest_semi_automatic/masks"
ZIP_FOLDER      = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/Orto/"
CRS             = "EPSG:5514"
PATCH_SIZE      = 256
OVERLAP         = 0.5
BLUR_ENABLED    = False
BLUR_SIGMA      = 3.0
MIN_MASK_PIXELS = 1000


def compute_image_bbox(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west  = c_x - p_x / 2
    north = c_y - p_y / 2
    east  = west + p_x * img_w
    south = north + p_y * img_h
    return box(west, min(north, south), east, max(north, south))


def contrast_stretch(band):
    mn, mx = band.min(), band.max()
    if mx <= mn:
        return np.zeros_like(band, dtype=np.uint8)
    stretched = (band - mn) / (mx - mn) * 255.0
    return stretched.astype(np.uint8)


def save_png_patch(img_patch, mask_patch, pid, img_out_dir, mask_out_dir):
    bands, h, w = img_patch.shape
    if bands >= 3:
        rgb = np.dstack([
            contrast_stretch(img_patch[0]),
            contrast_stretch(img_patch[1]),
            contrast_stretch(img_patch[2]),
        ])
    else:
        b   = contrast_stretch(img_patch[0])
        rgb = np.dstack([b, b, b])

    Image.fromarray(rgb).save(os.path.join(img_out_dir, f"{pid}.png"))
    m = (mask_patch * 255).astype(np.uint8)
    Image.fromarray(m, mode="L").save(os.path.join(mask_out_dir, f"{pid}.png"))


def find_raster_and_world(zf: zipfile.ZipFile):
    rasters = [n for n in zf.namelist()
               if n.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg'))]
    worlds  = [n for n in zf.namelist()
               if os.path.splitext(n)[1].lower() in
               ('.tfw', '.tifw', '.wld', '.gfw', '.jgw')]
    if not rasters or not worlds:
        raise ValueError("Zip must contain a raster (.tif/.jpg) and a world file.")
    return rasters[0], worlds[0]


def read_world_params(zf: zipfile.ZipFile, world_file):
    with zf.open(world_file) as f:
        lines = f.read().decode().splitlines()
    A, _, _, E, C, F = map(float, lines[:6])
    return (A, E, C, F)


def process_zip(zip_fp, args):
    with zipfile.ZipFile(zip_fp) as zf:
        img_name, world_name = find_raster_and_world(zf)
        world_params         = read_world_params(zf, world_name)

    vsizip_path = f"/vsizip/{zip_fp}/{img_name}"
    with rasterio.open(vsizip_path) as src:
        nodata_val = src.nodata if src.nodata is not None else 0
        img_w, img_h = src.width, src.height

        full_bbox = compute_image_bbox(world_params, img_w, img_h)
        if not full_bbox.intersects(args.union_bbox):
            return 0, 0, 0

        visited = set()
        cnt_patches = cnt_mask_px = 0

        for geom in args.gdf.geometry:
            if geom is None or geom.is_empty:
                continue

            minx, miny, maxx, maxy = geom.bounds
            row_ul, col_ul = src.index(minx, maxy)
            row_lr, col_lr = src.index(maxx, miny)

            row_start = max(0, min(row_ul, row_lr))
            col_start = max(0, min(col_ul, col_lr))
            row_end   = min(src.height  - args.patch_size, max(row_ul, row_lr))
            col_end   = min(src.width   - args.patch_size, max(col_ul, col_lr))

            stride = max(1, int(args.patch_size * (1 - args.overlap)))
            rows   = range(row_start, row_end + 1, stride)
            cols   = range(col_start, col_end + 1, stride)

            for row in rows:
                for col in cols:
                    if (row, col) in visited:
                        continue
                    visited.add((row, col))

                    window = Window(col, row, args.patch_size, args.patch_size)
                    t = src.window_transform(window)
                    west, north = t * (0, 0)
                    east, south = t * (args.patch_size, args.patch_size)
                    patch_box = box(west, south, east, north)

                    if not patch_box.intersects(geom):
                        continue

                    img_patch = src.read(window=window)
                    if np.all(img_patch == nodata_val):
                        continue

                    shapes = ((g, 1) for g in args.gdf.geometry if g is not None)
                    mask_patch = rasterize(
                        shapes=shapes,
                        out_shape=(args.patch_size, args.patch_size),
                        transform=t, fill=0, dtype=np.uint8
                    )

                    msum = mask_patch.sum()
                    if msum < args.min_mask_pixels:
                        continue

                    if args.blur_enabled and args.blur_sigma > 0:
                        orig_dtype = img_patch.dtype
                        blurred = gaussian_filter(
                            img_patch.astype(np.float32),
                            sigma=(0, args.blur_sigma, args.blur_sigma)
                        )
                        info = (np.iinfo(orig_dtype) if np.issubdtype(orig_dtype, np.integer)
                                else np.finfo(orig_dtype))
                        img_patch = np.clip(blurred, info.min, info.max).astype(orig_dtype)

                    cnt_patches += 1
                    cnt_mask_px += msum
                    pid = f"{os.path.splitext(os.path.basename(zip_fp))[0]}" \
                          f"_r{row:05d}_c{col:05d}"
                    if args.preview_png:
                        save_png_patch(img_patch, mask_patch, pid,
                                       args.out_img_dir, args.out_mask_dir)
                    else:
                        np.save(os.path.join(args.out_img_dir,  f"{pid}.npy"), img_patch)
                        np.save(os.path.join(args.out_mask_dir, f"{pid}.npy"), mask_patch)

        total_possible = len(visited) * args.patch_size * args.patch_size
        return cnt_patches, cnt_mask_px, total_possible


def main():
    p = argparse.ArgumentParser(
        description="Generate image+mask patches per-polygon to maximize mask coverage."
    )
    p.add_argument("--zip_folder",  default=ZIP_FOLDER,
                   help="Directory containing .zip files")
    p.add_argument("--vector",      default=VECTOR_PATH,
                   help="Mask vector (.gpkg or .shp)")
    p.add_argument("--crs",         default=CRS,
                   help="Target CRS")
    p.add_argument("--out_img_dir", default=OUTPUT_IMG_DIR,
                   help="Directory for image patches")
    p.add_argument("--out_mask_dir",default=OUTPUT_MASK_DIR,
                   help="Directory for mask patches")
    p.add_argument("--patch_size",  type=int, default=PATCH_SIZE,
                   help="Patch size in px")
    p.add_argument("--overlap",     type=float, default=OVERLAP,
                   help="Overlap fraction [0–1)")
    p.add_argument("--blur_enabled",action="store_true",
                   help="Enable Gaussian blur")
    p.add_argument("--blur_sigma",  type=float, default=BLUR_SIGMA,
                   help="Gaussian blur σ (px)")
    p.add_argument("--min_mask_pixels", type=int, default=MIN_MASK_PIXELS,
                   help="Minimum mask pixels to keep a patch")
    p.add_argument("--preview_png", action="store_true",
                   help="Save PNG previews instead of .npy")
    args = p.parse_args()

    os.makedirs(args.out_img_dir, exist_ok=True)
    os.makedirs(args.out_mask_dir, exist_ok=True)

    gdf = gpd.read_file(args.vector).to_crs(args.crs)
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        gdf.loc[invalid, 'geometry'] = gdf.loc[invalid, 'geometry'].buffer(0)

    minx, miny, maxx, maxy = gdf.total_bounds
    union_bbox = box(minx, miny, maxx, maxy)

    args.gdf = gdf
    args.union_bbox = union_bbox

    total_patches = total_mask_px = total_pixels = 0
    for fname in tqdm(os.listdir(args.zip_folder)):
        if not fname.lower().endswith(".zip"):
            continue
        zip_fp = os.path.join(args.zip_folder, fname)
        p_cnt, m_cnt, pix_cnt = process_zip(zip_fp, args)
        total_patches += p_cnt
        total_mask_px  += m_cnt
        total_pixels   += pix_cnt

    print("\nDataset summary:")
    print(f"  Total patches created: {total_patches}")
    if total_pixels > 0:
        overall_cov   = total_mask_px / total_pixels
        avg_mask_px   = total_mask_px / (total_patches or 1)
        avg_cov_patch = avg_mask_px / (args.patch_size * args.patch_size)
        print(f"  Overall mask coverage: {overall_cov:.2%}")
        print(f"  Average mask coverage per patch: {avg_cov_patch:.2%}")
    else:
        print("  No patches generated, so no coverage stats available.")

    print("\nPatches written to:")
    print("  Images:", args.out_img_dir)
    print("  Masks: ", args.out_mask_dir)


if __name__ == "__main__":
    main()
