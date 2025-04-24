#!/usr/bin/env python3

import os
import zipfile
import math

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import from_bounds, Window
from rasterio.warp import reproject, Resampling
from shapely.geometry import box
from tqdm import tqdm
from PIL import Image

ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"
OUTPUT_MOSAIC = "/mnt/Gabriel/Ortofoto/mosaic_halfres.tif"
TARGET_CRS = "EPSG:5514"
NODATA = 0
OUTPUT_PIXEL_SIZE = 0.5

Image.MAX_IMAGE_PIXELS = None

os.environ["CHECK_DISK_FREE_SPACE"] = "FALSE"


def get_affine_from_world(world_params):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return from_origin(west, north, p_x, abs(p_y))


def compute_image_bbox(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    east = west + p_x * img_w
    south = north + p_y * img_h
    return box(west, min(north, south), east, max(north, south))


def extract_zip_info(zip_path):
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = zf.namelist()
            jpeg_file = next(
                (f for f in files if f.lower().endswith((".jpg", ".jpeg"))), None
            )
            world_file = next((f for f in files if f.lower().endswith(".jgw")), None)
            if not jpeg_file or not world_file:
                raise ValueError(f"Missing JPEG or world file in {zip_path}.")
            with zf.open(world_file) as f:
                lines = f.read().decode("utf-8").splitlines()
            if len(lines) < 6:
                raise ValueError(f"Invalid world file in {zip_path}.")
            p_x = float(lines[0])
            p_y = float(lines[3])
            if p_x == 0 or p_y == 0:
                raise ValueError(f"Invalid resolution in world file for {zip_path}.")
            c_x = float(lines[4])
            c_y = float(lines[5])
            world_params = (p_x, p_y, c_x, c_y)
            with zf.open(jpeg_file) as f:
                with Image.open(f) as img:
                    img_w, img_h = img.size
            bbox = compute_image_bbox(world_params, img_w, img_h)
            return {
                "zip_path": zip_path,
                "jpeg_file": jpeg_file,
                "world_params": world_params,
                "img_width": img_w,
                "img_height": img_h,
                "bbox": bbox,
            }
    except Exception as e:
        tqdm.write(f"[ERROR] {zip_path}: {e}")
        raise


def read_image_from_zip(zip_info):
    try:
        with zipfile.ZipFile(zip_info["zip_path"], "r") as zf:
            with zf.open(zip_info["jpeg_file"]) as f:
                img = Image.open(f).convert("RGB")
                return np.array(img)
    except Exception as e:
        tqdm.write(f"[ERROR] Reading image from {zip_info['zip_path']}: {e}")
        raise


def main():
    zip_files = [
        os.path.join(ZIP_FOLDER, f)
        for f in os.listdir(ZIP_FOLDER)
        if f.lower().endswith(".zip")
    ]
    if not zip_files:
        print("No ZIP files found.")
        return

    tqdm.write(f"[INFO] Found {len(zip_files)} zip files.")
    bbox_list = []
    valid_infos = []
    for zip_path in tqdm(zip_files, desc="Scanning ZIPs"):
        try:
            info = extract_zip_info(zip_path)
            valid_infos.append(info)
            bbox_list.append(info["bbox"])
        except:
            continue
    if not bbox_list:
        print("No valid ZIPs.")
        return

    all_bounds = [b.bounds for b in bbox_list]
    overall_minx = min(b[0] for b in all_bounds)
    overall_miny = min(b[1] for b in all_bounds)
    overall_maxx = max(b[2] for b in all_bounds)
    overall_maxy = max(b[3] for b in all_bounds)

    out_width = math.ceil((overall_maxx - overall_minx) / OUTPUT_PIXEL_SIZE)
    out_height = math.ceil((overall_maxy - overall_miny) / OUTPUT_PIXEL_SIZE)
    out_transform = from_origin(
        overall_minx, overall_maxy, OUTPUT_PIXEL_SIZE, OUTPUT_PIXEL_SIZE
    )
    out_meta = {
        "driver": "GTiff",
        "height": out_height,
        "width": out_width,
        "count": 3,
        "dtype": np.uint8,
        "crs": TARGET_CRS,
        "transform": out_transform,
        "nodata": NODATA,
        "BIGTIFF": "YES",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }

    with rasterio.open(OUTPUT_MOSAIC, "w", **out_meta) as mosaic_ds:
        for info in tqdm(valid_infos, desc="Merging images"):
            try:
                src_img = read_image_from_zip(info)
                src_img = np.transpose(src_img, (2, 0, 1))
                src_transform = get_affine_from_world(info["world_params"])
                left, bottom, right, top = info["bbox"].bounds
                window = from_bounds(
                    left,
                    bottom,
                    right,
                    top,
                    transform=mosaic_ds.transform,
                    width=out_width,
                    height=out_height,
                )
                col_off, row_off = ~mosaic_ds.transform * (left, top)
                col_off2, row_off2 = ~mosaic_ds.transform * (right, bottom)
                dst_window = Window(
                    round(col_off),
                    round(row_off),
                    round(col_off2 - col_off),
                    round(row_off2 - row_off),
                )
                win_transform = mosaic_ds.window_transform(dst_window)
                dst_array = np.empty(
                    (3, int(window.height), int(window.width)), dtype=np.uint8
                )
                reproject(
                    source=src_img,
                    destination=dst_array,
                    src_transform=src_transform,
                    src_crs=TARGET_CRS,
                    dst_transform=win_transform,
                    dst_crs=TARGET_CRS,
                    resampling=Resampling.nearest,
                )
                mosaic_ds.write(dst_array, window=dst_window)
            except:
                continue

    tqdm.write(f"Output saved to {OUTPUT_MOSAIC}")


if __name__ == "__main__":
    main()
