#!/usr/bin/env python3
"""
Incrementally merge ZIPs (each containing a JPEG raster and a world file) 
into a single full‑resolution GeoTIFF mosaic in the Krovak projection (EPSG:5514).

Each ZIP file is expected to contain:
  - A JPEG image (.jpg or .jpeg)
  - A world file (.jgw) with 6 lines arranged as follows:
       Line 1: pixel size in x (A)
       Line 2: rotation term (usually 0)
       Line 3: rotation term (usually 0)
       Line 4: pixel size in y (E) – typically negative
       Line 5: x coordinate of the center of the top‑left pixel (C)
       Line 6: y coordinate of the center of the top‑left pixel (F)

The affine transform is computed as:
    west  = C - (A/2)
    north = F - (E/2)
    
This script writes the mosaic incrementally (window‑by‑window). 

WARNING: A full‑resolution mosaic with OUTPUT_PIXEL_SIZE = 0.125
         will produce a mosaic of roughly 14 TB. Ensure you have the disk space!
"""

import os
import zipfile
import warnings
import math

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import from_bounds, Window
from rasterio.warp import reproject, Resampling
from shapely.geometry import box
from tqdm import tqdm
from PIL import Image

# --- Configuration ---
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"               # Folder containing the ZIP files.
OUTPUT_MOSAIC = "/mnt/Gabriel/Ortofoto/mosaic_halfres.tif"  # Output mosaic file.
TARGET_CRS = "EPSG:5514"                             # Target CRS (Krovak).
NODATA = 0                                         # Nodata value.
# Set the output pixel size in meters. For full resolution, use 0.125.
OUTPUT_PIXEL_SIZE = 0.5

# Disable warnings and allow large images.
from rasterio.errors import RasterioDeprecationWarning
warnings.filterwarnings("ignore", category=RasterioDeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None

# --- Bypass Disk Free-Space Check ---
# WARNING: This disables the disk-space check. Make sure your system actually has enough space.
os.environ['CHECK_DISK_FREE_SPACE'] = 'FALSE'

# --- Helper Functions ---

def get_affine_from_world(world_params):
    """
    Create an affine transform from world file parameters.
    
    world_params: tuple (p_x, p_y, c_x, c_y) where:
      - p_x: pixel width (A, from line 1)
      - p_y: pixel height (E, from line 4; typically negative)
      - c_x: x coordinate (C, from line 5)
      - c_y: y coordinate (F, from line 6)
      
    Computes the top‑left corner as:
        west  = C - (p_x/2)
        north = F - (p_y/2)
    and uses the absolute value of p_y when building the transform.
    """
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return from_origin(west, north, p_x, abs(p_y))

def compute_image_bbox(world_params, img_w, img_h):
    """
    Compute the image bounding box (as a shapely box) using world parameters and image dimensions.
    """
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    east = west + p_x * img_w
    # p_y is negative for north‑up images, so the south value will be lower.
    south = north + p_y * img_h  
    return box(west, min(north, south), east, max(north, south))

def extract_zip_info(zip_path):
    """
    Extract key information from a ZIP file.
    
    Expects a JPEG image and a world file (.jgw) with 6 lines.
    Returns a dictionary with:
      - zip_path: file path to the zip.
      - jpeg_file: the internal JPEG filename.
      - world_params: tuple (p_x, p_y, c_x, c_y) where p_x comes from line 1,
                      p_y from line 4, and coordinates from lines 5 and 6.
      - img_width, img_height: dimensions of the JPEG.
      - bbox: bounding box (shapely geometry) computed using world file and image size.
    """
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = zf.namelist()
            jpeg_file = next((f for f in files if f.lower().endswith((".jpg", ".jpeg"))), None)
            world_file = next((f for f in files if f.lower().endswith(".jgw")), None)
            if not jpeg_file or not world_file:
                raise ValueError(f"Missing JPEG or world file in {zip_path}.")
            
            with zf.open(world_file) as f:
                lines = f.read().decode("utf-8").splitlines()
            if len(lines) < 6:
                raise ValueError(f"Invalid world file in {zip_path} (less than 6 lines).")
            
            # Read the correct lines:
            p_x = float(lines[0])
            p_y = float(lines[3])  # Use line 4 for pixel height (E)
            if p_x == 0 or p_y == 0:
                raise ValueError(f"Invalid resolution in world file for {zip_path}: p_x={p_x}, p_y={p_y}.")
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
    """
    Read the JPEG image from the ZIP file and return it as a NumPy array.
    """
    try:
        with zipfile.ZipFile(zip_info["zip_path"], "r") as zf:
            with zf.open(zip_info["jpeg_file"]) as f:
                img = Image.open(f).convert("RGB")
                return np.array(img)
    except Exception as e:
        tqdm.write(f"[ERROR] Reading image from {zip_info['zip_path']}: {e}")
        raise

# --- Main Processing (Incremental Writing to Disk) ---

def main():
    # List ZIP files in the folder.
    zip_files = [
        os.path.join(ZIP_FOLDER, f)
        for f in os.listdir(ZIP_FOLDER)
        if f.lower().endswith(".zip")
    ]
    if not zip_files:
        print("No ZIP files found in the folder.")
        return

    tqdm.write(f"[INFO] Found {len(zip_files)} zip files. Scanning for extents...")

    bbox_list = []
    valid_infos = []  # List of ZIP info dictionaries.
    for zip_path in tqdm(zip_files, desc="Scanning ZIPs"):
        try:
            info = extract_zip_info(zip_path)
            valid_infos.append(info)
            bbox_list.append(info["bbox"])
        except Exception as e:
            tqdm.write(f"[WARN] Skipping {zip_path}: {e}")
            continue

    if not bbox_list:
        print("No valid ZIP files to process.")
        return

    # Compute overall mosaic bounds from union of all image bounding boxes.
    all_bounds = [b.bounds for b in bbox_list]  # Each is (minx, miny, maxx, maxy)
    overall_minx = min(b[0] for b in all_bounds)
    overall_miny = min(b[1] for b in all_bounds)
    overall_maxx = max(b[2] for b in all_bounds)
    overall_maxy = max(b[3] for b in all_bounds)
    tqdm.write(f"[INFO] Overall bounds: {(overall_minx, overall_miny, overall_maxx, overall_maxy)}")

    # Compute output dimensions using the desired output pixel size.
    out_width = math.ceil((overall_maxx - overall_minx) / OUTPUT_PIXEL_SIZE)
    out_height = math.ceil((overall_maxy - overall_miny) / OUTPUT_PIXEL_SIZE)
    tqdm.write(f"[INFO] Mosaic dimensions (pixels): width={out_width}, height={out_height}")

    out_transform = from_origin(overall_minx, overall_maxy, OUTPUT_PIXEL_SIZE, OUTPUT_PIXEL_SIZE)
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

    # Create the mosaic file on disk; write incrementally window-by-window.
    with rasterio.open(OUTPUT_MOSAIC, "w", **out_meta) as mosaic_ds:
        for info in tqdm(valid_infos, desc="Merging images"):
            try:
                src_img = read_image_from_zip(info)
                # Convert image to shape (channels, height, width)
                src_img = np.transpose(src_img, (2, 0, 1))
                src_transform = get_affine_from_world(info["world_params"])
                left, bottom, right, top = info["bbox"].bounds
                # Compute destination window in the mosaic.
                window = from_bounds(left, bottom, right, top, transform=mosaic_ds.transform,
                                       width=out_width, height=out_height)
                win_row_off = int(window.row_off)
                win_col_off = int(window.col_off)
                win_width = int(window.width)
                win_height = int(window.height)
                col_off, row_off = ~mosaic_ds.transform * (left, top)
                col_off2, row_off2 = ~mosaic_ds.transform * (right, bottom)
                dst_window = rasterio.windows.Window(round(col_off), round(row_off),
                                                    round(col_off2 - col_off),
                                                    round(row_off2 - row_off))

                win_transform = rasterio.windows.transform(dst_window, mosaic_ds.transform)
                dst_array = np.empty((3, win_height, win_width), dtype=np.uint8)
                reproject(
                    source=src_img,
                    destination=dst_array,
                    src_transform=src_transform,    
                    src_crs=TARGET_CRS,
                    dst_transform=win_transform,
                    dst_crs=TARGET_CRS,
                    resampling=Resampling.nearest
                )
                mosaic_ds.write(dst_array, window=dst_window)
            except Exception as e:
                tqdm.write(f"[ERROR] Processing {info['zip_path']}: {e}")
                continue

    tqdm.write(f"[INFO] Mosaic saved to {OUTPUT_MOSAIC}")

if __name__ == "__main__":
    main()
