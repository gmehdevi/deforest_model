#!/usr/bin/env python3

import os
import zipfile
import math
from collections import defaultdict

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from shapely.geometry import box
from tqdm import tqdm
from PIL import Image


ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/mosaics/"
TARGET_CRS = "EPSG:5514"
NODATA = None

OUTPUT_PIXEL_SIZE = None  

# metres in CRS units – max distance to consider two rasters as neighbors
PROXIMITY_THRESHOLD = 100  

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
    with zipfile.ZipFile(zip_path, "r") as zf:
        files = zf.namelist()
        jpeg_file = next((f for f in files if f.lower().endswith((".jpg", ".jpeg"))), None)
        world_file = next((f for f in files if f.lower().endswith(".jgw")), None)
        if not jpeg_file or not world_file:
            raise ValueError(f"Missing JPEG or world file in {zip_path}")

        with zf.open(world_file) as f:
            lines = f.read().decode().splitlines()
        p_x, _, _, p_y, c_x, c_y = map(float, lines[:6])
        if p_x == 0 or p_y == 0:
            raise ValueError(f"Invalid resolution in {zip_path}")

        with zf.open(jpeg_file) as f:
            with Image.open(f) as img:
                img_w, img_h = img.size

        world_params = (p_x, p_y, c_x, c_y)
        bbox = compute_image_bbox(world_params, img_w, img_h)

        return {
            "zip_path": zip_path,
            "jpeg_file": jpeg_file,
            "world_params": world_params,
            "img_width": img_w,
            "img_height": img_h,
            "bbox": bbox,
        }


def read_image_from_zip(info):
    with zipfile.ZipFile(info["zip_path"], "r") as zf:
        with zf.open(info["jpeg_file"]) as f:
            img = Image.open(f).convert("RGB")
            return np.array(img)


def group_by_proximity(infos, threshold):
    n = len(infos)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if infos[i]["bbox"].distance(infos[j]["bbox"]) <= threshold:
                union(i, j)

    groups = defaultdict(list)
    for idx, info in enumerate(infos):
        root = find(idx)
        groups[root].append(info)

    return list(groups.values())


def mosaic_group(group_infos, out_path):
    if OUTPUT_PIXEL_SIZE is None:
        native_px = [abs(info["world_params"][0]) for info in group_infos]
        pixel_size = min(native_px)
    else:
        pixel_size = OUTPUT_PIXEL_SIZE

    bbs = [info["bbox"].bounds for info in group_infos]
    minx = min(bb[0] for bb in bbs)
    miny = min(bb[1] for bb in bbs)
    maxx = max(bb[2] for bb in bbs)
    maxy = max(bb[3] for bb in bbs)

    out_width = math.ceil((maxx - minx) / pixel_size)
    out_height = math.ceil((maxy - miny) / pixel_size)
    transform = from_origin(minx, maxy, pixel_size, pixel_size)

    meta = {
        "driver": "GTiff",
        "height": out_height,
        "width": out_width,
        "count": 3,
        "dtype": np.uint8,
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA,
        "BIGTIFF": "YES",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }

    with rasterio.open(out_path, "w", **meta) as dst:
        for info in group_infos:
            src = read_image_from_zip(info)
            src = np.transpose(src, (2, 0, 1))
            src_tr = get_affine_from_world(info["world_params"])
            l, b, r, t = info["bbox"].bounds

            col1, row1 = ~dst.transform * (l, t)
            col2, row2 = ~dst.transform * (r, b)
            window = Window(round(col1), round(row1),
                            round(col2 - col1), round(row2 - row1))
            win_tr = dst.window_transform(window)

            buf = np.empty((3, window.height, window.width), dtype=np.uint8)
            reproject(
                source=src,
                destination=buf,
                src_transform=src_tr,
                src_crs=TARGET_CRS,
                dst_transform=win_tr,
                dst_crs=TARGET_CRS,
                resampling=Resampling.nearest,
            )
            dst.write(buf, window=window)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    zip_files = [
        os.path.join(ZIP_FOLDER, f)
        for f in os.listdir(ZIP_FOLDER)
        if f.lower().endswith(".zip")
    ]
    if not zip_files:
        print("No ZIP files found.")
        return

    infos = []
    for zp in tqdm(zip_files, desc="Scanning ZIPs"):
        try:
            infos.append(extract_zip_info(zp))
        except Exception as e:
            tqdm.write(f"[WARN] {zp}: {e}")

    if not infos:
        print("No valid rasters found.")
        return

    groups = group_by_proximity(infos, PROXIMITY_THRESHOLD)
    print(f"Formed {len(groups)} group(s) with threshold {PROXIMITY_THRESHOLD}.")

    for idx, grp in enumerate(groups):
        out_fp = os.path.join(OUTPUT_DIR, f"mosaic_{idx}.tif")
        print(f"  → Writing group {idx} ({len(grp)} tiles) to {out_fp}")
        mosaic_group(grp, out_fp)

    print("All mosaics created.")


if __name__ == "__main__":
    main()
