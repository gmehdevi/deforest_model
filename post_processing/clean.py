#!/usr/bin/env python3
import os
import argparse
import tempfile
import shutil
import logging

import numpy as np
import rasterio
from rasterio.env import Env
from rasterio.windows import Window
from scipy.ndimage import binary_closing, label as cc_label
from tqdm import tqdm

DEFAULT_INPUT_MASK    = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3_removed3.tif"
DEFAULT_OUTPUT_MASK   = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3_removed3_cleaned.tif"
DEFAULT_CLOSING_SIZE  = 11
DEFAULT_MIN_REGION    = 100
CLOSING_TILE_SIZE     = 2048
LABEL_TILE_SIZE       = 1024
TMP_BASE_DIR          = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/tmp"
LOG_FILE              = None

logger = logging.getLogger("clean_mask")
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(console_handler)

if LOG_FILE:
    file_handler = logging.FileHandler(LOG_FILE, mode="w", buffering=1)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(file_handler)


def chunked_binary_closing(mask_mm: np.memmap, K: int, tile_size: tuple[int, int]):
    H, W = mask_mm.shape
    tile_h, tile_w = tile_size
    r = K // 2
    struct = np.ones((K, K), dtype=bool)

    rows = range(0, H, tile_h)
    cols = range(0, W, tile_w)
    total_tiles = len(list(rows)) * len(list(cols))
    pbar = tqdm(total=total_tiles, desc="Chunked Closing")

    logger.info("Starting binary closing")
    for row0 in range(0, H, tile_h):
        for col0 in range(0, W, tile_w):
            h = min(tile_h, H - row0)
            w = min(tile_w, W - col0)
            r0 = max(0, row0 - r)
            r1 = min(H, row0 + h + r)
            c0 = max(0, col0 - r)
            c1 = min(W, col0 + w + r)
            P = mask_mm[r0:r1, c0:c1].astype(bool)

            try:
                P_closed = binary_closing(P, structure=struct)
                offset_row = row0 - r0
                offset_col = col0 - c0
                central = P_closed[offset_row:offset_row + h, offset_col:offset_col + w]
                mask_mm[row0:row0 + h, col0:col0 + w] = central.astype(np.uint8)
            except Exception:
                logger.error("binary_closing failed at tile (%d,%d)", row0, col0)
                logger.exception("")
                raise

            pbar.update(1)

    pbar.close()
    mask_mm.flush()
    logger.info("Finished binary closing")


def two_pass_remove_small_objects(mask_mm_path: str, shape: tuple[int, int],
                                  min_region: int, label_tile_size: tuple[int, int],
                                  cleaned_mm_path: str, label_mm_path: str):
    H, W = shape
    tile_h, tile_w = label_tile_size
    structure = np.ones((3, 3), dtype=bool)

    logger.info("Starting two-pass removal")
    mask_mm   = np.memmap(mask_mm_path, dtype=np.uint8,  mode="r", shape=(H, W))
    labels_mm = np.memmap(label_mm_path, dtype=np.uint32, mode="w+", shape=(H, W))

    parent = {}
    next_label = 1

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    rows = list(range(0, H, tile_h))
    cols = list(range(0, W, tile_w))
    total_tiles = len(rows) * len(cols)

    # Pass 1: labeling and merges
    pbar1 = tqdm(total=total_tiles, desc="Label & Merge")
    for row0 in rows:
        for col0 in cols:
            h = min(tile_h, H - row0)
            w = min(tile_w, W - col0)
            try:
                tile_mask = mask_mm[row0:row0 + h, col0:col0 + w].astype(bool)
                local_labels, num_locals = cc_label(tile_mask, structure=structure)
            except Exception:
                logger.error("cc_label failed at tile (%d,%d)", row0, col0)
                logger.exception("")
                raise

            if num_locals > 0:
                local_to_global = np.zeros(num_locals + 1, dtype=np.uint32)
                for loc_id in range(1, num_locals + 1):
                    gid = next_label
                    parent[gid] = gid
                    local_to_global[loc_id] = gid
                    next_label += 1

                global_tile = local_to_global[local_labels]
                labels_mm[row0:row0 + h, col0:col0 + w] = global_tile

                if row0 > 0:
                    top_row = row0 - 1
                    top_labels = labels_mm[top_row, col0:col0 + w]
                    cur_labels = labels_mm[row0, col0:col0 + w]
                    mask_nonzero = (top_labels != 0) & (cur_labels != 0) & (top_labels != cur_labels)
                    for idx in np.where(mask_nonzero)[0]:
                        union(int(top_labels[idx]), int(cur_labels[idx]))

                if col0 > 0:
                    left_col = col0 - 1
                    left_labels = labels_mm[row0:row0 + h, left_col]
                    cur_labels = labels_mm[row0:row0 + h, col0]
                    mask_nonzero = (left_labels != 0) & (cur_labels != 0) & (left_labels != cur_labels)
                    for idx in np.where(mask_nonzero)[0]:
                        union(int(left_labels[idx]), int(cur_labels[idx]))

            pbar1.update(1)

    pbar1.close()
    labels_mm.flush()

    for lbl in list(parent.keys()):
        parent[lbl] = find(lbl)

    # Pass 2: compute sizes
    sizes = {}
    pbar2 = tqdm(total=total_tiles, desc="Count Sizes")
    for row0 in rows:
        for col0 in cols:
            h = min(tile_h, H - row0)
            w = min(tile_w, W - col0)
            tile_labels = labels_mm[row0:row0 + h, col0:col0 + w]
            unique_lbls, counts = np.unique(tile_labels, return_counts=True)
            for lbl, cnt in zip(unique_lbls, counts):
                lbl = int(lbl)
                if lbl == 0:
                    continue
                root = parent[lbl]
                sizes[root] = sizes.get(root, 0) + int(cnt)
            pbar2.update(1)

    pbar2.close()
    to_remove = {root for root, cnt in sizes.items() if cnt < min_region}

    # Pass 2: write cleaned
    cleaned_mm = np.memmap(cleaned_mm_path, dtype=np.uint8, mode="w+", shape=(H, W))
    pbar3 = tqdm(total=total_tiles, desc="Write Cleaned")
    for row0 in rows:
        for col0 in cols:
            h = min(tile_h, H - row0)
            w = min(tile_w, W - col0)
            tile_labels = labels_mm[row0:row0 + h, col0:col0 + w]
            flat_lbls = tile_labels.ravel()
            unique_lbls, inverse = np.unique(flat_lbls, return_inverse=True)
            root_u = np.array([parent[int(lbl)] if lbl != 0 else 0 for lbl in unique_lbls], dtype=np.uint32)
            keep_u = np.array([1 if (r != 0 and r not in to_remove) else 0 for r in root_u], dtype=np.uint8)
            cleaned_flat = keep_u[inverse]
            cleaned_tile = cleaned_flat.reshape((h, w))
            cleaned_mm[row0:row0 + h, col0:col0 + w] = cleaned_tile
            pbar3.update(1)

    pbar3.close()
    cleaned_mm.flush()
    return label_mm_path


def main():
    parser = argparse.ArgumentParser(description="Clean a binary mask TIFF")
    parser.add_argument("--input-mask", "-i", default=DEFAULT_INPUT_MASK)
    parser.add_argument("--output-mask", "-o", default=DEFAULT_OUTPUT_MASK)
    parser.add_argument("--closing-size", "-c", type=int, default=DEFAULT_CLOSING_SIZE)
    parser.add_argument("--min-region", "-m", type=int, default=DEFAULT_MIN_REGION)
    parser.add_argument("--log-file", help="Optional path to write a log file")
    args = parser.parse_args()

    if args.log_file:
        file_handler = logging.FileHandler(args.log_file, mode="w", buffering=1)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(file_handler)

    input_path = args.input_mask
    output_path = args.output_mask
    K = args.closing_size
    min_region = args.min_region

    logger.info("Starting clean_mask")
    logger.info("input_mask=%s output_mask=%s closing_size=%d min_region=%d", input_path, output_path, K, min_region)

    tmpdir = tempfile.mkdtemp(prefix="clean_mask_", dir=TMP_BASE_DIR)
    logger.info("Created temporary directory: %s", tmpdir)
    try:
        with Env(GDAL_NUM_THREADS="ALL_CPUS"):
            with rasterio.open(input_path) as src:
                H, W = src.height, src.width
                profile = src.profile.copy()
                logger.info("Opened input mask: shape=(%d,%d)", H, W)

                mask_mm_path = os.path.join(tmpdir    # Pass 1: labeling and merges
, "mask_mm.dat")
                mask_mm = np.memmap(mask_mm_path, dtype=np.uint8, mode="w+", shape=(H, W))
                try:
                    for _, window in src.block_windows(1):
                        r0, c0 = window.row_off, window.col_off
                        h, w = window.height, window.width
                        block = src.read(1, window=window).astype(np.uint8)
                        mask_mm[r0:r0 + h, c0:c0 + w] = block
                except Exception:
                    for row0 in range(0, H, CLOSING_TILE_SIZE):
                        for col0 in range(0, W, CLOSING_TILE_SIZE):
                            h = min(CLOSING_TILE_SIZE, H - row0)
                            w = min(CLOSING_TILE_SIZE, W - col0)
                            window = Window(col0, row0, w, h)
                            block = src.read(1, window=window).astype(np.uint8)
                            mask_mm[row0:row0 + h, col0:col0 + w] = block
                mask_mm.flush()
                del mask_mm
                logger.info("Copied input mask to memmap")

        if K > 0:
            logger.info("Running binary closing")
            mask_mm = np.memmap(mask_mm_path, dtype=np.uint8, mode="r+", shape=(H, W))
            chunked_binary_closing(mask_mm, K, (CLOSING_TILE_SIZE, CLOSING_TILE_SIZE))
            del mask_mm

        if min_region > 0:
            logger.info("Running two-pass removal")
            label_mm_path = os.path.join(tmpdir, "labels_mm.dat")
            cleaned_mm_path = os.path.join(tmpdir, "cleaned_mm.dat")
            _ = np.memmap(label_mm_path, dtype=np.uint32, mode="w+", shape=(H, W))
            _ = np.memmap(cleaned_mm_path, dtype=np.uint8,  mode="w+", shape=(H, W))
            two_pass_remove_small_objects(
                mask_mm_path=mask_mm_path,
                shape=(H, W),
                min_region=min_region,
                label_tile_size=(LABEL_TILE_SIZE, LABEL_TILE_SIZE),
                cleaned_mm_path=cleaned_mm_path,
                label_mm_path=label_mm_path
            )

            logger.info("Writing cleaned mask to output")
            profile.update({"driver": "GTiff", "count": 1, "dtype": rasterio.uint8, "nodata": 255})
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            cleaned_mm = np.memmap(cleaned_mm_path, dtype=np.uint8, mode="r", shape=(H, W))
            with Env(GDAL_NUM_THREADS="ALL_CPUS"):
                with rasterio.open(output_path, "w", **profile) as dst:
                    try:
                        for _, window in dst.block_windows(1):
                            r0, c0 = window.row_off, window.col_off
                            h, w = window.height, window.width
                            block = cleaned_mm[r0:r0 + h, c0:c0 + w]
                            dst.write(block, 1, window=window)
                    except Exception:
                        for row0 in range(0, H, CLOSING_TILE_SIZE):
                            for col0 in range(0, W, CLOSING_TILE_SIZE):
                                h = min(CLOSING_TILE_SIZE, H - row0)
                                w = min(CLOSING_TILE_SIZE, W - col0)
                                window = Window(col0, row0, w, h)
                                block = cleaned_mm[row0:row0 + h, col0:col0 + w]
                                dst.write(block, 1, window=window)
            del cleaned_mm
            logger.info("Saved cleaned mask")

        else:
            logger.info("Skipping two-pass (min_region<=0)")

    except Exception:
        logger.exception("Error in main")
        raise

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        logger.info("Removed temporary directory %s", tmpdir)


if __name__ == "__main__":
    main()
