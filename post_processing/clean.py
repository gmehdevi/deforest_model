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

INPUT_MASK = (
    "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3_removed.tif"
)
OUTPUT_MASK = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3_removed_cleaned.tif"
CLOSING_SIZE = 11
MIN_REGION = 100
TILE_SIZE = 1024
LOG_FILE = None


def setup_logger(log_file: str = LOG_FILE) -> logging.Logger:
    logger = logging.getLogger("clean_mask_opt")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, mode="w")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class UnionFind:
    def __init__(self):
        self.parent: dict[int, int] = {}
        self.sizes: dict[int, int] = {}

    def make_set(self, label: int, size: int = 0) -> None:
        self.parent[label] = label
        self.sizes[label] = size

    def find(self, x: int) -> int:
        if x == 0:
            return 0
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra

        sa = self.sizes.get(ra, 0)
        sb = self.sizes.get(rb, 0)
        if sa < sb:
            ra, rb = rb, ra
            sa, sb = sb, sa

        self.parent[rb] = ra
        self.sizes[ra] = sa + sb
        del self.sizes[rb]
        return ra


def merge_boundary(neighbor_line: np.ndarray, current_line: np.ndarray, uf: UnionFind):
    mask = (neighbor_line != 0) & (current_line != 0) & (neighbor_line != current_line)
    for idx in np.nonzero(mask)[0]:
        uf.union(int(neighbor_line[idx]), int(current_line[idx]))


def process_tiles(
    src: rasterio.io.DatasetReader,
    labels_mm_path: str,
    K: int,
    tile_size: int,
    uf: UnionFind,
) -> tuple[int, int, tuple[range, range]]:
    H, W = src.height, src.width
    r = K // 2
    close_struct = np.ones((K, K), dtype=bool)
    conn_struct = np.ones((3, 3), dtype=bool)

    labels_mm = np.memmap(labels_mm_path, dtype=np.uint32, mode="w+", shape=(H, W))
    next_label = 1

    rows = range(0, H, tile_size)
    cols = range(0, W, tile_size)
    total = len(list(rows)) * len(list(cols))
    pbar = tqdm(total=total, desc="Closing+Labeling")

    for row0 in rows:
        for col0 in cols:
            h = min(tile_size, H - row0)
            w = min(tile_size, W - col0)

            r0 = max(0, row0 - r)
            c0 = max(0, col0 - r)
            r1 = min(H, row0 + h + r)
            c1 = min(W, col0 + w + r)
            window = Window(c0, r0, c1 - c0, r1 - r0)
            block = src.read(1, window=window).astype(bool)

            closed = binary_closing(block, structure=close_struct)

            off_r = row0 - r0
            off_c = col0 - c0
            central = closed[off_r : off_r + h, off_c : off_c + w]

            local_lbl, nloc = cc_label(central, structure=conn_struct)
            if nloc > 0:
                uniq, cnts = np.unique(local_lbl, return_counts=True)
                local2glob = np.zeros(nloc + 1, dtype=np.uint32)
                for loc, cnt in zip(uniq, cnts):
                    if loc == 0:
                        continue
                    gid = next_label
                    uf.make_set(gid, size=int(cnt))
                    local2glob[loc] = gid
                    next_label += 1

                global_tile = local2glob[local_lbl]
                labels_mm[row0 : row0 + h, col0 : col0 + w] = global_tile

                if row0 > 0:
                    merge_boundary(
                        labels_mm[row0 - 1, col0 : col0 + w], global_tile[0, :], uf
                    )
                if col0 > 0:
                    merge_boundary(
                        labels_mm[row0 : row0 + h, col0 - 1], global_tile[:, 0], uf
                    )

            pbar.update(1)

    pbar.close()
    labels_mm.flush()
    return H, W, (rows, cols)


def finalize_unionfind(uf: UnionFind):
    for lbl in list(uf.parent.keys()):
        uf.parent[lbl] = uf.find(lbl)


def filter_and_write(
    labels_mm_path: str,
    cleaned_mm_path: str,
    output_path: str,
    profile: dict,
    uf: UnionFind,
    min_region: int,
    tile_size: tuple[int, int],
) -> None:
    H, W = profile["height"], profile["width"]
    th, tw = tile_size

    valid_roots = {root for root, sz in uf.sizes.items() if sz >= min_region}

    labels_mm = np.memmap(labels_mm_path, dtype=np.uint32, mode="r", shape=(H, W))
    cleaned_mm = np.memmap(cleaned_mm_path, dtype=np.uint8, mode="w+", shape=(H, W))

    for row0 in range(0, H, th):
        for col0 in range(0, W, tw):
            h = min(th, H - row0)
            w = min(tw, W - col0)

            tile = labels_mm[row0 : row0 + h, col0 : col0 + w]
            flat = tile.ravel()

            uniq, inv = np.unique(flat, return_inverse=True)
            roots = np.array(
                [uf.find(int(u)) if u != 0 else 0 for u in uniq], dtype=np.uint32
            )

            keep = np.isin(roots, list(valid_roots))
            cleaned_flat = keep[inv].astype(np.uint8)
            cleaned_mm[row0 : row0 + h, col0 : col0 + w] = cleaned_flat.reshape((h, w))

    cleaned_mm.flush()

    with Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(output_path, "w", **profile) as dst:
            for _, window in dst.block_windows(1):
                r0, c0 = window.row_off, window.col_off
                h, w = window.height, window.width
                dst.write(cleaned_mm[r0 : r0 + h, c0 : c0 + w], 1, window=window)


def main():
    parser = argparse.ArgumentParser(description="Clean a binary mask TIFF")
    parser.add_argument(
        "--input-mask", "-i", default=INPUT_MASK, help="Path to input binary mask TIFF"
    )
    parser.add_argument(
        "--output-mask", "-o", default=OUTPUT_MASK, help="Path for cleaned output TIFF"
    )
    parser.add_argument(
        "--closing-size",
        "-c",
        type=int,
        default=CLOSING_SIZE,
        help="Kernel size for binary closing (odd integer)",
    )
    parser.add_argument(
        "--min-region",
        "-m",
        type=int,
        default=MIN_REGION,
        help="Minimum connected‐component size to keep",
    )
    parser.add_argument(
        "--tile-size",
        "-t",
        type=int,
        default=TILE_SIZE,
        help="Tile edge length for processing",
    )
    parser.add_argument(
        "--log-file", default=LOG_FILE, help="Optional path to write a log file"
    )
    args = parser.parse_args()

    logger = setup_logger(args.log_file)
    logger.info("Starting optimized clean_mask (modular)")

    tmpdir = tempfile.mkdtemp(prefix="clean_mask_opt_")
    labels_mm_path = os.path.join(tmpdir, "labels_mm.dat")
    cleaned_mm_path = os.path.join(tmpdir, "cleaned_mm.dat")
    uf = UnionFind()

    try:
        with Env(GDAL_NUM_THREADS="ALL_CPUS"):
            with rasterio.open(args.input_mask) as src:
                H, W, _ = process_tiles(
                    src, labels_mm_path, args.closing_size, args.tile_size, uf, logger
                )
                profile = src.profile.copy()
                profile.update(
                    {
                        "driver": "GTiff",
                        "count": 1,
                        "dtype": rasterio.uint8,
                        "nodata": 255,
                    }
                )

        finalize_unionfind(uf)

        filter_and_write(
            labels_mm_path,
            cleaned_mm_path,
            args.output_mask,
            profile,
            uf,
            args.min_region,
            (args.tile_size, args.tile_size),
        )

        logger.info("Cleaning complete: %s", args.output_mask)

    except Exception:
        logger.exception("Error in optimized clean_mask")
        raise

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        logger.info("Cleaned up temporary data")


if __name__ == "__main__":
    main()
