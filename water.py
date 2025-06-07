#!/usr/bin/env python3
import os
import argparse
import tempfile
import math
import logging

import numpy as np
import rasterio
from rasterio.env import Env
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
from tqdm import tqdm

DEFAULT_RASTER        = "/mnt/Gabriel/deforest/mosaics/mosaic_3.tif"
DEFAULT_IN_MASK       = "/mnt/Gabriel/deforest/mosaics/masks/mosaic_3.tif"
DEFAULT_OUT_MASK      = "/mnt/Gabriel/deforest/mosaics/masks/mosaic_3_no_water.tif"
DEFAULT_NDBR_TH       = 0.25
DEFAULT_BRIGHTNESS_TH = 200.0
DEFAULT_STD_TH        = 8.0
DEFAULT_WINDOW_SIZE   = 3

logger = logging.getLogger("remove_water_memmap")
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(ch)

def compute_local_std_block(int_blk, win):
    mean = uniform_filter(int_blk, size=3, mode="reflect")
    mean2 = uniform_filter(int_blk*int_blk, size=3, mode="reflect")
    std = np.sqrt(np.maximum(mean2 - mean*mean, 0.0))
    return std[1:-1,1:-1]

def main():
    p = argparse.ArgumentParser(
        description="Remove predicted‐1 pixels over water, using on‐disk memmaps."
    )
    p.add_argument("--raster", "-r", default=DEFAULT_RASTER,
        help="RGB GeoTIFF (bands 1=R,2=G,3=B).")
    p.add_argument("--in-mask", "-m", default=DEFAULT_IN_MASK,
        help="Binary mask TIFF (0/1).")
    p.add_argument("--out-mask", "-o", default=DEFAULT_OUT_MASK,
        help="Output mask TIFF (0/1, water removed).")
    p.add_argument("--ndbr-th", type=float, default=DEFAULT_NDBR_TH)
    p.add_argument("--brightness-th", type=float, default=DEFAULT_BRIGHTNESS_TH)
    p.add_argument("--std-th", type=float, default=DEFAULT_STD_TH)
    p.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    args = p.parse_args()

    tmpdir = tempfile.mkdtemp(prefix="rmw_")
    os.makedirs(tmpdir, exist_ok=True)
    rpath = os.path.join(tmpdir, "R.dat")
    gpath = os.path.join(tmpdir, "G.dat")
    bpath = os.path.join(tmpdir, "B.dat")
    mpath = os.path.join(tmpdir, "mask_in.dat")

    with rasterio.open(args.raster) as src:
        H, W = src.height, src.width
        profile = src.profile.copy()
        R = np.memmap(rpath, dtype="float32", mode="w+", shape=(H, W))
        G = np.memmap(gpath, dtype="float32", mode="w+", shape=(H, W))
        B = np.memmap(bpath, dtype="float32", mode="w+", shape=(H, W))
        mask_in = np.memmap(mpath, dtype="uint8", mode="w+", shape=(H, W))
        block = 512
        for i in range(0, H, block):
            for j in range(0, W, block):
                h = min(block, H - i)
                w = min(block, W - j)
                win = Window(j, i, w, h)
                bands = src.read([1,2,3], window=win).astype(np.float32)
                R[i:i+h, j:j+w] = bands[0]
                G[i:i+h, j:j+w] = bands[1]
                B[i:i+h, j:j+w] = bands[2]
    with rasterio.open(args.in_mask) as msrc:
        for i in range(0, H, block):
            for j in range(0, W, block):
                h = min(block, H - i)
                w = min(block, W - j)
                win = Window(j, i, w, h)
                mask_in[i:i+h, j:j+w] = msrc.read(1, window=win)

    R.flush(); G.flush(); B.flush(); mask_in.flush()
    del R, G, B, mask_in
    R = np.memmap(rpath, dtype="float32", mode="r", shape=(H, W))
    G = np.memmap(gpath, dtype="float32", mode="r", shape=(H, W))
    B = np.memmap(bpath, dtype="float32", mode="r", shape=(H, W))
    mask_in = np.memmap(mpath, dtype="uint8", mode="r", shape=(H, W))

    outpath = os.path.join(tmpdir, "mask_out.dat")
    mask_out = np.memmap(outpath, dtype="uint8", mode="w+", shape=(H, W))

    blk = 512
    for i in tqdm(range(0, H, blk), desc="rows"):
        for j in range(0, W, blk):
            h = min(blk, H - i)
            w = min(blk, W - j)
            i0 = max(0, i-1); j0 = max(0, j-1)
            i1 = min(H, i+h+1); j1 = min(W, j+w+1)
            inten_block = (R[i0:i1,j0:j1] + G[i0:i1,j0:j1] + B[i0:i1,j0:j1]) / 3.0
            std_block = compute_local_std_block(inten_block, win=3)
            r_blk = R[i:i+h, j:j+w]
            g_blk = G[i:i+h, j:j+w]
            b_blk = B[i:i+h, j:j+w]
            m_blk = mask_in[i:i+h, j:j+w].astype(bool)
            eps = 1e-6
            ndbr = (b_blk - r_blk) / (b_blk + r_blk + eps)
            cond_ndbr = ndbr > args.ndbr_th
            cond_bright = (r_blk + g_blk + b_blk) < args.brightness_th
            cond_color = (b_blk > g_blk) & (g_blk > r_blk)
            cond_std = std_block < args.std_th
            water = cond_ndbr & cond_bright & cond_color & cond_std
            out_blk = m_blk.copy()
            out_blk[water & m_blk] = False
            mask_out[i:i+h, j:j+w] = out_blk.astype(np.uint8)

    mask_out.flush()
    del R, G, B, mask_in

    with rasterio.open(args.raster) as src:
        prof = src.profile.copy()
    prof.update(driver="GTiff", dtype="uint8", count=1, nodata=255)
    os.makedirs(os.path.dirname(args.out_mask) or ".", exist_ok=True)

    with Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(args.out_mask, "w", **prof) as dst:
            for ji, win in dst.block_windows(1):
                r0, c0 = win.row_off, win.col_off
                h, w = win.height, win.width
                dst.write(mask_out[r0:r0+h, c0:c0+w], 1, window=win)

    for f in (rpath, gpath, bpath, mpath, outpath):
        try: os.remove(f)
        except: pass
    try: os.rmdir(tmpdir)
    except: pass

if __name__ == "__main__":
    main()
