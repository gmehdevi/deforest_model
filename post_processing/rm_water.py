#!/usr/bin/env python3
import os
import argparse
import tempfile
import logging

import numpy as np
import rasterio
from rasterio.env import Env
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
from tqdm import tqdm

# ------------------------------------------------------------------------------
RASTER        = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/mosaics/water_bodies_m3.tif"
IN_MASK       = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3.tif"
OUT_MASK      = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3_removed3.tif"
NDBR_TH       = 0.15
BRIGHTNESS_TH = 185.0
STD_TH        = 4.0
WINDOW_SIZE   = 7
TMPDIR = None

logger = logging.getLogger("remove_water_memmap")
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(ch)

def compute_local_std_block(int_blk, win):
    mean = uniform_filter(int_blk, size=win, mode="reflect")
    mean2 = uniform_filter(int_blk * int_blk, size=win, mode="reflect")
    return np.sqrt(np.maximum(mean2 - mean * mean, 0.0))

def main():
    p = argparse.ArgumentParser(
        description="Remove predicted‑1 pixels over water, using on‑disk memmaps."
    )
    p.add_argument(
        "--tmpdir", "-t",
        default=TMPDIR,
        help="Base directory in which to create a unique temp folder (default: TMPDIR env or system temp)."
    )
    p.add_argument("--raster", "-r", default=RASTER,
        help="RGB GeoTIFF (bands 1=R,2=G,3=B).")
    p.add_argument("--in-mask", "-m", default=IN_MASK,
        help="Binary mask TIFF (0/1).")
    p.add_argument("--out-mask", "-o", default=OUT_MASK,
        help="Output mask TIFF (0/1, water removed).")
    p.add_argument("--ndbr-th", type=float, default=NDBR_TH)
    p.add_argument("--brightness-th", type=float, default=BRIGHTNESS_TH)
    p.add_argument("--std-th", type=float, default=STD_TH)
    p.add_argument("--window-size", type=int, default=WINDOW_SIZE,
        help="Size of the local window for standard deviation (pixels).")
    args = p.parse_args()

    base = args.tmpdir or tempfile.gettempdir()
    tmpdir = tempfile.mkdtemp(prefix="rmw_", dir=base)
    os.makedirs(tmpdir, exist_ok=True)

    with rasterio.open(args.raster) as src:
        H, W = src.height, src.width
        R = np.memmap(os.path.join(tmpdir, "R.dat"), dtype="float32", mode="w+", shape=(H, W))
        G = np.memmap(os.path.join(tmpdir, "G.dat"), dtype="float32", mode="w+", shape=(H, W))
        B = np.memmap(os.path.join(tmpdir, "B.dat"), dtype="float32", mode="w+", shape=(H, W))
        mask_in = np.memmap(os.path.join(tmpdir, "mask_in.dat"), dtype="uint8", mode="w+", shape=(H, W))
        block = 512
        for i in range(0, H, block):
            for j in range(0, W, block):
                h = min(block, H - i)
                w = min(block, W - j)
                win = Window(j, i, w, h)
                bands = src.read([1, 2, 3], window=win).astype(np.float32)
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

    del R, G, B, mask_in
    R = np.memmap(os.path.join(tmpdir, "R.dat"), dtype="float32", mode="r", shape=(H, W))
    G = np.memmap(os.path.join(tmpdir, "G.dat"), dtype="float32", mode="r", shape=(H, W))
    B = np.memmap(os.path.join(tmpdir, "B.dat"), dtype="float32", mode="r", shape=(H, W))
    mask_in = np.memmap(os.path.join(tmpdir, "mask_in.dat"), dtype="uint8", mode="r", shape=(H, W))

    mask_out = np.memmap(os.path.join(tmpdir, "mask_out.dat"), dtype="uint8", mode="w+", shape=(H, W))

    blk = 512
    for i in tqdm(range(0, H, blk), desc="rows"):
        for j in range(0, W, blk):
            h = min(blk, H - i)
            w = min(blk, W - j)

            r_blk = R[i:i+h, j:j+w]
            g_blk = G[i:i+h, j:j+w]
            b_blk = B[i:i+h, j:j+w]
            m_blk = mask_in[i:i+h, j:j+w].astype(bool)

            inten = (r_blk + g_blk + b_blk) / 3.0
            std_block = compute_local_std_block(inten, win=args.window_size)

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

    for fname in ["R.dat", "G.dat", "B.dat", "mask_in.dat", "mask_out.dat"]:
        try:
            os.remove(os.path.join(tmpdir, fname))
        except OSError:
            pass
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass

if __name__ == "__main__":
    main()
