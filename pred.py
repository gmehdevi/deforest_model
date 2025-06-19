#!/usr/bin/env python3
import os
import argparse
import tempfile
import math
from itertools import product
import logging
import shutil

import torch
import numpy as np
import rasterio
from rasterio.env import Env
from rasterio.windows import Window
import segmentation_models_pytorch as smp
from scipy.ndimage import gaussian_filter
from torchvision.transforms import ToTensor
from PIL import Image
from tqdm import tqdm

MODEL_CHECKPOINT            = "./unet_ft_enb7_dt_sa.pth"
RASTER_IN                   = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/mosaics/water_bodies_m3.tif"
OUT_MASK_TIF                = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/masks/water_bodies_m3_sa.tif"

PATCH_SIZE                  = 256
OVERLAP                     = 0.75
THRESHOLD                   = 0.5

BLUR_ENABLED                = False
BLUR_SIGMA                  = 3
TMP_DIR                     = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/tmp"

LOG_FILE                    = None

JIRI_MODE_DEFAULT           = None
SECONDARY_THRESHOLD_DEFAULT = None

logger = logging.getLogger("predict_mask")
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(console_handler)

if LOG_FILE:
    file_handler = logging.FileHandler(LOG_FILE, mode="w", buffering=1)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(file_handler)

def get_model_from_ckpt(ckpt: dict) -> torch.nn.Module:
    mtype   = ckpt["model_type"]
    enc     = ckpt["encoder_name"]
    weights = ckpt.get("encoder_weights", None)
    builders = {
        "deeplabv3+": lambda: smp.DeepLabV3Plus(encoder_name=enc, encoder_weights=weights, classes=1, activation=None),
        "fpn":       lambda: smp.FPN(encoder_name=enc, encoder_weights=weights, classes=1, activation=None),
        "unet":      lambda: smp.Unet(encoder_name=enc, encoder_weights=weights, classes=1, activation=None),
    }
    if mtype not in builders:
        raise ValueError(f"Unknown model_type `{mtype}`")
    model = builders[mtype]()
    model.load_state_dict(ckpt["model_state_dict"])
    return model

def main():
    parser = argparse.ArgumentParser("Predict deforestation mask with on-disk memmaps")
    parser.add_argument("--checkpoint", default=MODEL_CHECKPOINT, help="Path to model .pth checkpoint")
    parser.add_argument("--raster",     default=RASTER_IN,        help="Input GeoTIFF")
    parser.add_argument("--out-mask",   default=OUT_MASK_TIF,     help="Output mask GeoTIFF")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE, help="Patch size (px)")
    parser.add_argument("--overlap",    type=float, default=OVERLAP,   help="Fractional overlap [0–1)")
    parser.add_argument("--threshold",  type=float, default=THRESHOLD, help="Primary binarization threshold")
    parser.add_argument("--tmp-dir",    default=TMP_DIR,          help="Directory for memmap files (or None)")
    parser.add_argument("--log-file",   help="Optional path to write a log file")
    parser.add_argument("--jiri-mode",  action="store_true", default=JIRI_MODE_DEFAULT, help="Activate Jiri mode")
    parser.add_argument("--secondary-threshold", type=float, default=SECONDARY_THRESHOLD_DEFAULT, help="Secondary threshold for Jiri mode")
    args = parser.parse_args()

    if args.log_file:
        fh = logging.FileHandler(args.log_file, mode="w", buffering=1)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    logger.info(f"Loaded checkpoint: {os.path.basename(args.checkpoint)}")
    model = get_model_from_ckpt(ckpt).to(device).eval()
    to_tensor = ToTensor()

    tmpdir = args.tmp_dir or tempfile.mkdtemp()
    os.makedirs(tmpdir, exist_ok=True)
    logger.info(f"Temporary directory: {tmpdir}")

    sum_path   = os.path.join(tmpdir, "prob_sum.dat")
    count_path = os.path.join(tmpdir, "count.dat")
    avg_path   = os.path.join(tmpdir, "avg_prob.dat")
    mask_path  = os.path.join(tmpdir, "mask_bin.dat")
    vote_path  = os.path.join(tmpdir, "vote_map.dat")

    logger.info("PASS 1: building memmaps for patch-based inference")
    with Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(args.raster) as src:
            height, width = src.height, src.width

            stride   = max(1, int(args.patch_size * (1 - args.overlap)))
            coverage = math.ceil(args.patch_size / stride)
            max_count = coverage * coverage
            count_dtype = "uint8" if max_count <= 255 else "uint16"
            logger.info(f"stride={stride}, coverage={coverage}, max overlap={max_count}, count dtype={count_dtype}")

            if not args.jiri_mode:
                prob_sum = np.memmap(sum_path, dtype="float32", mode="w+", shape=(height, width))
            else:
                prob_sum = None

            count     = np.memmap(count_path, dtype=count_dtype, mode="w+", shape=(height, width))

            if args.jiri_mode:
                vote_map = np.memmap(vote_path, dtype="uint8", mode="w+", shape=(height, width))
            else:
                vote_map = None

            rows = list(range(0, height - args.patch_size + 1, stride))
            if rows[-1] != height - args.patch_size:
                rows.append(height - args.patch_size)
            cols = list(range(0, width  - args.patch_size + 1, stride))
            if cols[-1] != width - args.patch_size:
                cols.append(width - args.patch_size)

            total = len(rows) * len(cols)
            logger.info(f"{total} patches to process")

            for (r, c) in tqdm(product(rows, cols), total=total, desc="Inference"):
                win = Window(c, r, args.patch_size, args.patch_size)
                raw = src.read(window=win)

                if np.all(raw == 0):
                    continue

                if BLUR_ENABLED and BLUR_SIGMA > 0:
                    raw = gaussian_filter(raw.astype(np.float32), sigma=(0, BLUR_SIGMA, BLUR_SIGMA))
                    raw = np.clip(raw, 0, 255).astype(np.uint8)
                else:
                    raw = raw.astype(np.uint8)

                img_hwc = np.moveaxis(raw, 0, -1)
                pil     = Image.fromarray(img_hwc).resize((args.patch_size, args.patch_size), Image.BILINEAR)
                arr     = np.array(pil).astype(np.float32)
                inp     = to_tensor(arr).unsqueeze(0).to(device)

                with torch.no_grad():
                    out  = model(inp)
                    prob = torch.sigmoid(out)[0, 0].cpu().numpy()

                count[r:r+args.patch_size, c:c+args.patch_size] += 1

                if args.jiri_mode:
                    m = (prob > args.threshold).astype(np.uint8)
                    vote_map[r:r+args.patch_size, c:c+args.patch_size] += m
                else:
                    prob_sum[r:r+args.patch_size, c:c+args.patch_size] += prob

            if prob_sum is not None:
                prob_sum.flush()
                prob_sum._mmap.close()
            count._mmap.close()
            if vote_map is not None:
                vote_map._mmap.close()

    logger.info("PASS 2: building final mask")

    if not args.jiri_mode:
        prob_sum = np.memmap(sum_path, dtype="float32", mode="r", shape=(height, width))
    else:
        vote_map = np.memmap(vote_path, dtype="uint8", mode="r", shape=(height, width))

    count    = np.memmap(count_path, dtype=count_dtype, mode="r", shape=(height, width))
    mask_bin = np.memmap(mask_path, dtype="uint8", mode="w+", shape=(height, width))

    if not args.jiri_mode:
        avg_prob = np.memmap(avg_path, dtype="float32", mode="w+", shape=(height, width))
        for (r, c) in tqdm(product(rows, cols), total=total, desc="Building mask"):
            h = min(args.patch_size, height - r)
            w = min(args.patch_size, width  - c)

            ps = prob_sum[r:r+h, c:c+w]
            ct = count   [r:r+h, c:c+w]
            a  = ps / np.maximum(ct, 1)
            m  = (a > args.threshold).astype(np.uint8)

            avg_prob[r:r+h, c:c+w] = a
            mask_bin[r:r+h, c:c+w] = m

        avg_prob.flush()
        avg_prob._mmap.close()
        prob_sum._mmap.close()

    else:
        if args.secondary_threshold is not None:
            secondary_threshold = args.secondary_threshold
        else:
            secondary_threshold = math.ceil(max_count / 2)

        logger.info(f"Jiri mode active: max_count={max_count}, secondary_threshold={secondary_threshold}")

        for (r, c) in tqdm(product(rows, cols), total=total, desc="Building Jiri mask"):
            h = min(args.patch_size, height - r)
            w = min(args.patch_size, width  - c)

            vm = vote_map[r:r+h, c:c+w]
            m  = (vm >= secondary_threshold).astype(np.uint8)

            mask_bin[r:r+h, c:c+w] = m

        vote_map._mmap.close()

    mask_bin.flush()

    logger.info("PASS 3: writing output GeoTIFF")
    with rasterio.open(args.raster) as src:
        profile = src.profile.copy()
        height, width = src.height, src.width

    profile.update({
        "driver": "GTiff",
        "count":  1,
        "dtype":  rasterio.uint8,
        "nodata": 255
    })
    os.makedirs(os.path.dirname(args.out_mask) or ".", exist_ok=True)

    with Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(args.out_mask, "w", **profile) as dst:
            try:
                windows = list(dst.block_windows(1))
            except Exception:
                windows = []
                for r in rows:
                    for c in cols:
                        h = min(args.patch_size, height - r)
                        w = min(args.patch_size, width  - c)
                        win = Window(c, r, w, h)
                        windows.append((None, win))

            logger.info(f"Writing {len(windows)} windows to output")
            for _, win in tqdm(windows, desc="Writing output"):
                r0, c0 = win.row_off, win.col_off
                h,  w  = win.height,   win.width
                block  = mask_bin[r0:r0+h, c0:c0+w]
                dst.write(block, 1, window=win)

    mask_bin._mmap.close()

    if not args.tmp_dir:
        for fn in (sum_path, count_path, avg_path, mask_path, vote_path):
            try:
                os.remove(fn)
            except:
                pass
        try:
            os.rmdir(tmpdir)
        except:
            pass

    logger.info(f"Saved mask to {args.out_mask}")

if __name__ == "__main__":
    main()
