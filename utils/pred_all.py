#!/usr/bin/env python3
"""
Batch‐predict a deforestation mask GeoTIFF for every model checkpoint within a directory
and every combination of parameters.
"""

import os
import sys
import subprocess
from itertools import product


CHECKPOINTS_DIR = "./new_checkpoints"

PREDICTOR_SCRIPT = "pred.py"

RASTER = "/mnt/Gabriel/deforest/mosaics/mosaic_4.tif"

OUT_DIR = "/mnt/Gabriel/deforest/mosaics/new_masks_m6"

PATCH_SIZES   = [256]
OVERLAPS      = [0.75]
THRESHOLDS    = [0.75]
MIN_REGIONS   = [10000]
CLOSINGS      = [10]
BLUR_SIGMAS   = [0] 

PYTHON = sys.executable

# ──────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    checkpoints = sorted(
        f for f in os.listdir(CHECKPOINTS_DIR)
        if f.lower().endswith(".pth")
    )
    if not checkpoints:
        print(f"[ERROR] No .pth files found in {CHECKPOINTS_DIR}", file=sys.stderr)
        sys.exit(1)

    for ckpt_filename in checkpoints:
        ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_filename)
        model_stem = os.path.splitext(ckpt_filename)[0]

        for (ps, ov, thr, mr, cl, bsig) in product(
            PATCH_SIZES, OVERLAPS, THRESHOLDS, MIN_REGIONS, CLOSINGS, BLUR_SIGMAS
        ):
            out_name = (
                f"{model_stem}"
                f"_ps{ps}"
                f"_ov{ov}"
                f"_thr{thr}"
                f"_min{mr}"
                f"_cls{cl}"
            )
            if bsig > 0:
                out_name += f"_blur{bsig}"
            out_name += ".tif"
            out_mask = os.path.join(OUT_DIR, out_name)

            cmd = [
                PYTHON, PREDICTOR_SCRIPT,
                "--checkpoint", ckpt_path,
                "--raster",      RASTER,
                "--out_mask",    out_mask,
                "--patch_size",  str(ps),
                "--overlap",     str(ov),
                "--threshold",   str(thr),
                "--min_region",  str(mr),
                "--closing",     str(cl),
            ]
            if bsig > 0:
                cmd += ["--blur", "--sigma", str(bsig)]

            print(">>>", " ".join(cmd))
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError:
                print(f"[WARN] Failed: {model_stem} @ ps={ps},ov={ov},thr={thr},…", file=sys.stderr)

    print("All done.")

if __name__ == "__main__":
    main()
