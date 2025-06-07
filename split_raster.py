#!/usr/bin/env python3
"""
Split a GeoTIFF into N rectangular tiles of similar shape
"""

import os
import math
import argparse
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine

INPUT_TIF_DEFAULT = "/mnt/Gabriel/deforest/mosaics/mosaic_3.tif"
NUM_PARTS_DEFAULT = 64
OUTPUT_DIR_DEFAULT = "/mnt/Gabriel/deforest/mosaics/mosaic_3_parts"


def _choose_grid(n_parts, width, height):

    best = None
    ar = width / height
    for r in range(1, int(math.sqrt(n_parts)) + 1):
        if n_parts % r != 0:
            continue
        c = n_parts // r
        tile_ar = (width * r) / (height * c)
        score = abs(math.log(tile_ar))
        if best is None or score < best[0]:
            best = (score, r, c)
    if best is None:
        return 1, n_parts
    return best[1], best[2]


def split_raster_tiles(input_tif, n_parts, out_dir):
    with rasterio.open(input_tif) as src:
        w, h = src.width, src.height
        basename = os.path.splitext(os.path.basename(input_tif))[0]
        rows, cols = _choose_grid(n_parts, w, h)

        h_base, h_rem = divmod(h, rows)
        w_base, w_rem = divmod(w, cols)
        row_heights = [h_base + (1 if i < h_rem else 0) for i in range(rows)]
        col_widths  = [w_base + (1 if j < w_rem else 0) for j in range(cols)]

        os.makedirs(out_dir, exist_ok=True)

        idx = 1
        y_off = 0
        for i in range(rows):
            tile_h = row_heights[i]
            x_off = 0
            for j in range(cols):
                tile_w = col_widths[j]
                window = Window(x_off, y_off, tile_w, tile_h)
                transform = src.window_transform(window)

                out_path = os.path.join(
                    out_dir, f"{basename}_part_{idx:03d}.tif"
                )
                profile = src.profile.copy()
                profile.update({
                    "height": tile_h,
                    "width":  tile_w,
                    "transform": transform
                })

                with rasterio.open(out_path, "w", **profile) as dst:
                    dst.write(src.read(window=window))
                print(f"Wrote {out_path}")

                idx += 1
                x_off += tile_w
            y_off += tile_h


def main():
    parser = argparse.ArgumentParser(
        description="Split a GeoTIFF into N rectangular tiles."
    )
    parser.add_argument(
        "--input", "-i",
        default=INPUT_TIF_DEFAULT,
        help=f"Input GeoTIFF (default: %(default)s)"
    )
    parser.add_argument(
        "--num-parts", "-n",
        type=int,
        default=NUM_PARTS_DEFAULT,
        help=f"Number of output tiles (default: %(default)s)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=OUTPUT_DIR_DEFAULT,
        help=f"Directory to write tiles (default: %(default)s)"
    )
    args = parser.parse_args()

    split_raster_tiles(args.input, args.num_parts, args.output_dir)


if __name__ == "__main__":
    main()
