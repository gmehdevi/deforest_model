#!/usr/bin/env python3
"""
flip_raster.py

Flip any GDAL‐supported raster horizontally, vertically, or both,
"""

import os
import sys
from osgeo import gdal

gdal.UseExceptions()

FLIP_HORIZONTALLY = True
FLIP_VERTICALLY   = False

def flip_raster(in_path):
    ds = gdal.Open(in_path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Unable to open {in_path}")

    # Get original geotransform and dimensions
    gt = ds.GetGeoTransform()
    xmin, xres, xrot, ymax, yrot, yres = gt
    cols = ds.RasterXSize
    rows = ds.RasterYSize

    # Compute original extents
    xmax = xmin + xres * cols
    ymin = ymax + yres * rows

    # Determine new bounds based on flipping flags
    ulx = xmax if FLIP_HORIZONTALLY else xmin
    lrx = xmin if FLIP_HORIZONTALLY else xmax
    uly = ymin if FLIP_VERTICALLY else ymax
    lry = ymax if FLIP_VERTICALLY else ymin

    flipped_bounds = [ulx, uly, lrx, lry]

    base, ext = os.path.splitext(in_path)
    out_path = f"{base}_flipped{ext}"

    # Use GDAL Translate to flip axes as specified
    opts = gdal.TranslateOptions(
        outputBounds=flipped_bounds,
        outputType=ds.GetRasterBand(1).DataType,
        creationOptions=['TILED=YES', 'COMPRESS=LZW']
    )
    gdal.Translate(destName=out_path, srcDS=ds, options=opts)

    print(f"Flipped raster written to:\n  {out_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python flip_raster.py /path/to/raster.tif")
        sys.exit(1)
    flip_raster(sys.argv[1])
