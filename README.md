# Forested Area Detection

A Python and PyTorch pipeline for preparing image and mask datasets, training forest segmentation models and producing georeferenced predictions on large rasters. The work supported forest monitoring and preparation of data for tree species classification.

The repository covers the full processing chain: polygon labels to training patches, model training, overlapping raster inference and mask refinement.

![Four-stage forest detection pipeline: imagery and polygon labels, dataset preparation and training, overlapping raster prediction, and cleaned georeferenced output.](docs/images/overview.svg)

*Illustrative pipeline, not a model output.*

## Main capabilities

- Generate paired image and mask patches from georeferenced imagery and vector labels.
- Compare U-Net, FPN and DeepLabV3+ models, loss functions and training settings.
- Inspect predictions against labelled patches in an interactive viewer.
- Process large rasters using windowed reads and temporary memory-mapped arrays.
- Combine overlapping predictions and export a single-band GeoTIFF.
- Refine masks with morphological cleanup and water-removal tools.

## Setup

Run commands from the repository root in a Python environment with the geospatial dependencies installed:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency list pins GDAL to `3.8.4`. Check that it is compatible with the native GDAL installation on your machine. Training selects CUDA when available and otherwise uses the CPU.

Training data and model checkpoints are supplied separately. Replace the example paths below with your own files.

## Prepare training data

`create_dataset.py` expects ZIP archives containing a raster and its world file, together with a polygon dataset such as a GeoPackage or shapefile. The default coordinate reference system is `EPSG:5514`; use `--crs` when a different system is required.

```bash
python create_dataset.py \
  --zip_folder path/to/imagery_archives \
  --vector path/to/forest_polygons.gpkg \
  --out_img_dir data/images \
  --out_mask_dir data/masks
```

The default output is matching `.npy` image and mask files. The training loader expects the `images` and `masks` subdirectories and pairs their sorted filenames. `--preview_png` produces inspection images instead of the training arrays.

## Train and inspect

Edit [`config.ini`](config.ini), especially `data_dir`, `model_output`, `model_type`, `loss_type` and the training settings. The trainer reads this file from the current directory:

```bash
python train.py
```

Training writes the selected checkpoint and visual comparisons. To inspect a checkpoint against labelled patches:

```bash
python eval_interactive.py \
  --checkpoint path/to/model.pth \
  --data_dir data/images \
  --mask_dir data/masks
```

## Predict a raster

```bash
mkdir -p outputs scratch
python pred.py \
  --checkpoint path/to/model.pth \
  --raster path/to/imagery.tif \
  --out-mask outputs/forest_mask.tif \
  --tmp-dir scratch
```

Patch size, overlap and prediction thresholds are configurable. Temporary arrays require disk space proportional to raster size. The output retains the source georeferencing and can be inspected in QGIS.

## Code map

| File or directory | Purpose |
|---|---|
| `create_dataset.py` | Rasterise labels and extract image/mask patches |
| `train.py` | Dataset loading, augmentation, training and checkpoints |
| `pred.py` | Windowed inference and prediction aggregation |
| `eval_interactive.py` | Interactive image, label and prediction comparisons |
| `post_processing/` | Mask cleanup and water filtering |
| `utils/` | Raster preparation and batch-processing helpers |

Several utilities retain local default paths. Pass explicit paths or review their settings before use.
