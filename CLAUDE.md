# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EllipssianNet is a deep learning model for ellipse detection and localization in images. It uses a modified ResNet18 encoder with three specialized decoder heads that output gradient maps, center probability maps, and covariance maps. Detected ellipses are filtered using score-based metrics and FAISS-powered Non-Maximum Suppression.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate ellipssianNet
```

Requires Python 3.10, PyTorch 2.4.0, CUDA 12.4. numpy is pinned to 1.26.4 (see constraints.txt).

## Commands

### Inference
```bash
python run.py --img_path "path/to/image"                 # base EllipssianNet (model/EllipssianNet.pth)
python run_soft.py --img_path "path/to/image"            # ElliNetSoft (model/ElliNetSoft.pth)
```

### Dataset Creation
```bash
python create_dataset.py --batch 100 --save_path "path/to/save" --render True       # classic (random-color Voronoi)
python create_soft_dataset.py --batch 100 --save_path "path/to/save" --render True  # soft (BFS color-interpolated Voronoi)
```
Both support batched iteration with `--iteration` and `--begin_batch` for large-scale generation. Output subdirs used by training/eval: `voronoi/` (RGB input), `gradient/`, `center/`, `cov_cholesky_norm/` (training GT), `cov_raw/` (eval GT).

### Training
```bash
# Base model
python train.py --dataset_path "path" --chkpoint_save_path "path" --epoch 100 --dataset_num 50000 --batch_size 10

# ElliNetSoft — Mixed strategy (classic + soft datasets, full LR 1e-4→1e-6). Preferred variant.
python train_soft.py --classic_dataset_path "path" --soft_dataset_path "path" --pretrained_path model/EllipssianNet.pth --chkpoint_save_path "path"

# ElliNetSoft — Fine-tuning strategy (soft only, low LR 1e-6→1e-7). Underperforms; kept for comparison.
python train_soft_fine.py --dataset_path "path" --pretrained_path model/EllipssianNet.pth --chkpoint_save_path "path"

# NoGrad variant (drops gradient head + attention)
python train_nograd.py --dataset_path "path" --chkpoint_save_path "path" --chkpoint_load_path "path"
```

### Evaluation
Evaluation scripts compute per-head MSE (gradient/center/covariance) in log-Cholesky space and write results to a `--log_file`. Results are checked into repo (`eval_*.txt`).
```bash
python evaluate_pure.py --dataset_path "path" --model_path "dir" --cov_loss mse   # single base model
python evaluate_3models.py --original_model ... --soft_mixed_model ... --soft_fine_model ...           # per-dataset (classic vs soft)
python evaluate_3models_combined.py --original_model ... --soft_mixed_model ... --soft_fine_model ...  # combined classic+soft
python evaluate_nograd.py --nograd_model ... --original_model model/EllipssianNet.pth                  # NoGrad vs base
```

### Analysis Utilities
- `plot_cholesky_distribution.py` — histograms of Cholesky params (a, b, c) in raw vs log space
- `check_cov.py` — inspect predicted covariance on sample images
- `transpose_cov.py` — batch-transpose covariance `.npy` files in a directory
- `copy_last_10k.py --src --dst --num` — split off a held-out eval subset from the tail of a dataset

Shell script wrappers: `run.sh`, `create_dataset.sh`, `train.sh`.

## Architecture

### Model (`model/EllipssianNet.py`)
- **Encoder**: ResNet18 modified to 16x downsampling (layer4 stride changed from 2 to 1)
- **Three decoder heads**, each using transposed convolutions to upsample back to input resolution (480×640):
  - **Gradient decoder**: sigmoid output for distance-based gradient maps
  - **Center decoder**: sigmoid output for center probability heatmaps
  - **Covariance decoder**: 3-channel output (Cholesky decomposition parameters a, b, c)
- **Attention mechanism**: gradient output is upsampled and used as an attention mask on encoder features before feeding center and covariance decoders

### Inference Pipeline (`model/manager.py` — `EllipssianNetManager`)
- Float16 mixed-precision inference
- Center extraction via `skimage.feature.peak_local_max`
- Covariance denormalization from log-expm1 space
- Scoring: MSE + STD between predicted and reconstructed heatmaps
- NMS: FAISS spatial indexing with shape similarity (aspect ratio + angle)
- Color sampling from original image for rendering

### Dataset Generation (`model/dataset_creator.py`)
- Generates synthetic Voronoi diagrams with clustered seed points
- Produces 3 ground truth outputs per image: gradient maps, center heatmaps, covariance maps
- Covariance stored as normalized log-space Cholesky decomposition

### Training (`train.py`)
- Custom `ImageDataset` loader for 4 modalities (RGB input + 3 GT maps)
- MSE loss on all three heads
- Adam optimizer with per-layer learning rates
- Exponential LR decay (1e-4 → 1e-6)
- Checkpoint save/load with epoch, model, optimizer, scheduler state

## Model Variants

Three model definitions share the same ResNet18 encoder but differ in heads and training data:

- **`model/EllipssianNet.py`** — base, 3 heads (gradient + center + covariance) with gradient-attention. Trained on classic random-color Voronoi.
- **ElliNetSoft** — *same architecture/definition as the base* (`EllipssianNet`), retrained/finetuned on the soft dataset for generalization to gradual color transitions. Two checkpoints: `model/ElliNetSoft.pth` (mixed strategy) and `model/ElliNetSoft_fine.pth` (fine-tuning strategy). No separate class file — reuses `EllipssianNet`.
- **`model/EllipssianNetNoGrad.py`** — ablation that removes the gradient decoder and attention entirely; encoder feeds the center and covariance decoders directly. `forward` returns `(center_output, cov_output)` (2-tuple, not 3). Checkpoint: `model/EllipssianNetNoGrad.pth`.

### Soft Dataset (`model/dataset_creator_soft.py`)
Motivation: the classic dataset only contains sharp color boundaries, so the model generalizes poorly to gradients (sky, skin, shading). The soft creator keeps Voronoi geometry identical but assigns colors by BFS-based interpolation between a primary and secondary color (Delaunay adjacency → BFS levels → per-level `lerp`), with a minimum RGB distance of 200 between the two colors. This yields gradient-like color distributions while preserving gradient/center GT. The `_figure` variants (`dataset_creator_figure.py`, `create_soft_dataset_figure.py`) render illustrative figures for the writeup.

**Key finding** (see `thesis_ellinetsort.md`): mixed training (classic + soft) beats fine-tuning, which suffers catastrophic forgetting. Soft-Mixed improves on soft data across all heads with only ~3.4% classic-data regression.

## Reference Material
- `thesis_ellinetsort.md` — ElliNetSoft chapter (Korean) with methodology and full experimental results tables.
- `papers/` — the EllipssianNet WACV 2026 paper and the related Superpixel-guided Sampling paper (both authored by the repo owner).
- `benchmark/` — related-work PDFs for comparison.

## Key Dependencies

faiss-gpu (NMS), scikit-image (peak detection), opencv-python (image processing), scipy, torch-scatter, lietorch.

## Pre-trained Weights

`model/EllipssianNet.pth` contains the pre-trained model checkpoint.
