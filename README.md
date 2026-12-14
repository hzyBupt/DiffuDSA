# DiffuDSA: Vessel-Guided Diffusion Learning for Structure-Preserving Artifact Suppression in Cerebral Digital Subtraction Angiography

Official implementation of **DiffuDSA**, a vessel-guided conditional diffusion framework for suppressing motion and background artifacts in post-subtraction cerebral digital subtraction angiography (DSA) while preserving fine vascular structures.

> **Clinical Positioning:** DiffuDSA is intended as an auxiliary post-subtraction vessel-enhancement view to be read alongside original DSA images rather than a standalone replacement for native-resolution quantitative lumen or stenosis measurements.

<div align="center">
  <img src="network.png" width="90%">
</div>

---

## Release Scope

**Currently available in this repository:**
- Complete DiffuDSA model implementations:
  - `models/diffusion_guidence1.py` — **GuidNet** (encoder-side vessel-prior conditioning with conditioning dropout) + **LiteResBlock** + **Mid-Conv WTConv** bottleneck
  - `models/diffusion_guidence.py` — **GuidLoss** backbone
  - `models/wtconv2d.py` & `models/wavelet.py` — Multi-level wavelet convolution (`WTConv`) modules
  - `functions/losses.py` — Vessel-aware noise-domain MSE + image-domain vessel SSIM loss (`GuidLoss`)
- Training, sampling, and runner scripts (`fast_ddpm_main.py`, `ddpm_main.py`, `runners/diffusion.py`, `configs/`)
- Pseudo-reference construction scripts (`scripts/build_pseudo_reference.py`: MinIP support propagation, adaptive thresholding, connected-component filtering, and background mode suppression)
- Restoration evaluation script (`scripts/evaluate_metrics.py`: `PSNR_all`, `PSNR_in`, `PSNR_out`, `SSIM`, `RMAE`, and optional `LPIPS`)
- Dataset organization, split instructions, and de-identified sample data (`sample_data/`, including two de-identified ASDSA test examples matching manuscript figures) to verify the end-to-end pipeline

**Planned upon final acceptance:**
- Pretrained DiffuDSA checkpoints (`GuidLoss` and `GuidNet`).

---

## Repository Structure

```text
DiffuDSA/
├── configs/
│   ├── motion_linear.yml          # Standard DiffuDSA configuration
│   ├── motion_linear_WTConv.yml   # DiffuDSA with Mid-Conv WTConv bottleneck
│   └── motion_sample.yml          # Lightweight config pointing to ./sample_data
├── datasets/
│   ├── __init__.py                # Normalization and data transforms
│   ├── LDFDCT.py                  # Paired DSA dataset loader (*_ld.png, *_fd.png, *_gt.png)
│   └── sr_util.py                 # Recursive file matching and augmentation utilities
├── functions/
│   ├── denoising.py               # Generalized / DDPM sampling steps
│   └── losses.py                  # Vessel-aware diffusion loss (GuidLoss)
├── models/
│   ├── diffusion.py               # Baseline conditional diffusion U-Net
│   ├── diffusion_guidence.py      # Vessel-guided backbone (GuidLoss)
│   ├── diffusion_guidence1.py     # Vessel-guided backbone with GuidNet + WTConv
│   ├── wtconv2d.py                # Wavelet convolution layer
│   └── wavelet.py                 # Haar wavelet transform utilities
├── runners/
│   └── diffusion.py               # Training and inference runner
├── scripts/
│   ├── build_pseudo_reference.py  # Two-stage pseudo-reference construction
│   └── evaluate_metrics.py        # Quantitative restoration metric evaluation
├── sample_data/                   # De-identified ASDSA sample pairs + demo sequence for pipeline verification
├── fast_ddpm_main.py              # Main training / sampling entry point
└── environment.yml                # Conda environment specification
```

---

## Environment Setup

```bash
conda env create -f environment.yml
conda activate diffudsa
```

---

## Data Preparation and Split Instructions

<div align="center">
  <img src="dataset.png" width="85%">
</div>

### 1. Public Datasets
The public DSA datasets integrated in our study can be obtained directly from their original repositories:
- **DIAS** (40 sequences, 256 frames): used exclusively for training.
- **DSCA** (224 sequences, 1,791 frames): used exclusively for training.
- **FPDSA**: 34 DIAS-disjoint held-out test images used for external restoration evaluation (Table II); the 106-training / 34-test split is used exclusively for downstream vessel segmentation (Table IV).

### 2. Institutional Clinical DSA Data
The retrospectively collected institutional clinical DSA cohort from Beijing Tiantan Hospital (ethical approval `KY2022-077-02`; 116 patients split strictly at the patient level into 61 training, 8 validation, and 47 held-out test patients) cannot be redistributed openly due to patient privacy and institutional governance regulations. De-identified clinical data may be requested for academic research by contacting the corresponding authors, subject to institutional ethics committee review and a standard data-use agreement.

### 3. Expected Directory Format
The paired DSA loader (`datasets/LDFDCT.py`) recursively matches triplets by filename suffix:
- `*_ld.png` — artifact-affected input DSA image
- `*_fd.png` — clean / pseudo-reference DSA image
- `*_gt.png` — binary vessel mask (255 = vessel, 0 = background)

```text
data_root/
├── ld/
│   ├── case01_ld.png
│   └── ...
├── fd/
│   ├── case01_fd.png
│   └── ...
└── gt/
    ├── case01_gt.png
    └── ...
```

---

## Quick Verification on Sample Data

The included `sample_data/` directory contains two de-identified ASDSA test examples (`demo_train/`, `demo_test/`, pure grayscale PNGs with no DICOM metadata) and a lightweight demo sequence (`demo_sequence/`) to verify every script out of the box.

### 1. Pseudo-Reference Construction
- **Direct mode** (image + verified vessel mask -> pseudo-reference, as used for MinIP validation/test and FPDSA):
```bash
python scripts/build_pseudo_reference.py --mode direct \
    --img_dir sample_data/demo_test/ld \
    --mask_dir sample_data/demo_test/gt \
    --out_dir outputs/demo_direct
```

- **Propagation mode** (multi-frame DSA sequence + MinIP vessel mask -> frame-level masks and pseudo-references):
```bash
python scripts/build_pseudo_reference.py --mode propagate \
    --frame_dir sample_data/demo_sequence/frames \
    --minip_mask sample_data/demo_sequence/minip_mask.png \
    --out_dir outputs/demo_propagate \
    --threshold 90 --min_area 15 --max_dist 50
```

### 2. Quantitative Metric Evaluation
Compute `PSNR_all`, `PSNR_in`, `PSNR_out`, `SSIM`, and `RMAE` (add `--use_lpips` if `lpips` is installed):
```bash
python scripts/evaluate_metrics.py \
    --pred_dir sample_data/demo_test/ld \
    --ref_dir sample_data/demo_test/fd \
    --mask_dir sample_data/demo_test/gt \
    --out_csv outputs/demo_metrics.csv
```

---

## Training and Inference

Update `train_dataroot`, `val_dataroot`, and `sample_dataroot` in `configs/motion_linear_WTConv.yml` (or test with `configs/motion_sample.yml`).

### Training
```bash
python fast_ddpm_main.py \
    --config motion_linear_WTConv.yml \
    --dataset MOTION \
    --exp exp_diffudsa \
    --doc DiffuDSA \
    --scheduler_type uniform \
    --timesteps 100
```

### Inference / Sampling
```bash
python fast_ddpm_main.py \
    --config motion_linear_WTConv.yml \
    --dataset MOTION \
    --exp exp_diffudsa \
    --doc DiffuDSA \
    --sample --fid \
    --scheduler_type uniform \
    --timesteps 100
```

---

## Acknowledgements

Parts of the diffusion training and sampling pipeline are adapted from [Fast-DDPM](https://github.com/mirthAI/Fast-DDPM). We thank the authors for making their code publicly available.
