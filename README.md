# Vessel-Guided Diffusion Learning for Structure-Preserving Artifact Suppression in Cerebral Digital Subtraction Angiography

# Abstract

Digital subtraction angiography (DSA) is an important biomedical imaging modality for visualizing cerebrovascular structures with high spatial and temporal resolution. However, subtracted DSA images are frequently degraded by residual background artifacts caused by patient motion, dense bony anatomy, and interference from interventional devices. These artifacts reduce vessel–background separability, making caliber variation and focal narrowing less reliable for subsequent image analysis. Existing methods often require artifact-clean images or paired supervision for training, limiting their applicability to clinically generated subtracted DSA images with residual artifacts. In this study, we present DiffuDSA, a vessel-guided diffusion learning framework for structure-preserving artifact suppression in subtracted DSA images, without requiring artifact-clean references or paired mask–live image pairs for training. We construct the Artifact-Suppression DSA dataset, termed ASDSA, by integrating publicly available DSA resources with retrospectively collected clinical DSA sequences. Expert-annotated minimum intensity projection vessel masks are propagated to the frame level and used to construct pseudo artifact-suppressed references, providing weak structural supervision for artifact-suppression learning. During training, vessel masks guide the model to suppress nonvascular background artifacts while preserving vascular topology and contrast consistency. At inference, DiffuDSA requires only the subtracted DSA image, without vessel masks, re-subtraction, or additional imaging. Experiments on ASDSA and the public FPDSA benchmark demonstrate improved artifact suppression with preserved vessel fidelity. A domain-expert reader study further indicates that the processed images improve angiographic readability in terms of vessel delineation, background artifact reduction, and contrast appearance.

# Pipline

<div align="center">
  <img src="network.png" width="85%">
</div>

# Dataset

<div align="center">
  <img src="dataset.png" width="85%">
</div>

The dataset will be released soon.

# Usage

## Environment

```
conda env create -f environment.yml
```

## Training
```
python fast_ddpm_main.py --config motion_linear.yml --dataset MOTION --exp exp5 --doc DiffuDSA --scheduler_type uniform --timesteps 100
```

## Testing
```
python fast_ddpm_main.py --config motion_linear.yml --dataset MOTION --exp exp5 --doc DiffuDSA --sample --fid --scheduler_type uniform --timesteps 100
```
The checkpoints and results will be released soon.

# References

The style of coding is borrowed from [fast-ddpm](https://github.com/mirthAI/Fast-DDPM). We thank the authors for sharing their codes.
