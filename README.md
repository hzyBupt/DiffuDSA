# Artifact Suppression on Cerebral Digital Subtraction Angiography Using Diffusion Models

# Abstract

Digital subtraction angiography (DSA) is widely regarded as the clinical gold standard for cerebrovascular evaluation during endovascular procedures. However, its diagnostic reliability can be affected by subtraction artifacts caused by patient motion, high-density bony structures, and interference from catheters or interventional devices. \textcolor{red}{Existing artifact suppression approaches, including registration-based and generative methods, often depend on accurate reference-frame alignment or unconstrained appearance modeling, which may introduce motion sensitivity or unintended modification of vascular structures. These limitations reflect a fundamental challenge in real-world DSA acquisition, where motion, device manipulation, and anatomical complexity frequently prevent artifact-free subtraction, motivating robust enhancement methods tailored to subtracted DSA images.} Existing artifact suppression approaches, including registration-based and generative methods, often depend on accurate reference-frame alignment or unconstrained appearance modeling, which may introduce motion sensitivity or unintended modification of vascular structures. These limitations reflect a fundamental challenge in real-world DSA acquisition, where motion, device manipulation, and anatomical complexity frequently prevent artifact-free subtraction, motivating robust enhancement methods tailored to subtracted DSA images.
In this paper, we propose DiffuDSA, a vessel-guided diffusion-based framework for artifact suppression in subtracted DSA images. The proposed method suppresses non-vascular background interference while preserving vascular topology and maintaining stable intravascular contrast. Vessel segmentation masks are employed only during training as auxiliary structural guidance, enabling fully mask-free inference without requiring vessel masks or additional acquisition or registration steps. To incorporate vessel priors, we develop two complementary training strategies. GuidNet introduces vessel-aware feature modulation to strengthen vascular signal representation, while GuidLoss enforces structural vessel consistency through loss-based regularization.
To evaluate performance under realistic artifact conditions, we construct ASDSA, a multi-center dataset with MinIP-based pseudo supervision. Experiments on ASDSA and a public registered dataset demonstrate improved background suppression with comparable or improved vessel fidelity. Expert evaluation further confirms enhanced clinical interpretability and complementary value for vessel delineation and stenosis assessment.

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
git clone https://github.com/hzyBupt/difffusion-DSA
```
```
conda env create -f environment.yml
```

## Training
```
python fast_ddpm_main.py --config motion_linear.yml --dataset MOTION --exp exp5 --doc Fast-DDPM_experiments --scheduler_type uniform --timesteps 100
```

## Testing
```
python fast_ddpm_main.py --config motion_linear.yml --dataset MOTION --exp exp5 --doc Fast-DDPM_experiments --sample --fid --scheduler_type uniform --timesteps 100
```
The checkpoints and results will be released soon.

# References

The style of coding is borrowed from [fast-ddpm](https://github.com/mirthAI/Fast-DDPM). We thank the authors for sharing their codes.