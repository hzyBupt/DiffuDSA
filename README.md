# Vessel-Guided Diffusion Learning for Structure-Preserving Artifact Suppression in Cerebral Digital Subtraction Angiography


# Dataset

<div align="center">
  <img src="dataset.png" width="85%">
</div>

The clinical data are available upon reasonable academic request subject to ethics review.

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

# References

The style of coding is borrowed from [fast-ddpm](https://github.com/mirthAI/Fast-DDPM). We thank the authors for sharing their codes.
