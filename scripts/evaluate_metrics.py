"""
Quantitative Evaluation Script for DiffuDSA Restoration Outputs.

Computes the six restoration metrics reported in Table II:
  - PSNR_all : Whole-image PSNR (dB)
  - PSNR_in  : Vessel-region PSNR inside the binary vessel mask (dB)
  - PSNR_out : Background-region PSNR outside the binary vessel mask (dB)
  - SSIM     : Structural Similarity Index
  - RMAE     : Relative Mean Absolute Error, mean(|pred - gt| / max(gt))
  - LPIPS    : Learned Perceptual Image Patch Similarity (optional; requires `lpips` + `torch`)

Usage example:
  python scripts/evaluate_metrics.py \
      --pred_dir sample_data/demo_test/fd \
      --ref_dir sample_data/demo_test/fd \
      --mask_dir sample_data/demo_test/gt \
      --out_csv /tmp/eval_results.csv
"""

import argparse
import csv
import math
import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def compute_psnr(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray = None) -> float:
    pred_f = pred.astype(np.float64)
    ref_f = ref.astype(np.float64)
    if mask is not None:
        sel = mask > 0
        if not np.any(sel):
            return float("nan")
        mse = float(np.mean((pred_f[sel] - ref_f[sel]) ** 2))
    else:
        mse = float(np.mean((pred_f - ref_f) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def compute_rmae(pred: np.ndarray, ref: np.ndarray) -> float:
    pred_f = pred.astype(np.float32)
    ref_f = ref.astype(np.float32)
    return float(np.mean(np.abs(pred_f - ref_f) / (np.max(ref_f) + 1e-8)))


def find_match(directory: str, fname: str, replace_from: str, replace_to: str) -> str:
    direct = os.path.join(directory, fname)
    if os.path.exists(direct):
        return direct
    alt = os.path.join(directory, fname.replace(replace_from, replace_to))
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(f"Could not match {fname} in {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DiffuDSA restoration metrics.")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory of predicted PNGs.")
    parser.add_argument("--ref_dir", type=str, required=True, help="Directory of reference PNGs.")
    parser.add_argument("--mask_dir", type=str, required=True, help="Directory of binary vessel mask PNGs.")
    parser.add_argument("--out_csv", type=str, default=None, help="Optional path to save per-image metrics CSV.")
    parser.add_argument("--use_lpips", action="store_true", help="Also compute AlexNet LPIPS (requires lpips & torch).")
    args = parser.parse_args()

    lpips_fn = None
    device = None
    if args.use_lpips:
        import torch
        import lpips
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lpips_fn = lpips.LPIPS(net="alex").to(device)

    pred_files = sorted(f for f in os.listdir(args.pred_dir) if f.lower().endswith(".png"))
    if not pred_files:
        raise FileNotFoundError(f"No PNG files found in {args.pred_dir}")

    rows = []
    for fname in pred_files:
        pred = cv2.imread(os.path.join(args.pred_dir, fname), cv2.IMREAD_GRAYSCALE)
        ref_path = find_match(args.ref_dir, fname, "_ld.png", "_fd.png")
        mask_path = find_match(args.mask_dir, os.path.basename(ref_path), "_fd.png", "_gt.png")
        ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if pred.shape != ref.shape:
            pred = cv2.resize(pred, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
        if mask.shape != ref.shape:
            mask = cv2.resize(mask, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)

        vessel_mask = (mask > 127).astype(np.uint8)
        bg_mask = 1 - vessel_mask

        row = {
            "case": fname,
            "PSNR_all": compute_psnr(pred, ref),
            "PSNR_in": compute_psnr(pred, ref, vessel_mask),
            "PSNR_out": compute_psnr(pred, ref, bg_mask),
            "SSIM": float(ssim(pred, ref, data_range=255)),
            "RMAE": compute_rmae(pred, ref),
        }
        if lpips_fn is not None:
            import torch
            p_t = torch.from_numpy(np.stack([pred] * 3, axis=0)).unsqueeze(0).float().to(device) / 127.5 - 1.0
            r_t = torch.from_numpy(np.stack([ref] * 3, axis=0)).unsqueeze(0).float().to(device) / 127.5 - 1.0
            with torch.no_grad():
                row["LPIPS"] = float(lpips_fn(p_t, r_t).item())
        rows.append(row)

    metrics = ["PSNR_all", "PSNR_in", "PSNR_out", "SSIM", "RMAE"] + (["LPIPS"] if lpips_fn is not None else [])
    print(f"Evaluated {len(rows)} image(s):")
    for m in metrics:
        vals = np.array([r[m] for r in rows], dtype=np.float64)
        print(f"  {m:10s}: {np.nanmean(vals):.4f} +/- {np.nanstd(vals):.4f}")

    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["case"] + metrics)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved per-case metrics to {args.out_csv}")


if __name__ == "__main__":
    main()
