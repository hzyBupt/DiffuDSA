"""
Pseudo-Reference Construction Scripts for DiffuDSA.

Implements the two-stage post-subtraction pseudo-reference construction described in
Section III-A of the manuscript:
  1. MinIP-guided frame-level vessel mask propagation (pixel-wise intersection with
     the sequence MinIP vessel mask, adaptive thresholding, and connected-component
     area/distance filtering).
  2. Background mode suppression (replacing non-vessel background pixels with the
     modal non-saturated intensity in (10, 245), with median fallback, while
     preserving original vascular intensities inside the binary vessel mask).

Usage examples:
  # Direct mode (image + verified vessel mask -> pseudo-reference, e.g., MinIP/FPDSA)
  python scripts/build_pseudo_reference.py --mode direct \
      --img_dir sample_data/demo_test/ld \
      --mask_dir sample_data/demo_test/gt \
      --out_dir /tmp/out_direct

  # Propagation mode (multi-frame sequence + MinIP vessel mask -> frame masks + pseudo-refs)
  python scripts/build_pseudo_reference.py --mode propagate \
      --frame_dir sample_data/demo_sequence/frames \
      --minip_mask sample_data/demo_sequence/minip_mask.png \
      --out_dir /tmp/out_prop \
      --threshold 90 --min_area 15 --max_dist 50
"""

import argparse
import os
from collections import Counter
import cv2
import numpy as np


def estimate_background_mode(img: np.ndarray, low: int = 10, high: int = 245) -> int:
    """Estimate background intensity as the mode over non-saturated pixels (low, high)."""
    valid = img[(img > low) & (img < high)]
    if valid.size > 0:
        return int(Counter(valid.tolist()).most_common(1)[0][0])
    return int(round(float(np.median(img))))


def suppress_background(img: np.ndarray, mask: np.ndarray, low: int = 10, high: int = 245) -> np.ndarray:
    """Retain vessel pixels inside binary mask and replace background with modal intensity."""
    _, bin_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    bg_val = estimate_background_mode(img, low=low, high=high)
    foreground = cv2.bitwise_and(img, img, mask=bin_mask)
    background = np.full_like(img, bg_val)
    inv_mask = cv2.bitwise_not(bin_mask)
    return cv2.bitwise_or(foreground, cv2.bitwise_and(background, background, mask=inv_mask))


def propagate_frame_mask(
    frame_gray: np.ndarray,
    minip_mask: np.ndarray,
    threshold: int = 90,
    min_area: int = 15,
    max_dist: float = 50.0,
) -> np.ndarray:
    """
    Propagate a sequence-level MinIP vessel mask to an individual subtracted DSA frame.

    In subtracted DSA (dark vessels on bright background), frames are inverted so vessels
    have high intensity before pixel-wise intersection with the MinIP support mask,
    followed by thresholding and connected-component (CC) filtering.
    """
    _, support = cv2.threshold(minip_mask, 127, 255, cv2.THRESH_BINARY)
    vessel_signal = 255 - frame_gray
    intersection = np.minimum(support, vessel_signal)
    binary = np.where(intersection >= threshold, 255, 0).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if num_labels > 1:
        main_label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        main_centroid = centroids[main_label]
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            dist = float(np.linalg.norm(centroids[label] - main_centroid))
            if area < min_area or dist > max_dist:
                binary[labels == label] = 0

    return binary


def run_direct(img_dir: str, mask_dir: str, out_dir: str, low: int, high: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    img_files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".png"))
    if not img_files:
        raise FileNotFoundError(f"No PNG images found in {img_dir}")

    for fname in img_files:
        img_path = os.path.join(img_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not os.path.exists(mask_path):
            # Support *_ld.png -> *_gt.png pairing
            alt_name = fname.replace("_ld.png", "_gt.png")
            mask_path = os.path.join(mask_dir, alt_name)
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Matching mask not found for {fname} in {mask_dir}")

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        pseudo_ref = suppress_background(img, mask, low=low, high=high)
        out_name = fname.replace("_ld.png", "_fd.png")
        cv2.imwrite(os.path.join(out_dir, out_name), pseudo_ref)

    print(f"[Direct] Generated {len(img_files)} pseudo-reference images in {out_dir}")


def run_propagate(
    frame_dir: str,
    minip_mask_path: str,
    out_dir: str,
    threshold: int,
    min_area: int,
    max_dist: float,
    low: int,
    high: int,
) -> None:
    mask_out_dir = os.path.join(out_dir, "frame_masks")
    ref_out_dir = os.path.join(out_dir, "pseudo_refs")
    os.makedirs(mask_out_dir, exist_ok=True)
    os.makedirs(ref_out_dir, exist_ok=True)

    minip_mask = cv2.imread(minip_mask_path, cv2.IMREAD_GRAYSCALE)
    if minip_mask is None:
        raise FileNotFoundError(f"Could not read MinIP mask: {minip_mask_path}")

    frame_files = sorted(f for f in os.listdir(frame_dir) if f.lower().endswith(".png"))
    if not frame_files:
        raise FileNotFoundError(f"No PNG frames found in {frame_dir}")

    for fname in frame_files:
        frame = cv2.imread(os.path.join(frame_dir, fname), cv2.IMREAD_GRAYSCALE)
        if frame.shape != minip_mask.shape:
            mask_resized = cv2.resize(minip_mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            mask_resized = minip_mask

        frame_mask = propagate_frame_mask(
            frame, mask_resized, threshold=threshold, min_area=min_area, max_dist=max_dist
        )
        pseudo_ref = suppress_background(frame, frame_mask, low=low, high=high)

        cv2.imwrite(os.path.join(mask_out_dir, fname), frame_mask)
        cv2.imwrite(os.path.join(ref_out_dir, fname), pseudo_ref)

    print(f"[Propagate] Processed {len(frame_files)} frames into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DiffuDSA pseudo-reference images.")
    parser.add_argument("--mode", choices=["direct", "propagate"], required=True)
    parser.add_argument("--img_dir", type=str, help="Input image directory (direct mode).")
    parser.add_argument("--mask_dir", type=str, help="Binary vessel mask directory (direct mode).")
    parser.add_argument("--frame_dir", type=str, help="Sequence frames directory (propagate mode).")
    parser.add_argument("--minip_mask", type=str, help="Sequence MinIP vessel mask path (propagate mode).")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--threshold", type=int, default=90, help="Adaptive intensity threshold (0-255).")
    parser.add_argument("--min_area", type=int, default=15, help="Minimum connected-component area in pixels.")
    parser.add_argument("--max_dist", type=float, default=50.0, help="Max centroid distance from main vessel CC.")
    parser.add_argument("--bg_low", type=int, default=10, help="Lower bound for non-saturated background mode.")
    parser.add_argument("--bg_high", type=int, default=245, help="Upper bound for non-saturated background mode.")
    args = parser.parse_args()

    if args.mode == "direct":
        if not args.img_dir or not args.mask_dir:
            parser.error("--img_dir and --mask_dir are required in direct mode.")
        run_direct(args.img_dir, args.mask_dir, args.out_dir, args.bg_low, args.bg_high)
    else:
        if not args.frame_dir or not args.minip_mask:
            parser.error("--frame_dir and --minip_mask are required in propagate mode.")
        run_propagate(
            args.frame_dir,
            args.minip_mask,
            args.out_dir,
            args.threshold,
            args.min_area,
            args.max_dist,
            args.bg_low,
            args.bg_high,
        )


if __name__ == "__main__":
    main()
