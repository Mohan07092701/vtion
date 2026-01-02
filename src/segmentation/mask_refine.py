"""
Mask Refinement Utilities (PRODUCTION – SAREE SAFE v2)
-----------------------------------------------------
Post-processing for garment masks in Saree VTON.

✔ Preserves pallu + pleats
✔ Enforces vertical continuity
✔ Prevents internal holes
✔ Outputs STRICT binary mask
"""

import cv2
import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger("saree_vton.segmentation.refine")


def refine_mask(
    mask: np.ndarray,
    close_kernel: Tuple[int, int] = (15, 15),
    open_kernel: Tuple[int, int] = (7, 7),
    iterations: int = 1,
    min_foreground_ratio: float = 0.01,
    max_foreground_ratio: float = 0.70,
) -> np.ndarray:

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    if mask.dtype != np.uint8:
        raise ValueError(f"Expected uint8 mask, got {mask.dtype}")

    if mask.size == 0:
        raise ValueError("Mask is empty")

    h, w = mask.shape

    # --------------------------------------------------
    # Soft analysis
    # --------------------------------------------------
    soft = mask.astype(np.float32) / 255.0
    fg_ratio = np.mean(soft > 0.25)

    if fg_ratio < min_foreground_ratio:
        logger.warning(
            f"Foreground too small ({fg_ratio:.4f}); returning conservative binary"
        )
        return (soft > 0.3).astype(np.uint8) * 255

    # --------------------------------------------------
    # Binary proxy (saree-safe)
    # --------------------------------------------------
    bin_mask = (soft > 0.35).astype(np.uint8) * 255

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close_kernel)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, open_kernel)

    cleaned = cv2.morphologyEx(
        bin_mask,
        cv2.MORPH_CLOSE,
        close_k,
        iterations=iterations
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        open_k,
        iterations=iterations
    )

    # --------------------------------------------------
    # Fill INTERNAL holes (CRITICAL for pleats)
    # --------------------------------------------------
    flood = cleaned.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    cleaned = cv2.bitwise_or(cleaned, holes)

    # --------------------------------------------------
    # Connected components (SAREE LOGIC)
    # Keep ALL large-enough components
    # --------------------------------------------------
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )

    refined = np.zeros_like(cleaned)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 0.01 * h * w:   # keep meaningful garment parts
            refined[labels == i] = 255

    # --------------------------------------------------
    # Enforce vertical continuity (anti-floating)
    # --------------------------------------------------
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (9, int(0.06 * h))
    )
    refined = cv2.morphologyEx(
        refined, cv2.MORPH_CLOSE, vertical_kernel
    )

    # --------------------------------------------------
    # Saree-safe foreground clamp
    # --------------------------------------------------
    fg_ratio = np.count_nonzero(refined) / refined.size

    if fg_ratio > max_foreground_ratio:
        logger.warning(
            f"Large foreground ({fg_ratio:.2f}) accepted for saree"
        )
        # DO NOT erode — saree is supposed to be large

    return refined
