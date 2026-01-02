"""
Edge Map Generation
-------------------
Creates stable edge maps for diffusion conditioning (ControlNet).

Design goals:
- Deterministic
- Config-driven thresholds
- Mask-aware
- Diffusion-friendly (softened edges)
- Output is RGB uint8
"""

import cv2
import numpy as np
import logging
from typing import Dict, Optional

logger = logging.getLogger("saree_vton.conditioning.edges")


def generate_edge_map(
    image: np.ndarray,
    cfg: Dict,
    mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Generates a Canny edge map for ControlNet.

    Args:
        image: RGB image (H, W, 3), uint8
        cfg: conditioning.edges section from config.yaml
        mask: optional binary mask (H, W) to restrict edges

    Returns:
        RGB edge map (H, W, 3), uint8
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image (H, W, 3), got {image.shape}"
        )

    low = int(cfg.get("low_threshold", 80))
    high = int(cfg.get("high_threshold", 160))

    # --------------------------------------------------
    # Grayscale conversion
    # --------------------------------------------------
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # --------------------------------------------------
    # Canny edge detection
    # --------------------------------------------------
    edges = cv2.Canny(gray, low, high)

    # --------------------------------------------------
    # Optional soft masking (diffusion-friendly)
    # --------------------------------------------------
    if mask is not None:
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        mask_f = mask.astype(np.float32) / 255.0
        mask_f = cv2.GaussianBlur(mask_f, (11, 11), 0)

        edges = edges.astype(np.float32) * mask_f
        edges = np.clip(edges, 0, 255).astype(np.uint8)

    # --------------------------------------------------
    # Light edge smoothing (fabric-friendly)
    # --------------------------------------------------
    edges = cv2.GaussianBlur(edges, (3, 3), 0)

    # --------------------------------------------------
    # Convert to RGB for ControlNet
    # --------------------------------------------------
    edge_rgb = np.stack([edges] * 3, axis=-1)

    logger.debug("Edge map generated")

    return edge_rgb
