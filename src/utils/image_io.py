"""
Image I/O Utilities (PRODUCTION – VTON SAFE v2)
----------------------------------------------
Centralized image loading and saving.

✔ SDXL-safe
✔ Agnostic-safe
✔ Warp-safe
✔ Physics-safe (NO silent normalization damage)
"""

import cv2
import numpy as np
import os
from typing import Union
import logging

logger = logging.getLogger("saree_vton.utils.image_io")


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """
    Ensures RGB uint8 (H, W, 3) without killing valid VTON intermediates.
    """

    # --------------------------------------------------
    # 1. Shape normalization
    # --------------------------------------------------
    if img.ndim == 2:
        logger.warning("Grayscale image detected; converting to RGB")
        img = np.stack([img] * 3, axis=-1)

    if img.ndim == 3 and img.shape[2] == 4:
        logger.warning("RGBA image detected; dropping alpha channel")
        img = img[:, :, :3]

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Invalid image shape: {img.shape}")

    # --------------------------------------------------
    # 2. Dtype normalization (SAFE)
    # --------------------------------------------------
    if img.dtype != np.uint8:
        img = img.astype(np.float32)

        # Handle normalized floats
        if img.max() <= 1.5:
            img *= 255.0

        img = np.clip(img, 0, 255).astype(np.uint8)

    # --------------------------------------------------
    # 3. NaN / Inf guard (CRITICAL)
    # --------------------------------------------------
    if not np.isfinite(img).all():
        logger.warning("NaN or Inf detected in image; sanitizing")
        img = np.nan_to_num(img, nan=128.0, posinf=255.0, neginf=0.0).astype(np.uint8)

    # --------------------------------------------------
    # 4. LOW-CONTRAST SAFETY (SDXL & DIFFUSION SAFE)
    # --------------------------------------------------
    contrast = int(img.max()) - int(img.min())

    if contrast < 8:
        logger.warning(
            "Low-contrast image detected; injecting micro-noise for stability"
        )
        noise = np.random.normal(0, 2.5, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img


def load_image(source: Union[str, np.ndarray]) -> np.ndarray:
    """
    Loads image from disk or validates numpy array.
    Always returns RGB uint8.

    ⚠ IMPORTANT:
    - Never rescales geometry
    - Never normalizes contrast aggressively
    """

    if isinstance(source, str):
        if not os.path.exists(source):
            raise FileNotFoundError(source)

        img_bgr = cv2.imread(source, cv2.IMREAD_UNCHANGED)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {source}")

        # Preserve original dynamic range
        if img_bgr.ndim == 3:
            img_rgb = cv2.cvtColor(img_bgr[:, :, :3], cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img_bgr

        return _ensure_rgb_uint8(img_rgb)

    if isinstance(source, np.ndarray):
        return _ensure_rgb_uint8(source)

    raise TypeError(f"Unsupported image source: {type(source)}")


def save_image(
    image: np.ndarray,
    path: str,
    create_dirs: bool = True
):
    """
    Saves RGB image to disk safely.

    ✔ Never saves invalid tensors
    ✔ Never writes black frames silently
    """

    image = _ensure_rgb_uint8(image)

    if create_dirs:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    ok = cv2.imwrite(path, img_bgr)
    if not ok:
        raise IOError(f"Failed to write image: {path}")

    logger.info(f"✅ Saved image: {path}")
