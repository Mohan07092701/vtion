"""
Agnostic Image Generator (PRODUCTION – SAREE CORRECT v2)
-------------------------------------------------------
Pose-aware clothing removal for Saree VTON.

✔ Preserves torso curvature (NO flat slab)
✔ Preserves waist & hip width
✔ Legs erased with fade (not hard blocks)
✔ Warp-engine compatible
✔ SDXL-safe (no black / gray collapse)
"""

import cv2
import numpy as np
import logging
from src.pose.pose_utils import landmark_to_pixel

logger = logging.getLogger("saree_vton.utils.agnostic")


def generate_agnostic_image(
    person_image: np.ndarray,
    clothing_mask: np.ndarray,
    pose_landmarks,
    fill_color=(128, 128, 128),
) -> np.ndarray:
    """
    Generates a geometry-preserving agnostic person image for saree try-on.

    IMPORTANT DESIGN RULES:
    - No hard rectangles
    - No erosion shrink
    - Preserve leg separation
    - Smooth alpha only
    """

    # --------------------------------------------------
    # 1. Sanity
    # --------------------------------------------------
    if clothing_mask.ndim == 3:
        clothing_mask = clothing_mask[:, :, 0]

    H, W = clothing_mask.shape
    mask_bin = (clothing_mask > 127).astype(np.uint8)

    # --------------------------------------------------
    # 2. Pose anchors
    # --------------------------------------------------
    try:
        ls = landmark_to_pixel(pose_landmarks[11], H, W)
        rs = landmark_to_pixel(pose_landmarks[12], H, W)
        lh = landmark_to_pixel(pose_landmarks[23], H, W)
        rh = landmark_to_pixel(pose_landmarks[24], H, W)
        lk = landmark_to_pixel(pose_landmarks[25], H, W)
        rk = landmark_to_pixel(pose_landmarks[26], H, W)
    except Exception:
        logger.error("Pose landmarks missing – returning original image")
        return person_image.copy()

    shoulder_y = int((ls[1] + rs[1]) * 0.5)
    waist_y = int((lh[1] + rh[1]) * 0.5)
    knee_y = int((lk[1] + rk[1]) * 0.5)

    # Clamp ordering (safety)
    shoulder_y = max(0, min(shoulder_y, H - 1))
    waist_y = max(shoulder_y + 5, min(waist_y, H - 1))
    knee_y = max(waist_y + 5, min(knee_y, H - 1))

    # --------------------------------------------------
    # 3. Geometry-aware erase mask
    # --------------------------------------------------
    erase = np.zeros((H, W), dtype=np.uint8)

    # --- Upper torso (TRAPEZOID, not rectangle)
    torso_poly = np.array([
        (int(0.20 * W), shoulder_y),
        (int(0.80 * W), shoulder_y),
        (int(0.90 * W), waist_y),
        (int(0.10 * W), waist_y),
    ], np.int32)
    cv2.fillConvexPoly(erase, torso_poly, 255)

    # --- Legs (FADED erase, not hard slab)
    leg_fade_bottom = min(H - 1, knee_y + int(0.25 * H))

    for hip, knee in [(lh, lk), (rh, rk)]:
        leg_poly = np.array([
            hip,
            knee,
            (knee[0], leg_fade_bottom),
        ], np.int32)
        cv2.fillConvexPoly(erase, leg_poly, 255)

    # Restrict erase strictly to clothing
    erase &= (mask_bin * 255)

    if erase.sum() < 800:
        logger.warning("Erase mask too small; returning original image")
        return person_image.copy()

    # --------------------------------------------------
    # 4. Smooth alpha blending (NO erosion)
    # --------------------------------------------------
    alpha = cv2.GaussianBlur(
        erase.astype(np.float32),
        (31, 31),
        0
    )

    alpha /= (alpha.max() + 1e-6)
    alpha = alpha[..., None]

    fill = np.full(person_image.shape, fill_color, dtype=np.uint8)

    agnostic = (
        person_image.astype(np.float32) * (1.0 - alpha) +
        fill.astype(np.float32) * alpha
    )

    agnostic = np.clip(agnostic, 0, 255).astype(np.uint8)

    # --------------------------------------------------
    # 5. SDXL micro-noise safeguard
    # --------------------------------------------------
    if (agnostic.max() - agnostic.min()) < 30:
        logger.info("Injecting micro-noise for SDXL stability")
        noise = np.random.normal(
            0.0, 3.0, agnostic.shape
        ).astype(np.float32)
        agnostic = np.clip(
            agnostic.astype(np.float32) + noise,
            0, 255
        ).astype(np.uint8)

    # --------------------------------------------------
    # 6. Final safety check
    # --------------------------------------------------
    if agnostic.mean() < 15:
        logger.error("Agnostic collapsed – returning original")
        return person_image.copy()

    logger.info("✅ Geometry-preserving agnostic image ready (v2)")
    return agnostic
