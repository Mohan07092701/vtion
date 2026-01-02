"""
Pallu Draper (PRODUCTION – FINAL, SDXL-SAFE)
-------------------------------------------
Applies a realistic shoulder-over pallu drape.

✔ No slabs
✔ No black regions
✔ No destructive warps
✔ SDXL-safe remapping
"""

from typing import Dict
import numpy as np
import cv2
import logging

from src.pose.pose_utils import extract_body_anchors

logger = logging.getLogger("saree_vton.physics.pallu")


class PalluDraper:
    """
    Applies pallu draping to pleated saree.
    """

    def __init__(self, cfg: Dict):
        self.width_ratio = float(cfg["width_ratio"])
        self.gravity_bias = float(cfg["gravity_bias"])

    def apply(
        self,
        saree_rgb: np.ndarray,
        saree_mask: np.ndarray,
        pose_landmarks
    ) -> Dict[str, np.ndarray]:

        H, W = saree_mask.shape

        anchors = extract_body_anchors(
            pose_landmarks,
            image_height=H,
            image_width=W
        )

        left = anchors["left_shoulder"]
        right = anchors["right_shoulder"]
        waist = anchors["waist_center"]

        # --------------------------------------------------
        # Choose shoulder (higher = pallu side)
        # --------------------------------------------------
        use_left = left[1] < right[1]
        shoulder = left if use_left else right

        vertical_span = max(waist[1] - shoulder[1], 0)

        # 🔒 HARD GUARD
        if vertical_span < 12:
            logger.warning("Vertical span too small; skipping pallu")
            return {
                "pallu_saree_rgb": saree_rgb,
                "pallu_saree_mask": saree_mask
            }

        pallu_width = int(W * self.width_ratio)

        yy, xx = np.meshgrid(
            np.arange(H),
            np.arange(W),
            indexing="ij"
        )

        # --------------------------------------------------
        # Horizontal influence
        # --------------------------------------------------
        if use_left:
            x_norm = np.clip(
                (pallu_width - xx) / max(pallu_width, 1),
                0.0,
                1.0
            )
        else:
            x_norm = np.clip(
                (xx - (W - pallu_width)) / max(pallu_width, 1),
                0.0,
                1.0
            )

        # --------------------------------------------------
        # Vertical decay (SDXL-SAFE)
        # --------------------------------------------------
        y_norm = np.clip(
            (yy - shoulder[1]) / max(vertical_span, 1),
            0.0,
            1.0
        )

        vertical_decay = np.exp(-3.0 * y_norm)

        lift = (
            (x_norm ** self.gravity_bias) *
            vertical_decay *
            vertical_span
        ).astype(np.float32)

        lift *= (saree_mask > 0)

        # 🔒 CLAMP (prevents fold inversion)
        max_lift = 0.35 * vertical_span
        lift = np.clip(lift, 0.0, max_lift)

        map_x = xx.astype(np.float32)
        map_y = (yy - lift).astype(np.float32)

        # --------------------------------------------------
        # SAFE remap (NO BLACK)
        # --------------------------------------------------
        draped_rgb = cv2.remap(
            saree_rgb,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )

        draped_mask = cv2.remap(
            saree_mask,
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT
        )

        # --------------------------------------------------
        # Mask softening (IMPORTANT for diffusion)
        # --------------------------------------------------
        draped_mask = cv2.GaussianBlur(draped_mask, (9, 9), 0)
        draped_mask = (draped_mask > 127).astype(np.uint8) * 255

        logger.info("✅ Pallu draping applied safely")

        return {
            "pallu_saree_rgb": draped_rgb,
            "pallu_saree_mask": draped_mask
        }
