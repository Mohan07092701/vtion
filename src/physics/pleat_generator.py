"""
Pleat Generator (PRODUCTION – FINAL v2, STABLE)
----------------------------------------------
Applies realistic waist pleats with convergence and smooth decay.

✔ Waist-locked pleats
✔ Center-converging folds
✔ No slabs
✔ No black artifacts
✔ SDXL-safe warping
"""

from typing import Dict
import numpy as np
import cv2
import logging

logger = logging.getLogger("saree_vton.physics.pleats")


class PleatGenerator:
    """
    Waist pleat generator using controlled sinusoidal warping.
    """

    def __init__(self, cfg: Dict):
        self.amplitude_ratio = float(cfg["amplitude_ratio"])
        self.frequency = float(cfg["frequency"])
        self.waist_smooth_ratio = float(cfg["waist_smooth_ratio"])

    def apply(
        self,
        saree_rgb: np.ndarray,
        saree_mask: np.ndarray,
        waist_y: int | None = None
    ) -> Dict[str, np.ndarray]:

        H, W = saree_mask.shape

        yy, xx = np.meshgrid(
            np.arange(H),
            np.arange(W),
            indexing="ij"
        )

        # --------------------------------------------------
        # 1. Waist reference (LOCKED)
        # --------------------------------------------------
        if waist_y is None:
            ys = np.where(saree_mask > 0)[0]
            waist_y = int(np.percentile(ys, 30)) if len(ys) else int(H * 0.3)

        waist_y = int(np.clip(waist_y, 0, H - 1))

        # --------------------------------------------------
        # 2. Vertical fall (below waist only)
        # --------------------------------------------------
        dy = yy - waist_y
        y_norm = np.clip(dy / max(H - waist_y, 1), 0.0, 1.0)

        vertical_decay = np.exp(
            -y_norm / max(self.waist_smooth_ratio, 1e-6)
        )

        # --------------------------------------------------
        # 3. Horizontal convergence (REAL PLEATS)
        # --------------------------------------------------
        x_center = 0.5 * W
        x_dist = xx - x_center
        x_norm = np.abs(x_dist) / max(W * 0.5, 1)

        # Pleats strongest near center, fade to sides
        horizontal_decay = np.exp(-2.5 * x_norm)

        # --------------------------------------------------
        # 4. Sinusoid across X (not Y)  🔥 FIX
        # --------------------------------------------------
        phase = (xx / max(W, 1)) * self.frequency * 2.0 * np.pi
        wave = np.sin(phase)

        amplitude = self.amplitude_ratio * W

        displacement = (
            amplitude *
            wave *
            vertical_decay *
            horizontal_decay
        )

        # --------------------------------------------------
        # 5. Mask enforcement EARLY
        # --------------------------------------------------
        displacement *= (saree_mask > 0).astype(np.float32)
        displacement *= (dy > 0).astype(np.float32)  # nothing above waist

        # --------------------------------------------------
        # 6. Smooth displacement (NO SLABS)
        # --------------------------------------------------
        displacement = cv2.GaussianBlur(
            displacement.astype(np.float32),
            (11, 11),
            0
        )

        # --------------------------------------------------
        # 7. Safety clamp
        # --------------------------------------------------
        max_disp = 0.12 * W
        displacement = np.clip(displacement, -max_disp, max_disp)

        # --------------------------------------------------
        # 8. Build remap grids
        # --------------------------------------------------
        map_x = (xx + displacement).astype(np.float32)
        map_y = yy.astype(np.float32)

        map_x = np.clip(map_x, 0, W - 1)

        # --------------------------------------------------
        # 9. RGB warp (SAFE)
        # --------------------------------------------------
        pleated_rgb = cv2.remap(
            saree_rgb,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )

        # --------------------------------------------------
        # 10. MASK warp (STRICT + SOFT)
        # --------------------------------------------------
        pleated_mask = cv2.remap(
            saree_mask,
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        pleated_mask = cv2.GaussianBlur(pleated_mask, (7, 7), 0)
        pleated_mask = (pleated_mask > 127).astype(np.uint8) * 255

        logger.info("✅ Pleat generation applied safely (v2)")

        return {
            "pleated_saree_rgb": pleated_rgb,
            "pleated_saree_mask": pleated_mask
        }
