"""
Warp Engine (PRODUCTION – v2.2 PHYSICS-CORRECT)
----------------------------------------------
Stable cloth warping for Saree VTON.

RESPONSIBILITIES (STRICT):
✔ Waist-curve aware pleat convergence
✔ Gravity-aligned vertical fall
✘ NO pallu logic (handled separately)
✔ SDXL-safe dense remapping
"""

from typing import Dict
import numpy as np
import cv2


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def _meshgrid(h, w):
    yy, xx = np.meshgrid(
        np.arange(h),
        np.arange(w),
        indexing="ij"
    )
    return xx.astype(np.float32), yy.astype(np.float32)


def _safe_remap(img, map_x, map_y):
    return cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )


# ---------------------------------------------------------------------
# Warp Engine
# ---------------------------------------------------------------------

class WarpEngine:
    """
    Core saree warping engine (physics-correct, pallu-free).
    """

    def __init__(
        self,
        pleat_strength: float = 0.12,
        gravity_strength: float = 1.0
    ):
        self.pleat_strength = float(pleat_strength)
        self.gravity_strength = float(gravity_strength)

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def warp_saree(
        self,
        saree_rgb: np.ndarray,
        saree_mask: np.ndarray,
        body_uv: Dict[str, object]
    ) -> Dict[str, np.ndarray]:

        H, W = saree_mask.shape
        xx, yy = _meshgrid(H, W)

        # --------------------------------------------------
        # Core body anchors
        # --------------------------------------------------
        waist_curve = body_uv["waist_curve"]
        waist_center = body_uv["waist_center"]
        gravity_vec = body_uv["gravity_vec"]

        waist_y = int(np.mean([p[1] for p in waist_curve]))
        waist_x = int(np.mean([p[0] for p in waist_curve]))

        # --------------------------------------------------
        # 1. Waist-aware pleat convergence (X only)
        # --------------------------------------------------
        dx = xx - waist_x
        dy = yy - waist_y

        fall = np.clip(
            dy / max(H - waist_y, 1),
            0.0,
            1.0
        )

        pleat_envelope = np.exp(-fall * 3.5)

        pleat_disp_x = (
            -dx *
            pleat_envelope *
            self.pleat_strength
        )

        # --------------------------------------------------
        # 2. Gravity-aligned vertical fall
        # --------------------------------------------------
        gravity_mag = (
            fall ** 1.35 *
            self.gravity_strength *
            0.20 * H
        )

        grav_x = gravity_mag * gravity_vec[0]
        grav_y = gravity_mag * gravity_vec[1]

        # --------------------------------------------------
        # 3. Combine displacements (NO PALLU HERE)
        # --------------------------------------------------
        disp_x = pleat_disp_x + grav_x
        disp_y = grav_y

        disp_x *= (saree_mask > 0)
        disp_y *= (saree_mask > 0)

        # --------------------------------------------------
        # 4. Safety clamps
        # --------------------------------------------------
        disp_x = np.clip(disp_x, -0.18 * W, 0.18 * W)
        disp_y = np.clip(disp_y, -0.45 * H, 0.45 * H)

        # --------------------------------------------------
        # 5. Build remap fields
        # --------------------------------------------------
        map_x = np.clip(xx + disp_x, 0, W - 1).astype(np.float32)
        map_y = np.clip(yy + disp_y, 0, H - 1).astype(np.float32)

        # --------------------------------------------------
        # 6. Remap saree (SDXL-safe)
        # --------------------------------------------------
        warped_rgb = _safe_remap(saree_rgb, map_x, map_y)
        warped_mask = _safe_remap(saree_mask, map_x, map_y)

        warped_mask = cv2.GaussianBlur(warped_mask, (9, 9), 0)
        warped_mask = (warped_mask > 127).astype(np.uint8) * 255

        return {
            "warped_saree_rgb": warped_rgb,
            "warped_saree_mask": warped_mask
        }
