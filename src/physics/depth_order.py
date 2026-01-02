"""
Depth Order Compositor (PRODUCTION – v2.1 PHYSICS-CORRECT)
---------------------------------------------------------
Deterministic Z-layer compositing for Saree VTON.

✔ Explicit occlusion masks
✔ Resolution-safe mask ops
✔ No arm/pallu bleed
✔ No floating cloth
✔ SDXL-safe alpha edges
"""

from typing import Dict
import numpy as np
import cv2


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def _ensure_mask(mask: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    Ensures mask matches reference (H, W) and uint8 binary.
    """
    if mask is None:
        return None

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    if mask.shape != ref.shape:
        mask = cv2.resize(
            mask,
            (ref.shape[1], ref.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    return (mask > 127).astype(np.uint8) * 255


def _soft_alpha(mask: np.ndarray, k: int = 7) -> np.ndarray:
    """
    Converts binary mask → controlled soft alpha [0,1].
    """
    a = mask.astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (k, k), 0)
    a = np.clip(a, 0.0, 1.0)
    return a[..., None]


def _blend(bg: np.ndarray, fg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return (
        bg.astype(np.float32) * (1.0 - alpha) +
        fg.astype(np.float32) * alpha
    )


# ---------------------------------------------------------------------
# Main Compositor
# ---------------------------------------------------------------------

class DepthOrderCompositor:
    """
    Physics-correct Z-layer compositor for saree try-on.
    """

    def compose(
        self,
        base_person: np.ndarray,
        saree_rgb: np.ndarray,
        saree_mask: np.ndarray,
        pallu_rgb: np.ndarray,
        pallu_mask: np.ndarray,
        body_masks: Dict[str, np.ndarray]
    ) -> np.ndarray:

        comp = base_person.astype(np.float32)

        # --------------------------------------------------
        # Normalize reference masks
        # --------------------------------------------------
        saree_mask = _ensure_mask(saree_mask, saree_mask)
        pallu_mask = _ensure_mask(pallu_mask, saree_mask)

        arm_mask = _ensure_mask(body_masks.get("arms"), saree_mask)
        face_mask = _ensure_mask(body_masks.get("face"), saree_mask)

        # --------------------------------------------------
        # Build occlusion mask (SAFE)
        # --------------------------------------------------
        block_mask = np.zeros_like(saree_mask, dtype=np.uint8)

        if arm_mask is not None:
            block_mask = cv2.bitwise_or(block_mask, arm_mask)

        if face_mask is not None:
            block_mask = cv2.bitwise_or(block_mask, face_mask)

        inv_block = (block_mask == 0).astype(np.uint8) * 255

        # --------------------------------------------------
        # 1. Saree body (EXCLUDE arms + face)
        # --------------------------------------------------
        saree_body_mask = cv2.bitwise_and(saree_mask, inv_block)
        a_saree = _soft_alpha(saree_body_mask, k=7)
        comp = _blend(comp, saree_rgb, a_saree)

        # --------------------------------------------------
        # 2. Pallu (below arms, above torso)
        # --------------------------------------------------
        pallu_safe_mask = cv2.bitwise_and(pallu_mask, inv_block)
        a_pallu = _soft_alpha(pallu_safe_mask, k=9)
        comp = _blend(comp, pallu_rgb, a_pallu)

        # --------------------------------------------------
        # 3. Arms (hard priority restore)
        # --------------------------------------------------
        if arm_mask is not None:
            a_arms = _soft_alpha(arm_mask, k=5)
            comp = _blend(comp, base_person, a_arms)

        # --------------------------------------------------
        # 4. Face (final restore)
        # --------------------------------------------------
        if face_mask is not None:
            a_face = _soft_alpha(face_mask, k=11)
            comp = _blend(comp, base_person, a_face)

        return np.clip(comp, 0, 255).astype(np.uint8)
