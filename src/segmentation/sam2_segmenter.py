"""
SAM2 Garment Segmenter (PRODUCTION – VTON SAFE v2)
-------------------------------------------------
Stable full-body garment segmentation for Saree VTON.
"""

from typing import Dict, Any, List
import numpy as np
import torch
import cv2
import logging
import os

from src.segmentation.mask_refine import refine_mask

logger = logging.getLogger("saree_vton.segmentation.sam2")


class GarmentSegmenter:
    def __init__(self, cfg: Dict[str, Any]):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from hydra import initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        sam2_cfg = cfg["sam2"]

        full_config_path = os.path.abspath(sam2_cfg["config_path"])
        checkpoint_path = os.path.abspath(sam2_cfg["checkpoint_path"])
        config_dir = os.path.dirname(full_config_path)
        config_file_name = os.path.basename(full_config_path)

        device_str = sam2_cfg.get("device", "cuda")
        self.device = torch.device(
            device_str if torch.cuda.is_available() else "cpu"
        )

        # 🔒 IMPORTANT: prevent Hydra re-init crashes
        GlobalHydra.instance().clear()

        with initialize_config_dir(config_dir=config_dir, version_base="1.2"):
            sam_model = build_sam2(
                config_file=config_file_name,
                checkpoint=checkpoint_path,
                device=self.device
            )

        self.predictor = SAM2ImagePredictor(sam_model)

        logger.info("✅ SAM2 Garment Segmenter initialized (V2, refined)")

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------

    def segment(self, image: np.ndarray, pose_landmarks: Any) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image, got {image.shape}")

        h, w = image.shape[:2]
        self.predictor.set_image(image)

        points: List[List[int]] = []
        labels: List[int] = []

        def _pt(lm):
            if not np.isfinite(lm.x) or not np.isfinite(lm.y):
                return None
            x = int(np.clip(lm.x * w, 0, w - 1))
            y = int(np.clip(lm.y * h, 0, h - 1))
            return [x, y]

        # --------------------------------------------------
        # Positive points (torso + legs)
        # --------------------------------------------------
        lower_visible = False
        for idx in (11, 12, 23, 24, 25, 26, 27, 28):
            lm = pose_landmarks[idx]
            if lm.visibility > 0.45:
                p = _pt(lm)
                if p:
                    points.append(p)
                    labels.append(1)
                    if idx >= 25:
                        lower_visible = True

        # --------------------------------------------------
        # Negative points (face only)
        # --------------------------------------------------
        for idx in range(0, 11):
            lm = pose_landmarks[idx]
            if lm.visibility > 0.35:
                p = _pt(lm)
                if p:
                    points.append(p)
                    labels.append(0)

        # --------------------------------------------------
        # Fallback (extreme cases)
        # --------------------------------------------------
        if not points:
            points = [[w // 2, h // 2]]
            labels = [1]

        point_coords = np.asarray(points, np.float32)
        point_labels = np.asarray(labels, np.int32)

        # ❌ DO NOT autocast SAM2
        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True
            )

        # --------------------------------------------------
        # Spatial clamp FIRST (garment bounds)
        # --------------------------------------------------
        y_top = int(0.12 * h)
        y_bot = int(0.97 * h)
        x_left = int(0.08 * w)
        x_right = int(0.92 * w)

        best_mask = None
        best_score = -1.0

        for m, s in zip(masks, scores):
            spatial = np.zeros_like(m)
            spatial[y_top:y_bot, x_left:x_right] = m[y_top:y_bot, x_left:x_right]

            fg_ratio = spatial.mean()
            if 0.05 < fg_ratio < 0.6 and s > best_score:
                best_mask = spatial
                best_score = s

        if best_mask is None:
            best_mask = masks[np.argmax(scores)]

        mask = (best_mask > 0.5).astype(np.uint8) * 255

        # --------------------------------------------------
        # Force vertical extension if legs weak
        # --------------------------------------------------
        if not lower_visible:
            logger.warning("Lower body weak; propagating mask downward")
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (15, 45)
            )
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel
            )

        # --------------------------------------------------
        # Edge smoothing (SAFE)
        # --------------------------------------------------
        mask = cv2.GaussianBlur(mask, (11, 11), 0)
        mask = (mask > 127).astype(np.uint8) * 255

        # --------------------------------------------------
        # FINAL refinement (CRITICAL for VTON physics)
        # --------------------------------------------------
        mask = refine_mask(mask)

        logger.info("✅ Garment mask refined (VTON-safe)")

        return mask
