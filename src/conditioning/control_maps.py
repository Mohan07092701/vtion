"""
Control Maps (PRODUCTION – FULL BODY v2.1)
-----------------------------------------
Assembles ControlNet conditioning maps for full-body diffusion.

✔ Full-body (shoulders → ankles)
✔ SDXL-safe thick strokes
✔ Spine + ground anchors
✔ Resolution-safe (matches composite image)
✔ Geometry-dominant
"""

from typing import Dict, Tuple
import numpy as np
import cv2
import logging

from src.pose.pose_utils import landmark_to_pixel

logger = logging.getLogger("saree_vton.conditioning.maps")


class ControlMapBuilder:
    """
    Builds ControlNet conditioning maps (OpenPose-style) for SDXL.
    """

    _JOINT_IDS = [
        11, 12,        # shoulders
        13, 14,        # elbows
        23, 24,        # hips
        25, 26,        # knees
        27, 28         # ankles
    ]

    _CONNECTIONS = [
        (11, 12),
        (11, 13), (12, 14),
        (11, 23), (12, 24),
        (23, 24),
        (23, 25), (24, 26),
        (25, 27), (26, 28)
    ]

    def __init__(self, image_size: Tuple[int, int], pose_radius: int):
        self.pose_radius = max(int(pose_radius), 6)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_all(
        self,
        coarse_saree_rgb: np.ndarray,
        coarse_saree_mask: np.ndarray,
        body_mask: np.ndarray,
        pose_landmarks
    ) -> Dict[str, np.ndarray]:

        if pose_landmarks is None:
            raise RuntimeError("Pose landmarks missing")

        # 🔒 IMPORTANT: match actual image resolution
        H, W = coarse_saree_rgb.shape[:2]

        openpose_map = self._build_pose_map(
            pose_landmarks,
            (H, W)
        )

        logger.info("Control maps built: ['openpose'] (full body v2.1)")

        return {
            "openpose": openpose_map
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_pose_map(
        self,
        landmarks,
        shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Builds SDXL-safe OpenPose control map.
        """
        h, w = shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        points = {}

        # --------------------------------------------------
        # 1. Draw joints
        # --------------------------------------------------
        for idx in self._JOINT_IDS:
            lm = landmarks[idx]
            if lm.visibility < 0.25:
                continue

            x, y = landmark_to_pixel(lm, h, w)
            points[idx] = (x, y)

            cv2.circle(
                canvas,
                (x, y),
                self.pose_radius + 3,
                (255, 255, 255),
                -1
            )

        # --------------------------------------------------
        # 2. Draw bones
        # --------------------------------------------------
        for a, b in self._CONNECTIONS:
            if a in points and b in points:
                cv2.line(
                    canvas,
                    points[a],
                    points[b],
                    (255, 255, 255),
                    thickness=self.pose_radius + 3
                )

        # --------------------------------------------------
        # 3. Spine anchor (critical)
        # --------------------------------------------------
        if all(k in points for k in (11, 12, 23, 24)):
            sc = (
                (points[11][0] + points[12][0]) // 2,
                (points[11][1] + points[12][1]) // 2
            )
            wc = (
                (points[23][0] + points[24][0]) // 2,
                (points[23][1] + points[24][1]) // 2
            )

            cv2.line(
                canvas,
                sc,
                wc,
                (255, 255, 255),
                thickness=self.pose_radius + 6
            )

        # --------------------------------------------------
        # 4. Ground anchor (ankles → floor)
        # --------------------------------------------------
        if 27 in points and 28 in points:
            ankle_center = (
                (points[27][0] + points[28][0]) // 2,
                (points[27][1] + points[28][1]) // 2
            )

            cv2.line(
                canvas,
                ankle_center,
                (ankle_center[0], h - 1),
                (255, 255, 255),
                thickness=self.pose_radius + 5
            )

        # --------------------------------------------------
        # 5. SDXL reinforcement
        # --------------------------------------------------
        canvas = cv2.GaussianBlur(canvas, (9, 9), 0)

        if canvas.mean() < 6:
            canvas = cv2.dilate(
                canvas,
                np.ones((7, 7), np.uint8),
                iterations=1
            )

        if canvas.std() < 3.0:
            noise = np.random.normal(0, 1.5, canvas.shape).astype(np.float32)
            canvas = np.clip(
                canvas.astype(np.float32) + noise,
                0, 255
            ).astype(np.uint8)

        return canvas
