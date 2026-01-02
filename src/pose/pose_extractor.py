"""
Pose Extractor (PRODUCTION – SAREE SAFE v2)
------------------------------------------
MediaPipe-based human pose extraction for Saree VTON.

✔ RGB enforced
✔ Full-body sanity checks
✔ Saree-safe geometry validation
✔ Thread-safe
"""

from typing import Dict, Any
import numpy as np
import logging
import threading

logger = logging.getLogger("saree_vton.pose.extractor")


class PoseExtractor:
    """
    MediaPipe Pose wrapper with saree-safe guarantees.
    """

    def __init__(self, cfg: Dict | None):
        cfg = cfg or {}
        self.cfg = cfg

        try:
            import mediapipe as mp
        except ImportError as e:
            raise ImportError(
                "mediapipe is not installed. Install via `pip install mediapipe`"
            ) from e

        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=cfg.get("static_image_mode", True),
            model_complexity=cfg.get("model_complexity", 2),
            min_detection_confidence=cfg.get("min_detection_confidence", 0.5),
            min_tracking_confidence=cfg.get("min_tracking_confidence", 0.5),
            smooth_landmarks=False,
            enable_segmentation=False
        )

        self.visibility_threshold = float(cfg.get("visibility_threshold", 0.35))
        self._lock = threading.Lock()

        logger.info("✅ MediaPipe Pose initialized (saree-safe v2)")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_image(self, image: np.ndarray) -> Dict[str, Any]:

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"Expected RGB image (H, W, 3), got shape {image.shape}"
            )

        # 🔒 Enforce uint8 RGB
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]

        with self._lock:
            results = self.pose.process(image)

        if results.pose_landmarks is None:
            logger.warning("No pose detected")
            return self._fail(h, w)

        landmarks = results.pose_landmarks.landmark

        # NaN / Inf guard
        for lm in landmarks:
            if not np.isfinite(lm.x) or not np.isfinite(lm.y):
                logger.warning("Invalid landmark values detected")
                return self._fail(h, w)

        visibility_ok = self._check_saree_visibility(landmarks, h)

        return {
            "landmarks": landmarks,
            "pose_landmarks": landmarks,
            "visibility_ok": visibility_ok,
            "image_height": h,
            "image_width": w,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fail(self, h, w):
        return {
            "landmarks": None,
            "pose_landmarks": None,
            "visibility_ok": False,
            "image_height": h,
            "image_width": w,
        }

    def _check_saree_visibility(self, landmarks, image_height) -> bool:
        """
        Saree-safe visibility + geometry + full-body sanity check.
        """

        def vis(i):
            return landmarks[i].visibility >= self.visibility_threshold

        # ---------------- Shoulders + Hips ----------------
        shoulders = [i for i in (11, 12) if vis(i)]
        hips = [i for i in (23, 24) if vis(i)]

        if not shoulders:
            logger.warning("Both shoulders invisible")
            return False

        if not hips:
            logger.warning("Both hips invisible")
            return False

        shoulder_y = min(landmarks[i].y for i in shoulders)
        hip_y = max(landmarks[i].y for i in hips)

        torso_px = (hip_y - shoulder_y) * image_height
        if torso_px < 0.10 * image_height:
            logger.warning("Torso height too small for saree draping")
            return False

        # ---------------- Legs sanity (FULL BODY) ----------------
        leg_ok = False
        for hip, knee, ankle in [(23, 25, 27), (24, 26, 28)]:
            if vis(hip) and vis(knee):
                if (landmarks[knee].y - landmarks[hip].y) * image_height > 0.05 * image_height:
                    leg_ok = True
                    break

        if not leg_ok:
            logger.warning("Leg geometry insufficient for full-body saree")
            return False

        return True
