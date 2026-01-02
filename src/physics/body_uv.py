"""
Body UV Frame Builder (PRODUCTION – HARDENED v1.1)
--------------------------------------------------
Builds a stable body-aligned coordinate system for saree draping.

Outputs geometry ONLY (no image ops):
- waist curve
- leg centerlines
- shoulder-arm chains
- gravity axis

CRASH-SAFE:
✔ Handles missing legs
✔ Handles partial visibility
✔ Deterministic fallbacks
"""

from typing import Dict, Tuple, List
import numpy as np

from src.pose.pose_utils import landmark_to_pixel
from src.physics.geometry_utils import (
    clamp_point,
    midpoint,
    unit_vector,
    perpendicular,
)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _lerp(p1, p2, t: float):
    t = float(np.clip(t, 0.0, 1.0))
    return (
        int(p1[0] + t * (p2[0] - p1[0])),
        int(p1[1] + t * (p2[1] - p1[1])),
    )


# ---------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------

class BodyUVBuilder:
    """
    Builds a deterministic body coordinate frame from MediaPipe pose.
    """

    def __init__(self, visibility_threshold: float = 0.35):
        self.vis = float(visibility_threshold)

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def build(
        self,
        landmarks,
        image_height: int,
        image_width: int
    ) -> Dict[str, object]:
        """
        Returns a dictionary of body UV primitives.
        """

        # -------------------------------
        # Core anchors (STRICT)
        # -------------------------------
        ls = self._pt(landmarks, 11, image_height, image_width)
        rs = self._pt(landmarks, 12, image_height, image_width)
        lh = self._pt(landmarks, 23, image_height, image_width)
        rh = self._pt(landmarks, 24, image_height, image_width)

        shoulder_center = midpoint(ls, rs)
        waist_center = midpoint(lh, rh)

        # -------------------------------
        # Gravity + lateral axes
        # -------------------------------
        gravity_vec = unit_vector(
            np.array(waist_center, np.float32) -
            np.array(shoulder_center, np.float32)
        )

        lateral_vec = perpendicular(gravity_vec)

        # -------------------------------
        # Waist curve (critical)
        # -------------------------------
        waist_curve = self._build_waist_curve(
            lh, rh, image_height, image_width
        )

        # -------------------------------
        # Leg centerlines (CRASH-SAFE)
        # -------------------------------
        left_leg = self._build_leg_chain(
            landmarks, (23, 25, 27),
            image_height, image_width
        )

        right_leg = self._build_leg_chain(
            landmarks, (24, 26, 28),
            image_height, image_width
        )

        # -------------------------------
        # Arm chains (occlusion helpers)
        # -------------------------------
        left_arm = self._build_arm_chain(
            landmarks, (11, 13, 15),
            image_height, image_width
        )

        right_arm = self._build_arm_chain(
            landmarks, (12, 14, 16),
            image_height, image_width
        )

        return {
            # Core frame
            "shoulder_center": shoulder_center,
            "waist_center": waist_center,
            "gravity_vec": gravity_vec,
            "lateral_vec": lateral_vec,

            # Saree-critical geometry
            "waist_curve": waist_curve,
            "left_leg": left_leg,
            "right_leg": right_leg,

            # Occlusion helpers
            "left_arm": left_arm,
            "right_arm": right_arm,
        }

    # -----------------------------------------------------------------
    # Internal builders
    # -----------------------------------------------------------------

    def _pt(self, lms, idx, h, w):
        lm = lms[idx]
        if lm.visibility < self.vis:
            raise ValueError(f"Landmark {idx} not visible enough")
        return clamp_point(
            landmark_to_pixel(lm, h, w), h, w
        )

    def _build_waist_curve(
        self,
        left_hip: Tuple[int, int],
        right_hip: Tuple[int, int],
        h: int,
        w: int,
        samples: int = 9
    ) -> List[Tuple[int, int]]:
        """
        Smooth waist curve between hips.
        """
        curve = []
        for i in range(samples):
            t = i / (samples - 1)
            p = _lerp(left_hip, right_hip, t)
            curve.append(clamp_point(p, h, w))
        return curve

    def _build_leg_chain(
        self,
        lms,
        idxs: Tuple[int, int, int],
        h: int,
        w: int
    ) -> List[Tuple[int, int]]:
        """
        Hip → Knee → Ankle chain (CRASH-SAFE).
        """
        chain: List[Tuple[int, int]] = []

        for idx in idxs:
            lm = lms[idx]
            if lm.visibility >= self.vis:
                chain.append(
                    clamp_point(
                        landmark_to_pixel(lm, h, w), h, w
                    )
                )

        # -------------------------------
        # SAFE fallback (no crashes)
        # -------------------------------
        if len(chain) < 2:
            if len(chain) == 1:
                hip = chain[0]
            else:
                # Synthetic hip (image-centered, waist-level)
                hip = (w // 2, int(0.55 * h))

            chain = [
                hip,
                (hip[0], min(h - 1, hip[1] + int(0.35 * h))),
            ]

        return chain

    def _build_arm_chain(
        self,
        lms,
        idxs: Tuple[int, int, int],
        h: int,
        w: int
    ) -> List[Tuple[int, int]]:
        """
        Shoulder → Elbow → Wrist chain.
        """
        chain: List[Tuple[int, int]] = []

        for idx in idxs:
            lm = lms[idx]
            if lm.visibility >= self.vis:
                chain.append(
                    clamp_point(
                        landmark_to_pixel(lm, h, w), h, w
                    )
                )

        return chain
