"""
Pose Utilities (PRODUCTION – FINAL, HARDENED v2)
-----------------------------------------------
Pure helper functions for working with MediaPipe pose landmarks.
"""

from typing import Tuple, Dict
import numpy as np


# ------------------------------------------------------------------
# Coordinate helpers
# ------------------------------------------------------------------

def landmark_to_pixel(
    landmark,
    image_height: int,
    image_width: int
) -> Tuple[int, int]:
    """
    Converts normalized landmark to pixel coords with numeric safety.
    """
    if not np.isfinite(landmark.x) or not np.isfinite(landmark.y):
        raise ValueError("Landmark contains NaN/Inf")

    x = int(np.clip(landmark.x * image_width, 0, image_width - 1))
    y = int(np.clip(landmark.y * image_height, 0, image_height - 1))
    return x, y


def midpoint(
    p1: Tuple[int, int],
    p2: Tuple[int, int]
) -> Tuple[int, int]:
    return (
        (p1[0] + p2[0]) // 2,
        (p1[1] + p2[1]) // 2
    )


def euclidean_distance(
    p1: Tuple[int, int],
    p2: Tuple[int, int]
) -> float:
    return float(
        np.linalg.norm(
            np.array(p1, dtype=np.float32) -
            np.array(p2, dtype=np.float32)
        )
    )


# ------------------------------------------------------------------
# Body anchor extraction
# ------------------------------------------------------------------

def extract_body_anchors(
    landmarks,
    image_height: int,
    image_width: int,
    visibility_threshold: float = 0.4
) -> Dict[str, Tuple[int, int]]:
    """
    Extracts key body anchors required for saree draping.

    GUARANTEES:
    - Never returns None anchors
    - Anchors always inside image bounds
    - Geometry sanity enforced
    - Full-body safe (legs optional)
    """

    if landmarks is None:
        raise ValueError("No pose landmarks provided")

    def _is_visible(idx: int) -> bool:
        return (
            landmarks[idx].visibility >= visibility_threshold and
            np.isfinite(landmarks[idx].x) and
            np.isfinite(landmarks[idx].y)
        )

    # ---------------- Visibility flags ----------------
    ls_ok = _is_visible(11)
    rs_ok = _is_visible(12)
    lh_ok = _is_visible(23)
    rh_ok = _is_visible(24)

    if not (ls_ok or rs_ok):
        raise ValueError("Both shoulders have low visibility")

    if not (lh_ok or rh_ok):
        raise ValueError("Both hips have low visibility")

    # ---------------- Raw anchors ----------------
    left_shoulder = landmark_to_pixel(landmarks[11], image_height, image_width) if ls_ok else None
    right_shoulder = landmark_to_pixel(landmarks[12], image_height, image_width) if rs_ok else None
    left_hip = landmark_to_pixel(landmarks[23], image_height, image_width) if lh_ok else None
    right_hip = landmark_to_pixel(landmarks[24], image_height, image_width) if rh_ok else None

    shoulder_center = (
        midpoint(left_shoulder, right_shoulder)
        if left_shoulder and right_shoulder
        else left_shoulder or right_shoulder
    )

    waist_center = (
        midpoint(left_hip, right_hip)
        if left_hip and right_hip
        else left_hip or right_hip
    )

    # ---------------- Clamp ----------------
    def _clamp(p):
        return (
            int(np.clip(p[0], 0, image_width - 1)),
            int(np.clip(p[1], 0, image_height - 1)),
        )

    shoulder_center = _clamp(shoulder_center)
    waist_center = _clamp(waist_center)

    # ---------------- Geometry sanity ----------------
    min_vertical_gap = int(0.10 * image_height)

    # Ensure waist BELOW shoulder
    if waist_center[1] <= shoulder_center[1]:
        waist_center = (
            waist_center[0],
            min(image_height - 1, shoulder_center[1] + min_vertical_gap)
        )

    # Enforce minimum torso height
    if abs(waist_center[1] - shoulder_center[1]) < min_vertical_gap:
        waist_center = (
            waist_center[0],
            min(image_height - 1, shoulder_center[1] + min_vertical_gap)
        )

    # Enforce hip width if both hips visible
    if left_hip and right_hip:
        hip_dist = euclidean_distance(left_hip, right_hip)
        if hip_dist < 0.1 * image_width:
            mid_x = waist_center[0]
            offset = int(0.05 * image_width)
            left_hip = (mid_x - offset, waist_center[1])
            right_hip = (mid_x + offset, waist_center[1])

    return {
        "left_shoulder": left_shoulder or shoulder_center,
        "right_shoulder": right_shoulder or shoulder_center,
        "left_hip": left_hip or waist_center,
        "right_hip": right_hip or waist_center,
        "shoulder_center": shoulder_center,
        "waist_center": waist_center,
    }
