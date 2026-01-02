"""
Geometry Utilities (PRODUCTION – FINAL v2.1)
--------------------------------------------
Pure geometric helper functions used across physics-based saree draping.

Rules:
- NO image I/O
- NO ML
- Deterministic math only
- Numerically stable
- Drop-in compatible (no API changes)
"""

from typing import Tuple
import numpy as np


# ------------------------------------------------------------------
# Point helpers
# ------------------------------------------------------------------

def clamp_point(
    point: Tuple[int, int],
    height: int,
    width: int
) -> Tuple[int, int]:
    """
    Clamps a point to image bounds.
    Safe for negative or overflow coordinates.
    """
    if point is None:
        return (0, 0)

    x = int(np.clip(point[0], 0, width - 1))
    y = int(np.clip(point[1], 0, height - 1))
    return x, y


def midpoint(
    p1: Tuple[int, int],
    p2: Tuple[int, int]
) -> Tuple[int, int]:
    """
    Returns midpoint between two points.
    Deterministic and integer-safe.
    """
    if p1 is None or p2 is None:
        return (0, 0)

    return (
        (p1[0] + p2[0]) // 2,
        (p1[1] + p2[1]) // 2
    )


# ------------------------------------------------------------------
# Vector math
# ------------------------------------------------------------------

def vector(
    p1: Tuple[int, int],
    p2: Tuple[int, int]
) -> np.ndarray:
    """
    Returns vector from p1 to p2 as float32.
    """
    if p1 is None or p2 is None:
        return np.zeros(2, dtype=np.float32)

    return np.array(
        (p2[0] - p1[0], p2[1] - p1[1]),
        dtype=np.float32
    )


def unit_vector(v: np.ndarray) -> np.ndarray:
    """
    Normalizes a vector safely.
    Returns zero-vector if magnitude is near-zero or invalid.
    """
    if v is None:
        return np.zeros(2, dtype=np.float32)

    norm = float(np.linalg.norm(v))

    if not np.isfinite(norm) or norm < 1e-6:
        return np.zeros_like(v, dtype=np.float32)

    return (v / norm).astype(np.float32)


def perpendicular(v: np.ndarray) -> np.ndarray:
    """
    Returns perpendicular vector (rotated 90 degrees CCW).
    """
    if v is None or v.shape[0] != 2:
        return np.zeros(2, dtype=np.float32)

    return np.array(
        (-v[1], v[0]),
        dtype=np.float32
    )


# ------------------------------------------------------------------
# Interpolation
# ------------------------------------------------------------------

def lerp(
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    t: float
) -> Tuple[int, int]:
    """
    Linear interpolation between two points.
    Clamped and deterministic.
    """
    if p1 is None or p2 is None:
        return (0, 0)

    t = float(np.clip(t, 0.0, 1.0))

    x = int(round(p1[0] + t * (p2[0] - p1[0])))
    y = int(round(p1[1] + t * (p2[1] - p1[1])))

    return x, y


# ------------------------------------------------------------------
# Distance helpers
# ------------------------------------------------------------------

def distance(
    p1: Tuple[int, int],
    p2: Tuple[int, int]
) -> float:
    """
    Euclidean distance between two points.
    """
    if p1 is None or p2 is None:
        return 0.0

    dx = float(p1[0] - p2[0])
    dy = float(p1[1] - p2[1])

    return float(np.sqrt(dx * dx + dy * dy))


def distance_sq(
    p1: Tuple[int, int],
    p2: Tuple[int, int]
) -> float:
    """
    Squared Euclidean distance (faster, no sqrt).
    Useful for comparisons.
    """
    if p1 is None or p2 is None:
        return 0.0

    dx = float(p1[0] - p2[0])
    dy = float(p1[1] - p2[1])

    return dx * dx + dy * dy
