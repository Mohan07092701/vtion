"""
Color Analysis (PRODUCTION – FINAL v2.1, SDXL-SAFE)
--------------------------------------------------
Extracts dominant and accent colors from saree fabric using LAB color space.

v2.1 fixes:
✔ Safe border crop (never empty)
✔ LAB → RGB conversion hardened
✔ Accent fallback improved
✔ Fully deterministic
"""

from typing import List, Tuple, Dict
import numpy as np
import cv2
import logging

logger = logging.getLogger("saree_vton.color.analysis")


class ColorAnalyzer:
    """
    Extracts dominant and accent colors from saree fabric.
    """

    def __init__(self, cfg: Dict):
        self.num_clusters = int(cfg.get("num_clusters", 5))
        self.brightness_threshold = float(cfg.get("brightness_threshold", 30))
        self.color_distance_threshold = float(
            cfg.get("color_distance_threshold", 18.0)
        )
        self.max_pixels = int(cfg.get("max_pixels", 50000))

        # SDXL safety floors
        self.min_rgb_brightness = int(cfg.get("min_rgb_brightness", 20))
        self.min_contrast = int(cfg.get("min_contrast", 12))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_palette(
        self,
        saree_rgb: np.ndarray
    ) -> List[Tuple[int, int, int]]:

        if saree_rgb.ndim != 3 or saree_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected RGB image (H, W, 3), got {saree_rgb.shape}"
            )

        H, W = saree_rgb.shape[:2]

        # --------------------------------------------------
        # Border-safe crop (never empty)
        # --------------------------------------------------
        pad_h = min(int(0.05 * H), H // 4)
        pad_w = min(int(0.05 * W), W // 4)

        cropped = saree_rgb[
            pad_h:H - pad_h,
            pad_w:W - pad_w
        ]

        if cropped.size == 0:
            logger.warning("Crop collapsed; using full image")
            cropped = saree_rgb

        # --------------------------------------------------
        # Convert to LAB
        # --------------------------------------------------
        lab = cv2.cvtColor(cropped, cv2.COLOR_RGB2LAB)
        pixels = lab.reshape(-1, 3).astype(np.float32)

        # --------------------------------------------------
        # Deterministic subsampling
        # --------------------------------------------------
        if pixels.shape[0] > self.max_pixels:
            idx = np.linspace(
                0,
                pixels.shape[0] - 1,
                self.max_pixels
            ).astype(int)
            pixels = pixels[idx]

        # --------------------------------------------------
        # Remove dark pixels
        # --------------------------------------------------
        pixels = pixels[pixels[:, 0] > self.brightness_threshold]

        if pixels.size == 0:
            logger.warning("No valid pixels; using global mean")
            mean_rgb = np.mean(
                saree_rgb.reshape(-1, 3),
                axis=0
            )
            return [self._safe_rgb(mean_rgb)]

        if pixels.shape[0] < self.num_clusters:
            logger.warning("Too few pixels; using median LAB")
            return [self._median_lab_to_rgb(pixels)]

        # --------------------------------------------------
        # K-Means (deterministic)
        # --------------------------------------------------
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            25,
            0.1
        )

        _, labels, centers = cv2.kmeans(
            pixels,
            self.num_clusters,
            None,
            criteria,
            5,
            cv2.KMEANS_PP_CENTERS
        )

        # --------------------------------------------------
        # Sort by dominance
        # --------------------------------------------------
        _, counts = np.unique(labels, return_counts=True)
        centers = centers[np.argsort(-counts)]

        # --------------------------------------------------
        # LAB → RGB (SAFE)
        # --------------------------------------------------
        palette: List[Tuple[int, int, int]] = []
        for lab_color in centers:
            lab_pixel = np.uint8([[np.clip(lab_color, 0, 255)]])
            rgb = cv2.cvtColor(
                lab_pixel,
                cv2.COLOR_LAB2RGB
            )[0][0]
            palette.append(self._safe_rgb(rgb))

        palette = self._dedupe_palette(palette)

        if not palette:
            mean_rgb = np.mean(
                saree_rgb.reshape(-1, 3),
                axis=0
            )
            palette = [self._safe_rgb(mean_rgb)]

        return palette

    def select_accent_color(
        self,
        palette: List[Tuple[int, int, int]]
    ) -> Tuple[int, int, int]:

        if not palette:
            raise ValueError("Empty palette")

        dominant = palette[0]
        dom_lab = cv2.cvtColor(
            np.uint8([[dominant]]),
            cv2.COLOR_RGB2LAB
        )[0][0]

        best = None
        best_score = -1.0

        for color in palette[1:]:
            lab = cv2.cvtColor(
                np.uint8([[color]]),
                cv2.COLOR_RGB2LAB
            )[0][0]

            chroma = np.linalg.norm(dom_lab[1:] - lab[1:])
            light = abs(int(dom_lab[0]) - int(lab[0]))

            score = chroma + 0.5 * light

            if score > best_score and chroma > self.color_distance_threshold:
                best = color
                best_score = score

        # Fallback: brightness contrast if chroma weak
        if best is None and len(palette) > 1:
            palette_sorted = sorted(
                palette,
                key=lambda c: abs(np.mean(c) - np.mean(dominant)),
                reverse=True
            )
            best = palette_sorted[0]

        return best if best is not None else dominant

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _median_lab_to_rgb(
        self,
        pixels: np.ndarray
    ) -> Tuple[int, int, int]:
        median_lab = np.median(pixels, axis=0)
        lab_pixel = np.uint8([[np.clip(median_lab, 0, 255)]])
        rgb = cv2.cvtColor(
            lab_pixel,
            cv2.COLOR_LAB2RGB
        )[0][0]
        return self._safe_rgb(rgb)

    def _safe_rgb(
        self,
        rgb: np.ndarray
    ) -> Tuple[int, int, int]:

        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        if rgb.mean() < self.min_rgb_brightness:
            rgb = np.clip(
                rgb + self.min_rgb_brightness,
                0, 255
            )

        if int(rgb.max()) - int(rgb.min()) < self.min_contrast:
            rgb = np.clip(
                rgb.astype(np.int16) + np.array([6, -2, -6]),
                0, 255
            ).astype(np.uint8)

        return tuple(map(int, rgb))

    def _dedupe_palette(
        self,
        palette: List[Tuple[int, int, int]],
        threshold: float = 6.0
    ) -> List[Tuple[int, int, int]]:

        deduped: List[Tuple[int, int, int]] = []

        for color in palette:
            lab = cv2.cvtColor(
                np.uint8([[color]]),
                cv2.COLOR_RGB2LAB
            )[0][0]

            if all(
                np.linalg.norm(
                    lab[1:] -
                    cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2LAB)[0][0][1:]
                ) >= threshold
                for c in deduped
            ):
                deduped.append(color)

        return deduped
