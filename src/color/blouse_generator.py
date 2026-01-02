"""
Blouse Generator (PRODUCTION – TEXTURE v2.1)
--------------------------------------------
Stable, diffusion-friendly blouse fabric generator.

✔ Geometry safe
✔ SDXL-stable frequencies
✔ Directional weave
✔ Channel-correlated grain
✔ Subtle specular variation
✔ Contrast floor (prevents SDXL washout)
"""

import numpy as np
import cv2


class BlouseGenerator:
    def __init__(
        self,
        canvas_size=(1024, 1024),
        grain_strength=2.5
    ):
        self.h, self.w = canvas_size
        self.grain_strength = float(grain_strength)

    def generate(self, color_rgb: tuple) -> np.ndarray:
        """
        Generates a realistic blouse fabric texture.

        Args:
            color_rgb: (R, G, B)
        Returns:
            RGB uint8 fabric texture
        """

        # --------------------------------------------------
        # 1. Base fabric color
        # --------------------------------------------------
        fabric = np.full(
            (self.h, self.w, 3),
            color_rgb,
            dtype=np.float32
        )

        # --------------------------------------------------
        # 2. Correlated fabric grain (cloth micro-noise)
        # --------------------------------------------------
        grain = np.random.normal(
            0.0,
            self.grain_strength,
            (self.h, self.w, 1)
        ).astype(np.float32)

        fabric += grain  # same grain across RGB → cloth-like

        # --------------------------------------------------
        # 3. Directional weave (LOW frequency – SDXL safe)
        # --------------------------------------------------
        x = np.linspace(0, 5 * np.pi, self.w)
        y = np.linspace(0, 7 * np.pi, self.h)

        weave_x = np.sin(x)[None, :]
        weave_y = np.sin(y)[:, None]

        weave = weave_x * weave_y
        weave = cv2.GaussianBlur(weave, (11, 11), 0)

        fabric += weave[:, :, None] * 3.0

        # --------------------------------------------------
        # 4. Subtle vertical shading (body curvature hint)
        # --------------------------------------------------
        v_grad = np.linspace(1.04, 0.96, self.h).astype(np.float32)
        fabric *= v_grad[:, None, None]

        # --------------------------------------------------
        # 5. Micro-contrast stabilization (SDXL CRITICAL)
        # --------------------------------------------------
        fabric = cv2.GaussianBlur(fabric, (3, 3), 0)

        # If contrast collapses, inject tiny texture energy
        if fabric.max() - fabric.min() < 18:
            micro = np.random.normal(
                0.0, 1.8, fabric.shape
            ).astype(np.float32)
            fabric += micro

        # --------------------------------------------------
        # 6. Clamp + output
        # --------------------------------------------------
        fabric = np.clip(fabric, 0, 255).astype(np.uint8)

        return fabric
