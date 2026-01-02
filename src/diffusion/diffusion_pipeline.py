"""
Diffusion Pipeline (PRODUCTION – SDXL HARDENED v2.2)
---------------------------------------------------
SDXL + ControlNet IMG2IMG pipeline.

✔ SDXL latent-space correctness (UNet + ControlNet = 4ch)
✔ OpenPose RGB conditioning (3ch)
✔ VAE forced FP32 (black-image fix)
✔ UNet + ControlNet FP16
✔ Batched inputs (CRITICAL)
✔ Geometry-dominant ControlNet
✔ SDXL-safe normalization
"""

from typing import Dict, Optional
import logging
import torch
import numpy as np
import cv2
from PIL import Image

from diffusers import (
    StableDiffusionXLControlNetImg2ImgPipeline,
    AutoencoderKL,
)

from src.diffusion.controlnet_loader import load_controlnets
from src.diffusion.prompt_templates import (
    build_positive_prompt,
    build_negative_prompt
)

logger = logging.getLogger("saree_vton.diffusion.pipeline")


class DiffusionPipeline:
    """
    SDXL ControlNet IMG2IMG pipeline (production hardened).
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg

        runtime_cfg = cfg["runtime"]
        diffusion_cfg = cfg["diffusion"]

        # --------------------------------------------------
        # Device / dtype
        # --------------------------------------------------
        self.device = runtime_cfg.get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA unavailable → falling back to CPU")
            self.device = "cpu"

        self.dtype = (
            torch.float16
            if runtime_cfg.get("mixed_precision", True)
            else torch.float32
        )

        # --------------------------------------------------
        # ControlNet (LATENT – SDXL CORRECT)
        # --------------------------------------------------
        controlnets, scales = load_controlnets(
            controlnet_cfg=diffusion_cfg["controlnets"],
            expected_order=diffusion_cfg["controlnet_order"],
            device=self.device,
            dtype=self.dtype
        )

        if len(controlnets) != 1:
            raise RuntimeError("Only ONE ControlNet (OpenPose) is supported")

        self.controlnet = controlnets[0]
        self.controlnet_scale = float(scales[0])
        self.controlnet_key = diffusion_cfg["controlnet_order"][0]

        # --------------------------------------------------
        # SDXL VAE (FP32 – CRITICAL)
        # --------------------------------------------------
        logger.info("Loading SDXL VAE (FP32 forced)")

        vae = AutoencoderKL.from_pretrained(
            diffusion_cfg["vae_path"],
            torch_dtype=torch.float32,
            use_safetensors=True
        ).to(self.device)
        vae.eval()

        # --------------------------------------------------
        # SDXL ControlNet IMG2IMG Pipeline
        # --------------------------------------------------
        logger.info("Loading SDXL ControlNet IMG2IMG pipeline")

        self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            diffusion_cfg["base_model_path"],
            controlnet=self.controlnet,
            vae=vae,
            torch_dtype=self.dtype,
            use_safetensors=True,
        ).to(self.device)

        # ------------------ HARD ASSERTS ------------------
        assert self.pipe.unet.config.in_channels == 4, \
            "SDXL UNet must operate in latent space (4 channels)"
        assert self.controlnet.config.in_channels == 4, \
            "SDXL ControlNet must operate in latent space (4 channels)"

        # --------------------------------------------------
        # Performance / stability
        # --------------------------------------------------
        if runtime_cfg.get("enable_xformers", True) and self.device == "cuda":
            self.pipe.enable_xformers_memory_efficient_attention()

        if self.device == "cuda":
            self.pipe.vae.enable_tiling()
            self.pipe.vae.enable_slicing()

        self.pipe.safety_checker = None
        self.inference_cfg = diffusion_cfg["inference"]

        logger.info("✅ SDXL Diffusion pipeline ready (fully hardened)")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run(
        self,
        composite_image: np.ndarray,
        control_maps: Dict[str, np.ndarray],
        prompt_override: Optional[str] = None,
        negative_prompt_override: Optional[str] = None,
        seed: Optional[int] = None
    ) -> np.ndarray:

        # --------------------------------------------------
        # Prompts (geometry-safe)
        # --------------------------------------------------
        positive_prompt = build_positive_prompt(
            prompt_override or self.cfg["prompts"]["positive"]
        )
        negative_prompt = build_negative_prompt(
            negative_prompt_override or self.cfg["prompts"]["negative"]
        )

        # --------------------------------------------------
        # Init image normalization (SDXL SAFE)
        # --------------------------------------------------
        img = composite_image.astype(np.uint8)

        if img.mean() < 50:
            img = np.clip(img.astype(np.float32) + 70, 0, 255).astype(np.uint8)

        if img.max() - img.min() < 30:
            img = np.clip(
                img.astype(np.float32) +
                np.random.normal(0, 4, img.shape),
                0, 255
            ).astype(np.uint8)

        init_image = Image.fromarray(img, "RGB")

        # --------------------------------------------------
        # Control image (RGB, BATCHED – CRITICAL)
        # --------------------------------------------------
        control_map = control_maps[self.controlnet_key]
        if control_map.ndim == 2:
            control_map = cv2.cvtColor(control_map, cv2.COLOR_GRAY2RGB)

        control_image = [Image.fromarray(control_map, "RGB")]

        # --------------------------------------------------
        # Generator
        # --------------------------------------------------
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        strength = min(float(self.inference_cfg["strength"]), 0.30)

        logger.info(
            f"SDXL IMG2IMG | steps={self.inference_cfg['steps']} | strength={strength}"
        )

        # --------------------------------------------------
        # SDXL IMG2IMG + ControlNet
        # --------------------------------------------------
        result = self.pipe(
            prompt=[positive_prompt],
            negative_prompt=[negative_prompt],
            image=[init_image],
            control_image=control_image,
            strength=strength,
            controlnet_conditioning_scale=self.controlnet_scale,
            num_inference_steps=self.inference_cfg["steps"],
            guidance_scale=self.inference_cfg["guidance_scale"],
            generator=generator,
            guess_mode=False,      # geometry authority
            output_type="pil",
        )

        return np.array(result.images[0])
