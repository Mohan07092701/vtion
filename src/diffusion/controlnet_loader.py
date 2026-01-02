"""
ControlNet Loader (SDXL SAFE – FINAL v3)
---------------------------------------
STRICT loader for SDXL ControlNets (LATENT-SPACE).

Guarantees:
- ✔ SDXL only (cross_attention_dim = 2048)
- ✔ Latent ControlNets ONLY (in_channels = 4)
- ✔ RGB conditioning (OpenPose = 3 channels)
- ✔ Blocks SD1.x / SD2.x ControlNets
- ✔ FP16-on-CPU safety
- ✔ Prevents silent black outputs
"""

from typing import Dict, List, Tuple
import logging
import torch
import os
import json

from diffusers import ControlNetModel

logger = logging.getLogger("saree_vton.diffusion.controlnet")


def load_controlnets(
    controlnet_cfg: Dict,
    expected_order: List[str],
    device: str = "cuda",
    dtype: torch.dtype = torch.float16
) -> Tuple[List[ControlNetModel], List[float]]:

    if not expected_order:
        raise ValueError("expected_order cannot be empty")

    # --------------------------------------------------
    # Device / dtype safety
    # --------------------------------------------------
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    device = torch.device(device)

    if device.type == "cpu" and dtype == torch.float16:
        logger.warning("FP16 on CPU is unsafe → forcing FP32")
        dtype = torch.float32

    controlnets: List[ControlNetModel] = []
    scales: List[float] = []

    # --------------------------------------------------
    # Load ControlNets
    # --------------------------------------------------
    for name in expected_order:
        if name not in controlnet_cfg:
            raise KeyError(f"Missing ControlNet config for '{name}'")

        cfg = controlnet_cfg[name]
        model_path = cfg["path"]
        scale = float(cfg["conditioning_scale"])

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ControlNet path not found: {model_path}")

        config_path = os.path.join(model_path, "config.json")
        if not os.path.exists(config_path):
            raise RuntimeError(f"{name} ControlNet missing config.json")

        with open(config_path, "r") as f:
            cfg_json = json.load(f)

        # --------------------------------------------------
        # HARD SDXL VALIDATION
        # --------------------------------------------------

        # 1. SDXL attention dimension
        if cfg_json.get("cross_attention_dim") != 2048:
            raise RuntimeError(
                f"{name} is NOT SDXL compatible "
                f"(cross_attention_dim != 2048)"
            )

        # 2. Conditioning channels (OpenPose RGB)
        cond_ch = cfg_json.get("conditioning_channels")
        if cond_ch != 3:
            raise RuntimeError(
                f"{name} has conditioning_channels={cond_ch} "
                f"(expected 3 for OpenPose RGB)"
            )

        # 3. ✅ REQUIRED: latent ControlNet
        in_ch = cfg_json.get("in_channels")
        if in_ch != 4:
            raise RuntimeError(
                f"{name} has in_channels={in_ch}. "
                f"SDXL ControlNets MUST use in_channels=4 (latent space)"
            )

        # 4. Encoder hidden dim sanity
        if cfg_json.get("encoder_hid_dim") not in (None, 2048):
            raise RuntimeError(
                f"{name} encoder_hid_dim mismatch (expected 2048)"
            )

        # --------------------------------------------------
        # Conditioning scale clamp
        # --------------------------------------------------
        if scale > 0.5:
            logger.warning(
                f"{name}: conditioning_scale={scale} too high → clamping to 0.5"
            )
            scale = 0.5

        # --------------------------------------------------
        # Load ControlNet
        # --------------------------------------------------
        logger.info(f"🔗 Loading SDXL ControlNet [{name}]")
        logger.info(f"   ├─ path: {model_path}")
        logger.info(f"   ├─ dtype: {dtype}")
        logger.info(f"   └─ conditioning_scale: {scale}")

        cn = ControlNetModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            variant=None
        )

        cn.to(device)
        cn.eval()

        for p in cn.parameters():
            p.requires_grad_(False)

        cn.to(memory_format=torch.contiguous_format)

        # Final assert (belt + suspenders)
        assert cn.config.in_channels == 4

        controlnets.append(cn)
        scales.append(scale)

    logger.info(
        f"✅ Loaded {len(controlnets)} SDXL ControlNet(s) on {device.type}"
    )

    return controlnets, scales
