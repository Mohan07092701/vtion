#!/usr/bin/env python3
"""
Saree VTON CLI Inference
=======================
Runs a single end-to-end saree try-on using the production orchestrator.
"""

import argparse
import yaml
import logging
import cv2
import sys
import os
from pathlib import Path

import torch

from src.utils.logging_utils import setup_logging
from src.utils.image_io import load_image

from src.pose.pose_extractor import PoseExtractor
from src.segmentation.sam2_segmenter import GarmentSegmenter
from src.diffusion.diffusion_pipeline import DiffusionPipeline
from src.orchestrator import SareeVTONOrchestrator


# ------------------------------------------------------------------
# Argument parsing
# ------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Saree Virtual Try-On CLI"
    )

    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--person", type=str, required=True)
    parser.add_argument("--saree", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--neg-prompt", type=str, default=None)

    return parser.parse_args()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    args = parse_args()

    # --------------------------------------------------
    # Load config
    # --------------------------------------------------
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # --------------------------------------------------
    # Validate config (STRICT)
    # --------------------------------------------------
    required_blocks = [
        "logging",
        "runtime",
        "image",
        "pose",
        "segmentation",
        "physics",
        "conditioning",
        "diffusion",
        "prompts",
    ]

    for key in required_blocks:
        if key not in cfg:
            print(f"❌ Missing required config section: '{key}'")
            sys.exit(1)

    # --------------------------------------------------
    # CUDA device selection
    # --------------------------------------------------
    runtime_cfg = cfg.get("runtime", {})
    if runtime_cfg.get("device") == "cuda":
        gpu_id = runtime_cfg.get("gpu_id", 0)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # --------------------------------------------------
    # Logging
    # --------------------------------------------------
    setup_logging(cfg["logging"])
    logger = logging.getLogger("saree_vton.cli")

    logger.info("🚀 Starting Saree VTON CLI inference")

    # --------------------------------------------------
    # Load images
    # --------------------------------------------------
    try:
        person_rgb = load_image(args.person)
        saree_rgb = load_image(args.saree)
    except Exception as e:
        logger.error(f"Image loading failed: {e}")
        sys.exit(1)

    logger.info(f"Person image shape: {person_rgb.shape}")
    logger.info(f"Saree image shape:  {saree_rgb.shape}")

    # --------------------------------------------------
    # Initialize models (ONCE)
    # --------------------------------------------------
    logger.info("Initializing pipeline components")

    pose_extractor = PoseExtractor(cfg["pose"])
    segmenter = GarmentSegmenter(cfg["segmentation"])
    diffusion = DiffusionPipeline(cfg)

    orchestrator = SareeVTONOrchestrator(
        cfg=cfg,
        pose_extractor=pose_extractor,
        segmenter=segmenter,
        diffusion=diffusion
    )

    # --------------------------------------------------
    # Run pipeline (SAFE MODE)
    # --------------------------------------------------
    try:
        with torch.inference_mode():
            result_rgb = orchestrator.run(
                person_rgb=person_rgb,
                saree_rgb=saree_rgb,
                prompt_override=args.prompt,
                negative_prompt_override=args.neg_prompt
            )
    except Exception:
        logger.exception("❌ Saree VTON inference failed")
        sys.exit(1)

    # --------------------------------------------------
    # Save output
    # --------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    if not cv2.imwrite(str(out_path), result_bgr):
        logger.error(f"Failed to write output image: {out_path}")
        sys.exit(1)

    logger.info(f"✅ Output saved to {out_path}")


if __name__ == "__main__":
    main()
