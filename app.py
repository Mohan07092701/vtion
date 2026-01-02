"""
Saree VTON Application (PRODUCTION – SDXL SAFE v1.2)
===================================================
Gradio entrypoint for full-body saree try-on.
"""

import yaml
import logging
import gradio as gr
import torch
import numpy as np
import cv2

from src.utils.logging_utils import setup_logging
from src.utils.image_io import load_image
from src.pose.pose_extractor import PoseExtractor
from src.segmentation.sam2_segmenter import GarmentSegmenter
from src.diffusion.diffusion_pipeline import DiffusionPipeline
from orchestrator import SareeVTONOrchestrator

# ------------------------------------------------------------------
# 1. Torch global config (SDXL SAFE)
# ------------------------------------------------------------------
torch.set_grad_enabled(False)

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ------------------------------------------------------------------
# 2. Load config + logging
# ------------------------------------------------------------------
CONFIG_PATH = "config.yaml"
with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

setup_logging(CFG["logging"])
logger = logging.getLogger("saree_vton.app")

# ------------------------------------------------------------------
# 3. Model Registry (LOAD ONCE)
# ------------------------------------------------------------------
class ModelRegistry:
    def __init__(self, cfg):
        logger.info("🚀 Loading Saree VTON Engine")

        self.pose_extractor = PoseExtractor(cfg["pose"])
        self.segmenter = GarmentSegmenter(cfg["segmentation"])
        self.diffusion = DiffusionPipeline(cfg)

        self.orchestrator = SareeVTONOrchestrator(
            cfg=cfg,
            pose_extractor=self.pose_extractor,
            segmenter=self.segmenter,
            diffusion=self.diffusion
        )

REGISTRY = ModelRegistry(CFG)

# ------------------------------------------------------------------
# 4. Inference Logic
# ------------------------------------------------------------------
def run_tryon(
    person_image,
    saree_image,
    prompt_override,
    negative_prompt_override
):
    if person_image is None or saree_image is None:
        return None, "⚠️ Please upload both images."

    try:
        # --------------------------------------------------
        # HARD NORMALIZATION (Gradio-safe)
        # --------------------------------------------------
        person_rgb = load_image(np.ascontiguousarray(person_image))
        saree_rgb = load_image(np.ascontiguousarray(saree_image))

        # Early resolution guard (pre-resize)
        max_dim = max(person_rgb.shape[:2])
        if max_dim > 3000:
            scale = 3000 / max_dim
            person_rgb = cv2.resize(
                person_rgb,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )

        # --------------------------------------------------
        # Determinism (config-aligned)
        # --------------------------------------------------
        seed = CFG["runtime"].get("seed", None)
        if seed is None:
            seed = np.random.randint(0, 2**31 - 1)

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        logger.info(f"🎯 Inference seed: {seed}")

        # --------------------------------------------------
        # Run pipeline
        # --------------------------------------------------
        with torch.inference_mode():
            output = REGISTRY.orchestrator.run(
                person_rgb=person_rgb,
                saree_rgb=saree_rgb,
                prompt_override=prompt_override,
                negative_prompt_override=negative_prompt_override
            )

        return output, "✅ Saree draped successfully!"

    except Exception as e:
        logger.exception("❌ Pipeline failure")

        # Only clear cache on failure
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return None, f"❌ Error: {str(e)}"


# ------------------------------------------------------------------
# 5. Gradio UI
# ------------------------------------------------------------------
def create_ui():
    with gr.Blocks(
        title="Saree VTON Pro",
        theme=gr.themes.Soft(),
        analytics_enabled=False
    ) as demo:

        gr.Markdown("## 🥻 Saree Virtual Try-On (Full Body, SDXL-Safe)")

        with gr.Row():
            with gr.Column():
                person_input = gr.Image(
                    label="Full-Body Person Photo",
                    type="numpy"
                )
                saree_input = gr.Image(
                    label="Flat Saree Image",
                    type="numpy"
                )

                with gr.Accordion("SDXL Prompting", open=False):
                    prompt = gr.Textbox(
                        value=CFG["prompts"]["positive"],
                        label="Positive Prompt"
                    )
                    neg_prompt = gr.Textbox(
                        value=CFG["prompts"]["negative"],
                        label="Negative Prompt"
                    )

                run_btn = gr.Button("✨ Generate Saree", variant="primary")

            with gr.Column():
                output_image = gr.Image(
                    label="Result",
                    interactive=False
                )
                status_box = gr.Textbox(
                    label="Status",
                    interactive=False
                )

        run_btn.click(
            fn=run_tryon,
            inputs=[person_input, saree_input, prompt, neg_prompt],
            outputs=[output_image, status_box],
            concurrency_limit=1
        )

    return demo


if __name__ == "__main__":
    create_ui().queue().launch(
        server_name="0.0.0.0",
        share=True,
        max_threads=1
    )

