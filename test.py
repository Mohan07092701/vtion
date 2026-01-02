# from sam2.build_sam import build_sam2
# from sam2.sam2_image_predictor import SAM2ImagePredictor
# import torch

# model = build_sam2(
#     "models/sam2/sam2_hiera_l.yaml",
#     "models/sam2/sam2_hiera_large.pt",
#     device="cuda"
# )

# predictor = SAM2ImagePredictor(model)
# print("SAM2 loaded successfully")

# import torch
# print(torch.cuda.is_available(), torch.cuda.get_device_name(0))

# from diffusers import AutoencoderKL
# import torch

# vae = AutoencoderKL.from_pretrained(
#     "madebyollin/sdxl-vae-fp16-fix",
#     torch_dtype=torch.float16
# ).to("cuda")


# from diffusers import ControlNetModel
# import torch

# controlnet = ControlNetModel.from_pretrained(
#     "thibaud/controlnet-openpose-sdxl-1.0",
#     torch_dtype=torch.float16
# ).to("cuda")


# from diffusers import AutoencoderKL
# import torch

# vae = AutoencoderKL.from_pretrained(
#     "madebyollin/sdxl-vae-fp16-fix",
#     torch_dtype=torch.float16
# ).to("cuda")
# import torch
# from PIL import Image
# from diffusers import (
#     StableDiffusionXLControlNetImg2ImgPipeline,
#     ControlNetModel,
#     AutoencoderKL
# )

# # -----------------------------
# # Paths
# # -----------------------------
# SDXL_PATH = "/workspace_local/stable-vton-diffusion/models/diffusion/sdxl"
# DEVICE = "cuda"

# # -----------------------------
# # Load ControlNet (SDXL OpenPose)
# # -----------------------------
# controlnet = ControlNetModel.from_pretrained(
#     "thibaud/controlnet-openpose-sdxl-1.0",
#     torch_dtype=torch.float16
# ).to(DEVICE)

# # -----------------------------
# # Load FIXED SDXL VAE
# # -----------------------------
# vae = AutoencoderKL.from_pretrained(
#     "madebyollin/sdxl-vae-fp16-fix",
#     torch_dtype=torch.float16
# ).to(DEVICE)

# # -----------------------------
# # Create PIPELINE  (THIS WAS MISSING)
# # -----------------------------
# pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
#     SDXL_PATH,
#     controlnet=controlnet,
#     vae=vae,
#     torch_dtype=torch.float16,
# ).to(DEVICE)

# pipe.enable_xformers_memory_efficient_attention()

# # -----------------------------
# # Load images
# # -----------------------------
# init_img = Image.open("model.png").convert("RGB").resize((1024, 1024))
# pose_img = init_img.copy()


# # -----------------------------
# # Run inference
# # -----------------------------
# out = pipe(
#     prompt="a realistic photo of a woman wearing a saree",
#     negative_prompt="distorted, deformed, extra limbs",
#     image=init_img,
#     control_image=pose_img,
#     strength=0.3,
#     guidance_scale=5.5,
#     controlnet_conditioning_scale=1.0,
#     num_inference_steps=30,
# )

# # -----------------------------
# # Save output
# # -----------------------------
# out.images[0].save("test.png")
# print("Saved test.png")


# import torch
# if torch.cuda.is_available():
#     torch.cuda.empty_cache()
#     torch.cuda.ipc_collect()
#     print("✅ CUDA cache cleared")
# else:
#     print("⚠️ CUDA not available")


from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image
import torch

pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "models/diffusion/sdxl",
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")

img = Image.open("test.png").convert("RGB").resize((1024, 1024))

out = pipe(
    prompt="a woman wearing a red saree, studio lighting",
    image=img,
    strength=0.6,
    num_inference_steps=30,
    guidance_scale=7.0,
).images[0]

out.save("sanity_output.png")
print("Saved sanity_output.png")
