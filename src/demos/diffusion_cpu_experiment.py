from diffusers import StableDiffusionPipeline
import torch

device = torch.device("cpu")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",  # 모델은 취향껏
    torch_dtype=torch.float32,
    safety_checker=None,               # 편의상 끔 (원하면 유지)
)

pipe = pipe.to(device)

prompt = "a small red car on the road, high quality"

with torch.inference_mode():
    image = pipe(
        prompt,
        num_inference_steps=25,
        guidance_scale=7.5,
    ).images[0]

image.save("sd_xpu_test.png")

