"""Run the tiny model through the original PyTorch code (Hugging Face Diffusers) in float32 and save the numbers to match."""
import json

import numpy as np
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_wan_lora_to_diffusers as translate
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer, UMT5EncoderModel

from common import TINY, WORK

f32 = {"torch_dtype": torch.float32}
torch.manual_seed(1)
vae = AutoencoderKLWan.from_pretrained(TINY / "vae", **f32)
high = WanTransformer3DModel.from_pretrained(TINY / "transformer", **f32)
low = WanTransformer3DModel.from_pretrained(TINY / "transformer_2", **f32)
out = {}
with torch.no_grad():
    for name, (h, w) in {"wide": (128, 192), "tall": (320, 192)}.items():
        video, z = torch.rand(1, 3, 9, h, w) * 2 - 1, torch.randn(1, 16, 3, h // 8, w // 8)
        out |= {f"{name}_video": video, f"{name}_z": z, f"{name}_encoded": vae.encode(video).latent_dist.mode(), f"{name}_decoded": vae.decode(z).sample}
    x, text = torch.randn(1, 36, 3, 16, 24), torch.randn(1, 512, 32)
    long_x = torch.randn(1, 36, 5, 28, 48, generator=torch.Generator().manual_seed(2))
    out |= {"x": x, "long_x": long_x, "text": text}
    out |= {f"{name}_velocity": high(hidden_states=out[name], timestep=torch.tensor([937]), encoder_hidden_states=text, return_dict=False)[0] for name in ("x", "long_x")}

# The whole image-to-video pipeline: both experts, 4 plain Euler steps (first-order UniPC with no corrector).
scheduler = json.loads((TINY / "scheduler/scheduler_config.json").read_text()) | {"solver_order": 1, "disable_corrector": list(range(50))}
pipe = WanImageToVideoPipeline(tokenizer=AutoTokenizer.from_pretrained(TINY / "tokenizer"), text_encoder=UMT5EncoderModel.from_pretrained(TINY / "text_encoder", **f32),
                               vae=vae, scheduler=UniPCMultistepScheduler.from_config(scheduler), transformer=high, transformer_2=low, boundary_ratio=0.9)
noise = torch.randn(1, 16, 3, 16, 24)
call = dict(image=Image.open(WORK / "start.png"), prompt="a cat walks on the grass", negative_prompt="", height=128, width=192, num_frames=9, num_inference_steps=4)
out["noise"] = noise
out["latents"] = pipe(guidance_scale=1.0, latents=noise.clone(), output_type="latent", **call).frames
out["latents_guided"] = pipe(guidance_scale=3.5, guidance_scale_2=3.5, latents=noise.clone(), output_type="latent", **call).frames
out["frames"] = pipe(guidance_scale=1.0, latents=noise.clone(), output_type="np", **call).frames

# Once more with a LoRA added to each expert's weights. Diffusers translates the layer names.
for expert, file in ((high, "high"), (low, "low")):
    lora = translate(load_file(WORK / f"lora/{file}.safetensors"))
    for name in {key.split(".lora_")[0] for key in lora}:
        layer = expert.get_submodule(name.removeprefix("transformer."))
        layer.weight.data += lora[f"{name}.lora_B.weight"] @ lora[f"{name}.lora_A.weight"]
        layer.bias.data += lora[f"{name}.lora_B.bias"]
out["latents_lora"] = pipe(guidance_scale=1.0, latents=noise.clone(), output_type="latent", **call).frames
np.savez(WORK / "reference.npz", **out)
print("PyTorch reference saved")
