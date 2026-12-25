"""Write a tiny random-weight Wan 2.2 image-to-video model in the same folder layout as the real one, plus matching LoRAs.

The weights mean nothing. They let the whole pipeline run in seconds and be compared number for number with PyTorch.
"""
import json
import shutil

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel

from common import TINY, WORK

LAYERS, WIDTH, FFN, TEXT = 2, 128, 256, 32


def save_in_shards(model, folder, n=2):
    folder.mkdir(parents=True)
    model.save_config(folder)
    weights = {k: v.contiguous().to(torch.bfloat16) for k, v in model.state_dict().items()}
    names, where = sorted(weights), {}
    for i in range(n):
        shard = f"diffusion_pytorch_model-{i + 1:05d}-of-{n:05d}.safetensors"
        save_file({k: weights[k] for k in names[i::n]}, folder / shard, metadata={"format": "pt"})
        where.update({k: shard for k in names[i::n]})
    size = sum(v.numel() * v.element_size() for v in weights.values())
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": where}))


def lora(change):
    """A rank-4 LoRA with Wan's own layer names. `change` is how far it moves a typical weight, as a fraction of that weight."""
    sizes = {**{f"{a}_attn.{x}": (WIDTH, WIDTH) for a in ("self", "cross") for x in "qkvo"}, "ffn.0": (WIDTH, FFN), "ffn.2": (FFN, WIDTH)}
    out = {}
    for layer in range(LAYERS):
        for name, (i, o) in sizes.items():
            key, step = f"diffusion_model.blocks.{layer}.{name}", change * (3 * i) ** -0.5  # PyTorch starts these weights at a size of (3 i)^-0.5
            out[f"{key}.lora_down.weight"] = torch.randn(4, i) * step**0.5
            out[f"{key}.lora_up.weight"] = torch.randn(o, 4) * step**0.5
            out[f"{key}.alpha"] = torch.tensor(2.0)  # scales the LoRA by alpha / rank = 1/2
            out[f"{key}.diff_b"] = torch.randn(o) * step
    return out


if __name__ == "__main__":
    shutil.rmtree(WORK, ignore_errors=True)
    TINY.mkdir(parents=True)
    torch.manual_seed(0)
    for expert in ("transformer", "transformer_2"):
        save_in_shards(WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=8, attention_head_dim=16, in_channels=36, out_channels=16,
                                             text_dim=TEXT, freq_dim=32, ffn_dim=FFN, num_layers=LAYERS, cross_attn_norm=True,
                                             qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024), TINY / expert)
    AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, temperal_downsample=[False, True, True]).save_pretrained(TINY / "vae")
    words = Tokenizer(models.WordLevel(unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.train_from_iterator(["a cat walks on the grass and looks at the camera"], trainers.WordLevelTrainer(special_tokens=["<pad>", "</s>", "<unk>"]))
    PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>", eos_token="</s>", unk_token="<unk>").save_pretrained(TINY / "tokenizer")
    UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=TEXT, d_kv=8, d_ff=64, num_layers=1, num_heads=4)).save_pretrained(TINY / "text_encoder")
    UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0).save_pretrained(TINY / "scheduler")
    (WORK / "lora").mkdir()
    save_file(lora(0.03), WORK / "lora/high.safetensors")
    save_file(lora(0.03), WORK / "lora/low.safetensors")
    save_file(lora(0.001), WORK / "lora/faint.safetensors")  # smaller than a bf16 rounding step, as most of a real one is
    x, y = torch.meshgrid(torch.linspace(0, 255, 192), torch.linspace(0, 255, 128), indexing="xy")
    Image.fromarray(torch.stack([x, y, 0 * x + 128], -1).to(torch.uint8).numpy()).save(WORK / "start.png")
    print("tiny model written to", WORK)
