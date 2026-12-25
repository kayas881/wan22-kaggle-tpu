# Wan 2.2 on Kaggle's free TPU

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/kayas881/wan22-kaggle-tpu/blob/main/wan22-tpu-video.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kayas881/wan22-kaggle-tpu/blob/main/wan22-colab-one-chip.ipynb)

A notebook that turns one picture and a list of shots into a video, using both of Wan 2.2's 14B image-to-video models in full bf16 precision. The models are split across the eight chips of the TPU v5e-8 that Kaggle offers for free. Each shot is 5 seconds long and starts from the last frame of the one before, so the list of shots sets the length. Sizes go up to 1080p. A [second notebook](#on-colab-with-one-chip) does the same at up to 720p on the single chip that Colab offers.

> [!IMPORTANT]
> **Neither notebook has run on a real TPU yet (25 December 2026).** The memory figures come from Google's own TPU compiler, and on simulated chips a tiny version of the model gives the same numbers as the original PyTorch code. Speed, picture quality and the large downloads still need a real run. If you do one, please [open an issue](https://github.com/kayas881/wan22-kaggle-tpu/issues/new) with what the renderer printed, whether it worked or not.

## Make a video

1. Open the notebook in Kaggle with the badge above. Under Settings, set Accelerator to **TPU v5e-8** and Internet to **On**. Kaggle [asks for identity verification](https://www.kaggle.com/discussions/product-announcements/670573) before it gives anyone a TPU, and there can be a queue.
2. Edit the first cell: your picture, and one line of text for every 5 seconds of video.
3. Run All.

The first run downloads about 70 GB of weights and compiles the models for the chips. After that they stay loaded, and `generate(...)` makes further videos without either step. Kaggle allows [up to 20 TPU hours a week and 9 hours at a time](https://gabrubuilds.com/guides/kaggle-free-tpu/).

## On Colab, with one chip

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kayas881/wan22-kaggle-tpu/blob/main/wan22-colab-one-chip.ipynb)

Kaggle's TPU can have a long queue. Colab's free tier sometimes has a TPU v5e too, but just one chip of it, which is too small for either 14B model. So this notebook keeps their layers in ordinary RAM, in 8-bit form, and sends them through the chip one at a time. It uses [LightX2V's weights](https://huggingface.co/lightx2v/Wan2.2-Distill-Models), which have the 4-step training built in, and a renderer of its own instead of MaxDiffusion.

1. Open it with the badge. Under Runtime > Change runtime type, pick **v5e-1 TPU**.
2. Edit the first code cell: your picture, and one line of text for every 5 seconds of video.
3. Run all, and keep the tab open.

| One shot of 5 seconds | Busiest moment on the chip | Rough time |
|---|---|---|
| 512p | about 8 of 15.75 GiB | 2 to 4 minutes |
| 720p | about 11 of 15.75 GiB | 6 to 11 minutes |

The memory comes from compiling every part at full size with Google's TPU compiler. The times are estimates from [published speeds](RESEARCH.md#what-speed-to-expect) of a model the same size. The first run also downloads about 42 GB and compiles for several minutes. With the tiny test model, 99.5% of the values in the finished frames are the same as PyTorch's and none is off by more than one level out of 255.

The rest of this page is about the Kaggle notebook.

## What fits on Kaggle

Each chip has 15.75 GiB to use. This is what the busiest moment needs:

| One shot | Memory per chip | Fits |
|---|---|---|
| 512p, 5 seconds | 10.6 GiB | yes |
| 720p, 5 seconds | 14.5 GiB | yes |
| 720p, 5 seconds, with Wan's own 40 steps and guidance | 14.4 GiB | yes |
| 720p, 10 seconds in one take | 12.0 GiB | yes |
| 1080p, 5 seconds | 12.9 GiB | yes |
| 1080p, 5 seconds, with 40 steps and guidance | 17.1 GiB | no |

Where it doesn't say otherwise, a shot takes 4 steps with a speed LoRA. Portrait video needs about the same: 11.0 GiB at 512p, 14.1 at 720p and 12.7 at 1080p. More shots don't need more memory, only more time. Google's TPU compiler reports these figures without needing a TPU, and [RESEARCH.md](RESEARCH.md#making-it-fit) shows how they come about.

## Why the TPU instead of the two T4s

| | T4 x2 | TPU v5e-8 |
|---|---|---|
| Memory | 2 × 16 GB | 8 × 16 GB |
| Peak 16-bit speed | [2 × 65 TFLOPS](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf) | [8 × 197 TFLOPS](https://docs.cloud.google.com/tpu/docs/v5e) |
| Ready-made video tools | ComfyUI, GGUF models | MaxDiffusion |

One of Wan 2.2's two 14B models is 27 GiB, so it only fits on a T4 heavily compressed. It doesn't fit on one TPU chip either, but it can be cut into eight. ComfyUI [doesn't support TPUs](https://mintlify.com/Comfy-Org/ComfyUI/configuration/hardware-support), so the notebook builds on Google's [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion), which is made for them.

## What the research turned up

The details, sources and test results are in **[RESEARCH.md](RESEARCH.md)**. In short, MaxDiffusion as it stands today runs Wan 2.2, but four things cost quality in this setup, and the notebook corrects all four:

- **Part of the speed LoRA goes missing.** Merging it into bf16 weights rounds small changes away. On Wan 2.2's smaller 5B model about half was lost ([#513](https://github.com/AI-Hypercomputer/maxdiffusion/pull/513)).
- **The default sampler doesn't match the 4-step LoRA**, which was made for plain Euler steps.
- **The VAE's attention layers do nothing**, because two of their axes are swapped ([#514](https://github.com/AI-Hypercomputer/maxdiffusion/pull/514)). The VAE is the part that turns pictures into the model's own format and back.
- **The VAE is rounded to bf16**, although the settings ask for float32: its weights when they are loaded ([#517](https://github.com/AI-Hypercomputer/maxdiffusion/pull/517)), and every number a TPU multiplies.

The three with numbers were found and fixed first by [boshjerns](https://github.com/boshjerns), whose pull requests are still open. Three more changes give 1080p enough room.

## Run the checks

These cover the Kaggle notebook.

Nothing here needs a TPU. It takes Linux on x86-64, about 8 GB of RAM and 25 GB of disk, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/kayas881/wan22-kaggle-tpu && cd wan22-kaggle-tpu
git clone https://github.com/AI-Hypercomputer/maxdiffusion && git -C maxdiffusion checkout be8f92e9757fc6b084801bf32dedd594ed884abb
uv venv --python 3.12 --seed && source .venv/bin/activate
grep -vE '^(--extra-index-url|nvidia-cuda|tensorflow-datasets|pylint|pyink|ruff)' maxdiffusion/dependencies/requirements/generated_requirements/requirements.txt > req.txt
uv pip install --resolution=lowest -r req.txt
uv pip install jax==0.11.1 libtpu==0.0.46.3 huggingface-hub==0.36.2 transformers==4.57.6 diffusers==0.39.0 nbclient ipykernel
export PYTHONPATH=$PWD/maxdiffusion/src

python verify/tiny_model.py && python verify/pytorch_reference.py
python verify/compare.py                                    # against PyTorch, 5 minutes
python verify/run_notebook.py                               # the notebook from top to bottom, 5 minutes
python verify/memory.py denoise 1280 720 81 plain ulysses   # memory per chip for one case, 2 minutes
```

`rm results/memory.jsonl && python verify/memory.py` measures every case again, which takes about an hour and a half on two CPU cores.

## Credits

- [Wan 2.2](https://github.com/Wan-Video/Wan2.2) by the Wan team at Alibaba: the models.
- [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion) by Google: the TPU code this runs on. The notebook adapts parts of it (Apache-2.0).
- [boshjerns](https://github.com/boshjerns): the LoRA merge fix, adapted from [#513](https://github.com/AI-Hypercomputer/maxdiffusion/pull/513), and measurements on real TPUs.
- [LightX2V](https://huggingface.co/lightx2v/Wan2.2-Distill-Loras): the 4-step LoRA, and the 8-bit weights the Colab notebook uses. [ai-toolkit](https://huggingface.co/ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16): the bf16 weights.

The research, code and tests were done with Claude. Licensed under [Apache-2.0](LICENSE). The model weights have their own licences.
