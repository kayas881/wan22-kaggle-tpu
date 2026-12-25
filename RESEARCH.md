# Research notes: long and full-HD video on a TPU v5e-8

Kaggle's free tier offers two T4 GPUs with 16 GB each, or a TPU v5e-8 with 128 GB in total. GPUs are the usual choice for video, but two T4s are small for today's larger video models. **Can the TPU's memory make longer or larger videos than the T4s?**

**The answer so far: yes on memory, probably on speed, unknown on looks.** Both of Wan 2.2's 14B image-to-video models fit in full bf16 precision, with room for 5 seconds of 1080p or 10 seconds of 720p in one take. Chaining shots makes a video as long as you like. None of this has run on a real TPU yet, and there is [a list of what that leaves open](#what-hasnt-been-tested).

Contents: [the hardware](#128-gb-is-eight-times-16-gb) · [the model](#choosing-the-model) · [memory](#making-it-fit) · [quality](#four-things-that-cost-quality) · [long videos](#long-videos) · [checks](#how-it-was-checked) · [not tested](#what-hasnt-been-tested) · [speed](#what-speed-to-expect) · [sources](#sources)

## 128 GB is eight times 16 GB

A v5e-8 is eight chips with 16 GiB each, of which [a program can use 15.75](https://gabrubuilds.com/guides/kaggle-free-tpu/). A chip has no direct use of its neighbour's memory, so anything large has to be cut into eight parts: the weights, the video being made, and the work of turning it into pixels.

ComfyUI, the usual tool on Kaggle's GPUs, [doesn't support TPUs](https://mintlify.com/Comfy-Org/ComfyUI/configuration/hardware-support), apart from [an unofficial fork](https://github.com/radna0/ComfyUI-XLA) from 2024. Google's [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion), written in JAX, is made for them and knows how to split a model this way. Everything below is about its commit `be8f92e` of 23 December 2026, the newest at the time of writing.

## Choosing the model

MaxDiffusion has these video models:

| Model | Starts from text | Starts from a picture |
|---|---|---|
| LTX-Video | yes | yes |
| Wan 2.1 14B | yes | yes |
| **Wan 2.2 A14B** | yes | **yes** |
| LTX-2 and LTX-2.3 | yes | no |

A long video needs a model that starts from a picture, because each shot carries on from the last frame of the one before. Wan 2.2 I2V-A14B is the newest here that does. It is really two 14B models: one makes the early, noisy steps and the other finishes the picture.

LTX-2.3 would be the next one to try, since it makes longer shots and sound. Its denoiser compiles for this chip layout with plenty of room: 4.4 GiB of weights per chip, plus 2.4 GiB to work on a 20-second 720p shot or 2.8 GiB for 10 seconds of 1080p. That is with the attention tiles MaxDiffusion uses for Wan. Its own setting for LTX-2.3 has larger ones, which overflow a v5e's fast memory. Only the denoiser was compiled, though, and MaxDiffusion can't start it from a picture yet. One user reports it [working on four v6e chips but crashing on TPU v7 machines](https://github.com/AI-Hypercomputer/maxdiffusion/issues/423).

## Making it fit

What stays on every chip the whole time:

| | GiB per chip |
|---|---|
| An eighth of each 14B model, in bf16 | 2 × 3.39 |
| The VAE, which turns pictures into the model's own format and back, whole and in float32 | 0.46 |
| **Together** | **7.24** |

About 8.5 GiB are left for the work itself. Each figure below adds up what is loaded, the compiled code and what that step needs on top, in GiB per chip:

| Shot | Denoise | Encode picture | Decode video | Peak | Fits in 15.75 |
|---|---|---|---|---|---|
| 512p, 5 s | 8.8 | 9.5 | 10.6 | **10.6** | yes |
| 720p, 5 s | 9.9 | 12.1 | 14.5 | **14.5** | yes |
| 720p, 5 s, 40 guided steps | 12.2 | 12.1 | 14.4 | **14.4** | yes |
| 720p, 10 s in one take | 12.0 | 5.6 | 7.4 | **12.0** | yes |
| 1080p, 5 s | 12.9 | 10.9 | 9.2 | **12.9** | yes |
| 1080p, 5 s, 40 guided steps | 17.1 | 10.9 | 9.2 | **17.1** | no |
| 512p portrait, 5 s | 8.9 | 9.8 | 11.0 | **11.0** | yes |
| 720p portrait, 5 s | 10.0 | 12.2 | 14.1 | **14.1** | yes |
| 1080p portrait, 5 s | 12.7 | 9.6 | 8.4 | **12.7** | yes |

The numbers come from compiling the real, full-size programs with Google's TPU compiler for a 2x4 v5e slice and reading its memory report ([`verify/memory.py`](verify/memory.py), raw figures in [`results/memory.jsonl`](results/memory.jsonl)). They are not from a run on Kaggle.

720p is closest to the limit, while it decodes. If a chip runs out of memory there after all, the renderer tries again with both 14B models moved to ordinary RAM.

Three changes make 1080p possible:

1. **Ulysses attention instead of the default, "flash".** Both split the video across the chips, but Ulysses needs less room to work in. With flash, denoising at 1080p would take 18.1 GiB, more than there is.

   | Denoising 5 seconds of video, working memory per chip | Flash | Ulysses |
   |---|---|---|
   | 720p, 4 steps | 4.26 GiB | 2.12 GiB |
   | 720p, 40 steps with guidance | 9.49 GiB | 4.42 GiB |
   | 1080p, 4 steps | 10.2 GiB | 5.04 GiB |

2. **The start picture is encoded in slices.** MaxDiffusion builds a whole video of the picture followed by 80 blank frames on every chip, which is about 2 GiB each at 1080p. The notebook builds it in ordinary RAM and gives each chip its own eighth. The result is identical.
3. **The 14B models step aside.** At 1080p, encoding next to both of them would take 17.7 GiB and decoding 16.0. They are idle at those moments, so their weights wait in ordinary RAM and come back afterwards. The renderer does the same for 10-second takes at 720p.

Wan's own 40 steps with guidance don't fit at 1080p. Guidance runs every step twice, with and without your text, and that needs 9.16 GiB of working memory where 8.5 are free.

## Four things that cost quality

MaxDiffusion runs Wan 2.2 as it is, but four details make the result worse than the same model in PyTorch. The notebook corrects all of them. Numbers 1, 3 and 4 were found first by [boshjerns](https://github.com/boshjerns), who proposed fixes in October 2026. Those pull requests are still open.

### 1. Part of the speed LoRA is rounded away

The 4-step LoRA moves most weights by very little, often by less than the gap between two neighbouring bf16 numbers. MaxDiffusion adds it to weights that are already in bf16 and rounds to the nearest number, so a small move usually ends where it started.

[Pull request #513](https://github.com/AI-Hypercomputer/maxdiffusion/pull/513) measured this with a similar 4-step LoRA on Wan 2.2's smaller 5B model. Between 42% and 73% of the LoRA's change to the layers' weight matrices survived. On a real TPU v5e, compared with the same clip from a GPU:

| | Merged as MaxDiffusion does | With the fix | GPU |
|---|---|---|---|
| Likeness to the GPU's middle frame (SSIM, 1 is identical) | 0.56 | 0.87 | |
| Amount of motion | 1.75 | 3.37 | 3.34 |

The fix is to round up or down at random, in proportion to the remainder. Single weights are then off by up to one step, but on average the whole change survives. The notebook does the same, and the effect shows up on the tiny test model too: MaxDiffusion's own merge kept 48% of a faint LoRA, the corrected one 99.9%. How much of the 14B models' LoRA the old way loses hasn't been measured.

### 2. The default sampler doesn't match the LoRA

The LoRA was trained so that four plain Euler steps give a finished video, and [LightX2V's own code](https://github.com/ModelTC/LightX2V/blob/964dc121b53072e801bcfeaa6a99576184ee271e/lightx2v/models/schedulers/wan/step_distill/scheduler.py) takes exactly those. MaxDiffusion uses UniPC, which bends each step with what it learned from the one before. That helps over 40 steps, but over 4 it leads somewhere else: in a small test problem it ended 4% away from Euler. First-order UniPC with its corrector off is the same as Euler, so the notebook uses that for `FAST = True` and Wan's own settings for 40 steps.

### 3. The VAE's attention layers do nothing

The VAE's encoder and decoder each have an attention layer that lets every part of the picture look at every other part. JAX's attention function reads its input as (batch, positions, heads, channels). MaxDiffusion hands it (batch, 1, positions, channels), so each position is treated as a separate head that only sees itself ([`autoencoder_kl_wan.py`, line 599](https://github.com/AI-Hypercomputer/maxdiffusion/blob/be8f92e9757fc6b084801bf32dedd594ed884abb/src/maxdiffusion/models/wan/autoencoder_kl_wan.py#L599)).

[Pull request #514](https://github.com/AI-Hypercomputer/maxdiffusion/pull/514) reported it first and measured it on the real weights. The encoder is 0.8% off without the fix and exact with it. In a whole Wan 2.2 clip made on a TPU v6e, correcting the decoder brought the picture only a little closer to a GPU's, from 25.65 to 25.96 dB. A chained video sends every shot through the encoder again, though, so it is worth getting right.

The notebook's version works through the picture one line at a time, which keeps it small at 1080p.

### 4. The VAE is rounded

The settings ask for a float32 VAE, but the loading code [rounds its weights to the 14B models' bf16](https://github.com/AI-Hypercomputer/maxdiffusion/blob/be8f92e9757fc6b084801bf32dedd594ed884abb/src/maxdiffusion/pipelines/wan/wan_pipeline.py#L648). [Pull request #517](https://github.com/AI-Hypercomputer/maxdiffusion/pull/517) leaves them in float32, which costs 0.2 GiB per chip.

On a TPU that alone changes nothing, because [a TPU rounds float32 numbers to bf16 before it multiplies them](https://docs.pytorch.org/xla/master/tutorials/precision_tutorial.html), unless a program asks for more. With that rounding imitated on a CPU, the tiny model's VAE was 1.1% off when encoding and 1.5% when decoding, with either kind of weights. In JAX's "high" precision, which multiplies in three passes, it was 0.002% and 0.003% off. The notebook asks for that around the VAE. It roughly doubles the VAE's working memory, so decoding 1080p, which has no room for it, stays at the default.

High precision can't simply be switched on everywhere: the TPU's attention kernel doesn't compile with it.

## Long videos

- **Chaining.** Each shot starts from the last frame of the one before. Its first frame repeats that frame, so it is dropped when the shots are joined.
- **Colour drift.** Every pass through the model can shift the colours a little, and in a chain the shifts add up. A new shot's first frame should look exactly like the last frame before it, so the notebook measures the difference in each colour channel and takes it out of the whole shot. With colours shifted on purpose by 10 levels out of 255 on average, the correction left less than 0.1.
- **Loops.** A shot can be given a picture to end on (`end_image`). Ending on the picture that started the video makes it loop.
- **One long take.** 161 frames, 10 seconds, fit at 720p. Wan 2.2 was made for 81, so the motion may repeat or run backwards.

## How it was checked

There was no TPU to test on, so the checks came at it from three sides.

**Memory:** the TPU compiler's own report, as above.

**Numbers:** a tiny model with random weights, in the same file layout as the real one, went through both Hugging Face Diffusers (PyTorch, float32) and the notebook's code on eight simulated chips. The figures are relative errors, the size of the difference divided by the size of the correct result ([`verify/compare.py`](verify/compare.py)).

| Compared with PyTorch, unless it says otherwise | Error |
|---|---|
| VAE as MaxDiffusion ships it, encoding / decoding | 51% / 81% |
| VAE with the attention layer corrected | 0.8% / 1.2% |
| VAE with that and float32 weights | 0.0002% / 0.0002% |
| The same, multiplied the way a TPU does by default | 1.1% / 1.5% |
| The same, in high precision, as in the notebook | 0.002% / 0.003% |
| Start picture encoded in slices, against MaxDiffusion's own way | 0 |
| One pass of the 14B models' code in bf16 | 0.5% |
| The same, with self-attention in the kernel made for TPUs | 0.5% |
| Four steps of MaxDiffusion's default sampler, against plain Euler | 4.2% |
| Four steps of the notebook's sampler, against plain Euler | 0.00001% |
| Whole pipeline in float32: plain / with guidance / with a LoRA | 0.00002% / 0.00006% / 0.00002% |
| Whole pipeline in bf16, as it runs on the TPU | 0.4% / 0.6% / 0.4% |
| Decoding with both models moved out of the way, against leaving them there | 0 |

In float32 the finished frames are the same as PyTorch's, apart from a few values that differ by one level out of 255. In bf16, 88% of the values are the same and none is off by more than two levels.

Random weights exaggerate the first row. On the real weights the encoder as shipped is 0.8% off, as described above.

**The notebook itself:** [`verify/run_notebook.py`](verify/run_notebook.py) runs every cell from top to bottom, with the tiny model and simulated chips. It really installs MaxDiffusion, renders four chained shots and joins them, then tries portrait video, an end picture, carrying on from a finished video, a size that has to be refused, and switching to 40 steps.

**A mistake these checks missed at first.** The first version of the notebook installed libtpu 0.0.42.1, which can't read the attention kernel that JAX 0.11.1 builds. On a real TPU it would have stopped at the first denoising step. The memory test didn't notice, because without a TPU MaxDiffusion swaps that kernel for a stand-in. Now the notebook installs the matching 0.0.46.3, the memory test compiles the real kernel, and the renderer tries the kernel before the big download. If your copy prints `libtpu 0.0.42.1` after installing, open the notebook again from the badge.

## What hasn't been tested

- **Anything on a real TPU:** speed, picture quality, and whether Kaggle's machine has the RAM and disk space the notebook expects. The set-up itself has a precedent: [kaggle-tpu-lab](https://github.com/Kitkitkittt/kaggle-tpu-lab) runs a language model with 55 GB of weights on the same free TPU, installed the same way.
- **The real weights.** The download and the file names were checked against the model pages, but the files were never loaded.
- **The TPU's own attention kernel, on a TPU.** It was compiled for the chips, and its results are right when JAX carries it out step by step on a CPU. The renderer also tries it on random numbers when it starts, and stops if the answer is wrong.
- **Long chains.** The notebook corrects colour drift. Faces and details may still change over many shots.
- **Sizes and lengths beyond Wan's own.** The model [is made for 480p and 720p](https://github.com/Wan-Video/Wan2.2) and shots of 5 seconds. 1080p and 10-second takes fit in memory but go beyond that.

Reports of real runs are very welcome as [issues](https://github.com/kayas881/wan22-kaggle-tpu/issues), good or bad.

## What speed to expect

The closest published figures are for Wan 2.1 14B, which has the same size and shape as one Wan 2.2 model, on the same eight chips ([AoiZora, table 1](https://arxiv.org/abs/2606.17566)):

| 5 seconds of video | MaxDiffusion as shipped | The paper's own method |
|---|---|---|
| 480p | 4.7 s per step | 3.0 s |
| 720p | 17.0 s per step | 11.0 s |

If Wan 2.2 behaves the same, four steps at 720p take a bit over a minute per shot. Reading the text, encoding and decoding come on top. The paper doesn't say whether its steps include guidance. If they do, a step without it takes about half as long.

The first shot at each size also has to be compiled for the chips. On the two CPU cores used for these checks that took about 12 minutes for 720p. Later shots at the same size skip it.

One size behaves differently. For 832x480, Wan's usual 480p, the compiler worked on the picture encoder alone for 14 minutes and then ran out of the 8 GB of RAM it had. The reason isn't clear. 896x512 takes the normal time, so the notebook offers that as its small size.

## Sources

- Hardware: [TPU v5e](https://docs.cloud.google.com/tpu/docs/v5e) (Google), [T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf) (NVIDIA), [Kaggle's free TPU](https://gabrubuilds.com/guides/kaggle-free-tpu/) (limits and usable memory, checked by its author on 28 November 2026), [Kaggle's identity check](https://www.kaggle.com/discussions/product-announcements/670573), [how a TPU multiplies](https://docs.pytorch.org/xla/master/tutorials/precision_tutorial.html) (PyTorch/XLA)
- Model: [Wan 2.2](https://github.com/Wan-Video/Wan2.2), with its default settings from [`wan_i2v_A14B.py`](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py), [the 4-step LoRA](https://huggingface.co/lightx2v/Wan2.2-Distill-Loras) and [its settings](https://github.com/ModelTC/LightX2V/blob/964dc121b53072e801bcfeaa6a99576184ee271e/configs/distill/wan22/wan_moe_i2v_distill_with_lora.json)
- TPU code: [MaxDiffusion at `be8f92e`](https://github.com/AI-Hypercomputer/maxdiffusion/tree/be8f92e9757fc6b084801bf32dedd594ed884abb), pull requests [#513](https://github.com/AI-Hypercomputer/maxdiffusion/pull/513), [#514](https://github.com/AI-Hypercomputer/maxdiffusion/pull/514) and [#517](https://github.com/AI-Hypercomputer/maxdiffusion/pull/517), issue [#423](https://github.com/AI-Hypercomputer/maxdiffusion/issues/423). Issue [#429](https://github.com/AI-Hypercomputer/maxdiffusion/issues/429) shows Wan 2.2 running at 1920x1088 on 16 v6e chips, and warns of a compiler setting that corrupts the output. The notebook doesn't use that setting.
- Speed: [AoiZora](https://arxiv.org/abs/2606.17566), Wang et al., 2026
