"""Does the notebook's renderer, split over 8 (simulated) chips, give the same numbers as the original PyTorch code?

Run tiny_model.py and pytorch_reference.py first. Errors are relative: size of the difference / size of the reference.
"""
from common import WORK, renderer, simulate_chips

simulate_chips()
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.linen import partitioning
from PIL import Image

from maxdiffusion import pyconfig
from maxdiffusion.loaders.wan_lora_nnx_loader import Wan2_2NNXLoraLoader
from maxdiffusion.models import attention_flax, lora_nnx
from maxdiffusion.models.wan.autoencoder_kl_wan import AutoencoderKLWanCache
from maxdiffusion.pipelines.wan import wan_pipeline
from maxdiffusion.pipelines.wan.wan_pipeline_i2v_2p2 import WanPipelineI2V_2_2 as Pipe
from maxdiffusion.schedulers.scheduling_unipc_multistep_flax import FlaxUniPCMultistepScheduler

ref = np.load(WORK / "reference.npz")


def error(mine, theirs):
    return float(np.linalg.norm(np.asarray(mine, np.float64) - theirs) / np.linalg.norm(theirs))


def report(what, **errors):
    print(f"RESULT {what:62s}" + "   ".join(f"{k.replace('_', ' ')} {v:.1e}" for k, v in errors.items()), flush=True)


def vae_errors(pipe, vae, shape="wide"):
    with pipe.vae_mesh, partitioning.axis_rules(pipe.vae_logical_axis_rules):
        graph, state, rest = nnx.split(vae, nnx.Param, ...)
        decode = jax.jit(lambda s, r, z: (lambda v: v.decode(z, AutoencoderKLWanCache(v), return_dict=False)[0])(nnx.merge(graph, s, r)))
        decoded = np.moveaxis(np.asarray(decode(state, rest, jnp.array(ref[f"{shape}_z"]))), -1, 1)
        encode = jax.jit(lambda s, r, x: (lambda v: v.encode(x, AutoencoderKLWanCache(v), return_dict=False)[0].mode())(nnx.merge(graph, s, r)))
        encoded = np.moveaxis(np.asarray(encode(state, rest, jnp.array(ref[f"{shape}_video"]))), -1, 1)
    return {"encode": error(encoded, ref[f"{shape}_encoded"]), "decode": error(decoded, ref[f"{shape}_decoded"])}


def stock_vae(pipe, weights_dtype):
    class Config:
        def __getattr__(self, name):
            return jnp.dtype(weights_dtype) if name == "weights_dtype" else getattr(pipe.config, name)

    return Pipe.load_vae(devices_array=pipe.devices_array, mesh=pipe.vae_mesh, rngs=nnx.Rngs(0), config=Config(), vae_logical_axis_rules=pipe.vae_logical_axis_rules)[0]


def multiply_as_a_tpu(vae, passes):
    """A TPU multiplies in bf16, float32 numbers too: in one pass, which rounds them, or in three passes that keep the remainders ("high" precision)."""
    conv, coarse = jax.lax.conv_general_dilated, lambda x: x.astype(jnp.bfloat16).astype(jnp.float32)

    def convolve(x, w, *a, **k):
        x1, w1 = coarse(x), coarse(w)
        y = conv(x1, w1, *a, **k)
        return y if passes == 1 else y + conv(x1, coarse(w - w1), *a, **k) + conv(coarse(x - x1), w1, *a, **k)

    for _, layer in nnx.iter_graph(vae):
        if isinstance(layer, nnx.Conv):
            layer.conv_general_dilated = convolve
    return vae


# 1. The VAE, as MaxDiffusion ships it and as the notebook runs it
r = renderer()
fix_attention, r.fix_vae_attention = r.fix_vae_attention, lambda: None
stock_conditioning, r.slim_image_conditioning = r.slim_image_conditioning, lambda pipe: None
pipe = r.load()
report("VAE as shipped", **vae_errors(pipe, stock_vae(pipe, "bfloat16")))
fix_attention()
report("VAE, attention axes corrected", **vae_errors(pipe, stock_vae(pipe, "bfloat16")))
report("VAE, corrected and weights kept in float32", **vae_errors(pipe, pipe.vae))
report("  the same, portrait", **vae_errors(pipe, pipe.vae, "tall"))
report("  the same, multiplied as a TPU does by default", **vae_errors(pipe, multiply_as_a_tpu(stock_vae(pipe, "float32"), 1)))
report("  the same, in high precision as the notebook asks for", **vae_errors(pipe, multiply_as_a_tpu(stock_vae(pipe, "float32"), 3)))

# 2. The conditioning video, built by MaxDiffusion on every chip and by the notebook in eight slices
stock, picture = pipe.prepare_latents_i2v_base, jnp.array(np.random.default_rng(0).uniform(-1, 1, (1, 3, 128, 192)), jnp.float32)
before = np.asarray(stock(picture, 9, jnp.float32, picture[:, :, ::-1])[0])
stock_conditioning(pipe)
report("picture conditioning in slices, against MaxDiffusion's own", encode=error(pipe.prepare_latents_i2v_base(picture, 9, jnp.float32, picture[:, :, ::-1])[0], before))

# 3. One pass of the 14B model's code. On a TPU its self-attention runs in a special kernel, which JAX can also carry out on a CPU, slowly
def one_pass(name):
    graph, state, rest = nnx.split(pipe.high_noise_transformer, nnx.Param, ...)
    with pipe.mesh, partitioning.axis_rules(pipe.config.logical_axis_rules):
        velocity = wan_pipeline.transformer_forward_pass(graph, state, rest, jnp.array(ref[name], jnp.bfloat16), jnp.array([937]), jnp.array(ref["text"], jnp.bfloat16),
                                                         do_classifier_free_guidance=False, guidance_scale=1.0)
    return error(velocity.astype(jnp.float32), ref[f"{name}_velocity"])


kernels, used = attention_flax.splash_attention_kernel, []
make_kernel = kernels.make_splash_mha
kernels.make_splash_mha = lambda *a, **k: used.append("kernel") or make_kernel(*a, **k)
report("transformer, bf16 against float32", output=one_pass("x"))
assert not used  # MaxDiffusion leaves the kernel out for videos under 4096 tokens, and all of the tiny model's are
pipe.high_noise_transformer.blocks.attn1.attention_op.flash_min_seq_length = 0
report("  the same, with the TPU's attention kernel", output=one_pass("long_x"))
assert used

# 4. The sampler at 4 steps, against the rule the speed LoRA uses: x + (next_sigma - sigma) * velocity
def sample(**options):
    scheduler = FlaxUniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0, **options)
    x = euler = jax.random.normal(jax.random.key(0), (1, 4, 4, 4, 2))
    state = scheduler.set_timesteps(scheduler.create_state(), 4, x.shape)
    speed = lambda x, sigma: jnp.sin(3 * x) * (0.4 + sigma) + 0.3 * x - 0.2  # stands in for the model
    for i, t in enumerate(state.timesteps):
        euler = euler + (state.sigmas[i + 1] - state.sigmas[i]) * speed(euler, state.sigmas[i])
        x, state = scheduler.step(state, speed(x, state.sigmas[i]), t, x).to_tuple()
    return error(x, np.asarray(euler))


report("MaxDiffusion's default sampler against plain Euler", output=sample())
report("first order, corrector off, against plain Euler", output=sample(solver_order=1, disable_corrector=list(range(50))))


# 5. Merging a LoRA into bf16 weights
merge_lora = Wan2_2NNXLoraLoader.load_lora_weights
shipped = {name: getattr(lora_nnx, name) for name in ("_compute_and_add_single_jit", "_compute_and_add_scanned_jit")}


def load(precision, lora=None, **swaps):
    """The notebook's pipeline, set up for 4 steps, with the 14B models' stand-ins held in `precision`."""
    vars(lora_nnx).update(shipped)  # take out the correction that an earlier load put in
    high, low = lora or ("", "")
    r = renderer(lora={"repo": str(WORK / "lora"), "rank": 4, "high": f"{high}.safetensors", "low": f"{low}.safetensors"})
    vars(r).update(swaps)
    Wan2_2NNXLoraLoader.load_lora_weights = merge_lora if lora else lambda self, pipe, *a, **k: pipe
    initialize = pyconfig.initialize
    pyconfig.initialize = lambda argv: initialize([a.replace("bfloat16", precision) if str(a).startswith(("weights_dtype", "activations_dtype")) else a for a in argv])
    pipe = r.load()
    pyconfig.initialize = initialize
    return r, pipe


def weights(*args, **swaps):
    state = nnx.state(load(*args, **swaps)[1].high_noise_transformer, nnx.Param)
    return {path: np.asarray(v.get_value().astype(jnp.float32), np.float64) for path, v in dict(nnx.to_flat_state(state)).items()}


faint = ("faint", "faint")
plain, exact = weights("bfloat16"), weights("float32", faint)
for who, merged in (("MaxDiffusion merges it", weights("bfloat16", faint, keep_whole_lora=lambda: None)), ("the notebook merges it", weights("bfloat16", faint))):
    survives = sum(np.sum((merged[p] - plain[p]) * (exact[p] - plain[p])) for p in plain) / sum(np.sum((exact[p] - plain[p]) ** 2) for p in plain)
    print(f"RESULT {f'share of a faint LoRA left in bf16 weights after {who}':79s}{survives:.1%}", flush=True)


# 6. The whole pipeline: picture and words in, finished frames out, both experts, 4 steps
def whole(precision):
    r, pipe = load(precision)
    mean, std = (np.array(v).reshape(1, 16, 1, 1, 1) for v in (pipe.vae.latents_mean, pipe.vae.latents_std))

    def run(pipe, scale):
        z, _ = pipe(prompt=["a cat walks on the grass"], image=Image.open(WORK / "start.png"), negative_prompt=[""], height=128, width=192, num_frames=9,
                    num_inference_steps=4, guidance_scale_low=scale, guidance_scale_high=scale, latents=jnp.array(np.moveaxis(ref["noise"], 1, -1)), output_type="latent")
        return z, (np.asarray(z.astype(jnp.float32)) - mean) / std

    z, latents = run(pipe, 1.0)
    frames = r.as_frames(pipe._decode_latents_to_video(z)).astype(float)
    report(f"whole pipeline in {precision}", latents=error(latents, ref["latents"]), with_guidance=error(run(pipe, 3.5)[1], ref["latents_guided"]),
           with_LoRA=error(run(load(precision, ("high", "low"))[1], 1.0)[1], ref["latents_lora"]))
    theirs = np.floor(ref["frames"][0] * 255)  # MaxDiffusion rounds down to whole colour levels
    print(f"RESULT   finished frames: {np.mean(frames == theirs):.1%} of values identical, largest difference {np.abs(frames - theirs).max():.0f} of 255", flush=True)
    copy = lambda: [np.asarray(x.astype(jnp.float32)) for m in (pipe.high_noise_transformer, pipe.low_noise_transformer) for x in jax.tree.leaves(nnx.state(m, nnx.Param))]
    before = copy()
    with pipe.parking:
        parked = r.as_frames(pipe._decode_latents_to_video(z))
    same = np.array_equal(parked, frames) and all(map(np.array_equal, before, copy()))
    print(f"RESULT   decoding with both models parked in ordinary RAM: {'identical, and their weights come back unchanged' if same else 'DIFFERENT'}", flush=True)


whole("float32")
whole("bfloat16")
report("  for scale: leaving the LoRA out", with_LoRA=error(ref["latents"], ref["latents_lora"]))

# 7. Colour drift between shots: shift the colours of a clip on purpose and let the notebook take the shift out
last_frame = (np.asarray(Image.open(WORK / "start.png")) * 0.7 + 30).astype(np.uint8)
shifted = (last_frame * [0.92, 1.0, 1.08] + [16, -9, 5]).round().astype(np.uint8)[None]
off = [np.abs(clip[0].astype(float) - last_frame).mean() for clip in (shifted, renderer().match_colour(shifted, last_frame))]
print(f"RESULT colours shifted on purpose: off by {off[0]:.1f} levels of 255, after the correction {off[1]:.1f}")
