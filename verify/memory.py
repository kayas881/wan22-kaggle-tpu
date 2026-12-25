"""How much memory does each part need on every chip of a TPU v5e-8?

This compiles the real, full-size programs with Google's TPU compiler (libtpu) for a 2x4 v5e slice, the layout Kaggle
uses, and reads the compiler's own memory report. Only shapes go in, so it needs neither a TPU nor the weights.

    python verify/memory.py                                     every case below that results/memory.jsonl lacks
    python verify/memory.py denoise 1280 720 81 plain ulysses   one case, printed
    python verify/memory.py table                               the README table, from the saved results

Each case runs in its own process, so a run that stops can be started again and carries on. Delete the results file to
measure everything afresh. The largest case takes a few minutes and about 6 GB of RAM on two CPU cores.
"""
import json
import subprocess
import sys

from common import REPO, renderer_source, simulate_chips

RESULTS = REPO / "results/memory.jsonl"
CHIP = 15.75  # GiB a v5e chip leaves for programs and data
VIDEOS = [("512p, 5 s", 896, 512, 81, "plain"), ("720p, 5 s", 1280, 720, 81, "plain"), ("720p, 5 s, 40 guided steps", 1280, 720, 81, "guided"),
          ("720p, 10 s in one take", 1280, 720, 161, "plain"), ("1080p, 5 s", 1920, 1088, 81, "plain"), ("1080p, 5 s, 40 guided steps", 1920, 1088, 81, "guided"),
          ("512p portrait, 5 s", 512, 896, 81, "plain"), ("720p portrait, 5 s", 720, 1280, 81, "plain"), ("1080p portrait, 5 s", 1088, 1920, 81, "plain")]
# Attention works in tiles. MaxDiffusion's settings for LTX-2.3 have large ones, made for newer TPUs, which overflow a v5e's fast memory. These are its tiles for Wan.
SMALL_TILES = {"block_q": 1024, "block_kv": 1024, "block_kv_compute": 256, "block_q_dkv": 1024, "block_kv_dkv": 1024, "block_kv_dkv_compute": 256,
               "block_q_dq": 1024, "block_kv_dq": 1024, "use_fused_bwd_kernel": False}
CASES = [("denoise", w, h, f, g, "ulysses") for _, w, h, f, g in VIDEOS]
CASES += [("denoise", 1280, 720, 81, "plain", "flash"), ("denoise", 1280, 720, 81, "guided", "flash"), ("denoise", 1920, 1088, 81, "plain", "flash")]
CASES += [("ltx2.3", 1280, 704, 481, "plain", "ulysses"), ("ltx2.3", 1920, 1088, 241, "plain", "ulysses")]
CASES += [(part, w, h, f, "plain", "ulysses") for w, h, f in reversed(dict.fromkeys(v[1:4] for v in VIDEOS)) for part in ("encode", "decode")]


def compile_case(part, width, height, frames, mode, attention):
    simulate_chips()  # only so that MaxDiffusion's config sees 8 devices; the compiling below targets the TPU
    import ast
    import os
    from pathlib import Path

    os.environ["TPU_SKIP_MDS_QUERY"] = "1"
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import linen as nn
    from flax import nnx
    from flax.linen import partitioning
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    import maxdiffusion
    from maxdiffusion import pyconfig
    from maxdiffusion.max_utils import get_flash_block_sizes, get_precision

    jax.config.update("jax_use_shardy_partitioner", True)
    batch, gib = (2 if mode == "guided" else 1), 2**30
    config_file = "ltx2_3_video.yml" if part == "ltx2.3" else "base_wan_i2v_27b.yml"
    pyconfig.initialize([None, str(Path(maxdiffusion.__file__).parent / "configs" / config_file), "run_name=x", "output_dir=/tmp/x", f"attention={attention}",
                         "skip_jax_distributed_system=True", "per_device_batch_size=0.125", "ici_context_parallelism=8", "enable_ml_diagnostics=False"]
                        + ["flash_block_sizes=" + json.dumps(SMALL_TILES)] * (part == "ltx2.3"))
    cfg = pyconfig.config
    jax.default_backend = lambda: "tpu"  # MaxDiffusion asks this. On "cpu" it would swap the TPU's attention kernel for a stand-in
    chips = np.array(topologies.get_topology_desc("v5e:2x4", "tpu", chips_per_host_bounds=(2, 4, 1), num_slices=1).devices)
    mesh, rules = Mesh(chips.reshape(1, 1, 8, 1), tuple(cfg.mesh_axes)), cfg.logical_axis_rules
    inputs = 0

    def array(shape, dtype=jnp.bfloat16, spec=P()):
        nonlocal inputs
        s = NamedSharding(mesh, spec)
        inputs += int(np.prod(s.shard_shape(shape))) * np.dtype(dtype).itemsize
        return jax.ShapeDtypeStruct(shape, dtype, sharding=s)

    def on_chips(model, dtype_of):
        """Shapes of the weights, placed the way MaxDiffusion's sharding rules place them, and their size on one chip."""
        graph, state, rest = nnx.split(model, nnx.Param, ...)
        where = dict(nnx.to_flat_state(nn.logical_to_mesh_sharding(nnx.get_partition_spec(state), mesh, rules)))
        flat, size = dict(nnx.to_flat_state(state)), 0
        for path, var in flat.items():
            shape, sharding, dtype = var.get_value().shape, where[path].get_value(), np.dtype(dtype_of(path))
            var.set_value(jax.ShapeDtypeStruct(shape, dtype, sharding=sharding))
            size += int(np.prod(sharding.shard_shape(shape))) * dtype.itemsize
        return graph, nnx.from_flat_state(flat), rest, size

    if part == "denoise":
        from maxdiffusion import wan_runtime_options
        from maxdiffusion.models.wan.transformers.transformer_wan import WanModel
        from maxdiffusion.pipelines.wan import wan_pipeline

        # The published Wan2.2-I2V-A14B transformer config. Both experts share it.
        settings = dict(patch_size=(1, 2, 2), num_attention_heads=40, attention_head_dim=128, in_channels=36, out_channels=16, text_dim=4096, freq_dim=256,
                        ffn_dim=13824, num_layers=40, cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024,
                        mesh=mesh, dtype=cfg.activations_dtype, weights_dtype=cfg.weights_dtype, attention=attention, precision=get_precision(cfg),
                        flash_block_sizes=get_flash_block_sizes(cfg), flash_min_seq_length=cfg.flash_min_seq_length, remat_policy=cfg.remat_policy,
                        mask_padding_tokens=cfg.mask_padding_tokens, scan_layers=True,
                        attention_config=dict(use_base2_exp=cfg.use_base2_exp, use_experimental_scheduler=cfg.use_experimental_scheduler, ulysses_shards=-1,
                                              ulysses_attention_chunks=1, use_k_centering=cfg.use_k_centering, **wan_runtime_options.attention_config_entries(cfg)))
        size = (frames - 1) // 4 + 1, height // 8, width // 8
        rope = nnx.eval_shape(lambda: WanModel(**settings, rngs=nnx.Rngs(0)).rope(jnp.zeros((1, *size, 16))))
        graph, state, rest, weights = on_chips(nnx.eval_shape(lambda: WanModel(**settings, rngs=nnx.Rngs(0))),
                                               lambda path: wan_pipeline._final_param_dtype(path, cfg.weights_dtype))
        step = jax.jit(wan_pipeline.transformer_forward_pass.fn, static_argnames=("do_classifier_free_guidance", "return_residual", "skip_blocks"))
        with mesh, partitioning.axis_rules(rules):
            program = step.lower(graph, state, rest, array((batch, 36, *size)), array((batch,), jnp.int32), array((batch, 512, 4096)),
                                 do_classifier_free_guidance=batch == 2, guidance_scale=3.5, rotary_emb=array(rope.shape, rope.dtype), svg_step_index=array((), jnp.int32))
    elif part in ("encode", "decode"):
        from maxdiffusion.models.wan.autoencoder_kl_wan import AutoencoderKLWan
        from maxdiffusion.pipelines.wan import wan_pipeline

        ours = [n for n in ast.parse(renderer_source()).body if isinstance(n, ast.FunctionDef) and n.name in ("fix_vae_attention", "vae_precision")]
        scope = {"jax": jax}
        exec(compile(ast.Module(ours, []), "renderer", "exec"), scope)
        scope["fix_vae_attention"]()  # the attention layer as the notebook runs it
        mesh, rules = Mesh(chips.reshape(1, 8), ("redundant", "vae_spatial")), cfg.vae_logical_axis_rules
        graph, state, rest, weights = on_chips(nnx.eval_shape(lambda: AutoencoderKLWan(
            rngs=nnx.Rngs(0), mesh=mesh, dtype=cfg.vae_dtype, weights_dtype=cfg.vae_weights_dtype, vae_decode_chunk=cfg.vae_decode_chunk,
            vae_encode_chunk=cfg.vae_encode_chunk)), lambda path: "float32")
        if part == "encode":
            along = P(None, None, None, None, "vae_spatial") if width >= height else P(None, None, None, "vae_spatial")
            step, x = wan_pipeline.vae_encode_pass.fn, array((1, 3, frames, height, width), jnp.float32, along)
        else:
            step, x = wan_pipeline.vae_decode_pass.fn, array((1, 16, (frames - 1) // 4 + 1, height // 8, width // 8))
        with mesh, partitioning.axis_rules(rules), scope["vae_precision"](part == "decode", width, height):
            program = jax.jit(step).lower(graph, state, rest, x)
    else:  # LTX-2.3, denoiser only
        from maxdiffusion.models.ltx2.logical_sharding_ltx2 import get_sharding_specs
        from maxdiffusion.models.ltx2.transformer_ltx2 import LTX2VideoTransformer3DModel
        from maxdiffusion.pipelines.ltx2 import ltx2_pipeline

        settings = dict(in_channels=128, out_channels=128, num_attention_heads=32, attention_head_dim=128, cross_attention_dim=4096, audio_in_channels=128,
                        audio_out_channels=128, audio_num_attention_heads=32, audio_attention_head_dim=64, audio_cross_attention_dim=2048, num_layers=48,
                        caption_channels=3840, gated_attn=True, cross_attn_mod=True, perturbed_attn=True, use_prompt_embeddings=False, rope_type="split",
                        activation_fn="gelu", scan_layers=True, mesh=mesh, dtype=cfg.activations_dtype, weights_dtype=cfg.weights_dtype, attention_kernel=attention,
                        a2v_attention_kernel=cfg.a2v_attention_kernel, v2a_attention_kernel=cfg.v2a_attention_kernel, precision=get_precision(cfg),
                        flash_block_sizes=get_flash_block_sizes(cfg), flash_min_seq_length=cfg.flash_min_seq_length, remat_policy=cfg.remat_policy,
                        sharding_specs=get_sharding_specs("trillium", "ltx2_dit"), attention_config={"use_svg_attention": False})
        graph, state, rest, weights = on_chips(nnx.eval_shape(lambda: LTX2VideoTransformer3DModel(**settings, rngs=nnx.Rngs(0))),
                                               lambda path: ltx2_pipeline._final_param_dtype(path, cfg.weights_dtype))
        graph, state = nnx.split(nnx.merge(graph, state, rest))
        f, h, w, sound = (frames - 1) // 8 + 1, height // 32, width // 32, round(frames / 24 * 25)
        words, sigma = array((batch, 1024), jnp.bool_), array((), jnp.float32)
        with mesh, partitioning.axis_rules(rules):
            program = ltx2_pipeline.transformer_forward_pass.jitted.lower(
                graph, state, array((batch, f * h * w, 128)), array((batch, sound, 128)), sigma, array((batch, 1024, 4096)), array((batch, 1024, 2048)), words, words,
                f, h, w, sound, 24.0, 1, sigma=sigma, audio_sigma=sigma, use_cross_timestep=True, is_cfg_stg_mode=False)

    m = program.compile().memory_analysis()
    return {"part": part, "width": width, "height": height, "frames": frames, "mode": mode, "attention": attention, "weights": round(weights / gib, 2),
            "inputs": round(inputs / gib, 2), "working": round(m.temp_size_in_bytes / gib, 2), "output": round(m.output_size_in_bytes / gib, 2),
            "code": round(m.generated_code_size_in_bytes / gib, 2)}


def table():
    rows = {(r["part"], r["width"], r["height"], r["frames"], r["mode"], r["attention"]): r for r in map(json.loads, RESULTS.read_text().splitlines())}
    print("| Video | Denoise | Encode picture | Decode video | Peak per chip | Fits in 15.75 GiB |\n|---|---|---|---|---|---|")
    for name, w, h, f, mode in VIDEOS:
        d, e, c = (rows.get((part, w, h, f, m, "ulysses")) for part, m in (("denoise", mode), ("encode", "plain"), ("decode", "plain")))
        if not (d and e and c):
            continue  # not measured yet
        experts, vae, code = 2 * d["weights"], e["weights"], d["code"] + e["code"] + c["code"]
        need = [experts + vae + code + r["inputs"] + r["working"] + r["output"] for r in (d, e, c)]
        if w * h * f > 100_000_000:  # the renderer moves both experts to ordinary RAM while the VAE works on these
            need[1:] = [n - experts for n in need[1:]]
        print(f"| {name} | " + " | ".join(f"{n:.1f}" for n in need) + f" | **{max(need):.1f} GiB** | {'yes' if max(need) < CHIP else 'no'} |")


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    elif len(sys.argv) == 7:
        part, w, h, f, mode, attention = sys.argv[1:]
        print("RESULT " + json.dumps(compile_case(part, int(w), int(h), int(f), mode, attention)))
    else:
        RESULTS.parent.mkdir(exist_ok=True)
        saved = map(json.loads, RESULTS.read_text().splitlines() if RESULTS.exists() else [])
        done = {(r["part"], r["width"], r["height"], r["frames"], r["mode"], r["attention"]) for r in saved}
        for case in [c for c in CASES if c not in done]:
            run = subprocess.run([sys.executable, __file__, *map(str, case)], capture_output=True, text=True)
            found = [line[7:] for line in run.stdout.splitlines() if line.startswith("RESULT ")]
            if not found:
                sys.exit(f"{case} failed:\n{(run.stdout + run.stderr)[-3000:]}")
            print(found[0], flush=True)
            with open(RESULTS, "a") as out:
                out.write(found[0] + "\n")
