"""Run the actual notebook from top to bottom on 8 simulated chips, then use it a few more ways.

Only the model, the picture sizes and the "TPU" are swapped for tiny or simulated ones. The install cell really installs.
Run tiny_model.py first. Needs about 12 GB of disk and a few minutes.
"""
import shutil

import nbformat
from nbclient import NotebookClient

from common import NOTEBOOK, WORK

HOME = WORK / "kaggle"
SWAPS = {
    'START_IMAGE = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"': f'START_IMAGE = "{WORK}/start.png"',
    'places = ["/kaggle/tmp", "/tmp", "/root"]': f'places = ["{HOME}"]',
    'Path("/tmp/wan_choice.json")': f'Path("{HOME}/choice.json")',
    "free_gb(disk) < 55": "free_gb(disk) < 12",
    "free_gb(store) < 55": "free_gb(store) < 12",
    "else 85)": "else 12)",
    '"/kaggle/working" if os.path.isdir("/kaggle/working") else "."': f'"{HOME}/working"',
    '"base_repo": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"': '"base_repo": None',
    '"expert_repo": "ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16"': '"expert_repo": None',
    '"model_dir": str(MODEL)': f'"model_dir": "{WORK}/tiny"',
    '"repo": "lightx2v/Wan2.2-Distill-Loras", "rank": 64': f'"repo": "{WORK}/lora", "rank": 4',
    '"wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors"': '"high.safetensors"',
    '"wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"': '"low.safetensors"',
    'TOKENIZERS_PARALLELISM="false")': 'TOKENIZERS_PARALLELISM="false", JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8")',
    '"512p": (896, 512), "720p": (1280, 720), "1080p": (1920, 1088)': '"512p": (192, 192), "720p": (192, 128), "1080p": (320, 192)',
    "frames=81, seed=7": "frames=9, seed=7",
    "w * h * n > 100_000_000": "w * h * n > 500_000",  # so that the stand-in for 1080p sends the models to ordinary RAM too
}
MORE = """
import imageio.v2 as iio, numpy as np
frames = lambda path: np.stack([f for f in iio.get_reader(path)])
whole = frames(video)
assert whole.shape == (9 + 3 * 8, 128, 192, 3), whole.shape   # 4 shots of 9 frames, joined without repeating a frame
assert np.array_equal(whole, np.concatenate([frames(OUT / NAME / f"clip_{i}.mp4") for i in ("001", "002", "003", "004")]))
tall = generate("tall", START_IMAGE, [SHOTS[1], {"prompt": "back to the start", "end_image": START_IMAGE}], size="1080p", portrait=True)
assert frames(tall).shape == (17, 320, 192, 3)
generate("part2", OUT / NAME / "last_frame_004.png", ["it carries on"])
try:
    generate("bad", START_IMAGE, SHOTS[:1], frames=10)
    raise SystemExit("a bad size was accepted")
except RuntimeError as e:
    print("refused, as it should:", e)
FAST = False                                                  # must reload without the speed LoRA
generate("forty_steps", START_IMAGE, SHOTS[:1])
stop()
assert worker.poll() is not None
print("all checks passed")
"""

if __name__ == "__main__":
    shutil.rmtree(HOME, ignore_errors=True)
    HOME.mkdir(parents=True)
    nb = nbformat.read(NOTEBOOK, 4)
    for old, new in SWAPS.items():
        cells = [c for c in nb.cells if old in c.source]
        assert cells, f"the notebook no longer contains: {old}"
        for c in cells:
            c.source = c.source.replace(old, new)
    nb.cells.append(nbformat.v4.new_code_cell(MORE.strip()))
    try:
        NotebookClient(nb, timeout=1800, kernel_name="python3").execute()
    finally:
        for c in nb.cells:
            for o in c.get("outputs", []):
                print(o.get("text") or "".join(o.get("traceback", []))[-3000:], end="")
