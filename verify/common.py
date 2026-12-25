"""Shared by the checks. The renderer is read out of the notebook, so there is only one copy of it."""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "wan22-tpu-video.ipynb"
WORK = Path(os.environ.get("VERIFY_WORK", Path(tempfile.gettempdir()) / "wan22-verify"))
TINY = WORK / "tiny"
WRITEFILE = "%%writefile /tmp/wan_tpu.py\n"


def simulate_chips():
    """Pretend this CPU is 8 devices. Call before importing jax."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"


def renderer_source():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    texts = ("".join(c["source"]) for c in cells)
    return next(t for t in texts if t.startswith(WRITEFILE))[len(WRITEFILE):]


def renderer(**settings):
    """The notebook's renderer as a module, set up for the tiny model."""
    WORK.mkdir(parents=True, exist_ok=True)
    base = {"jobs": str(WORK / "jobs"), "out": str(WORK / "out"), "model_dir": str(TINY), "attention": "ulysses", "flow_shift": 5.0,
            "text_encoder_dtype": "float32", "lora": None}
    (WORK / "settings.json").write_text(json.dumps({**base, **settings}))
    (WORK / "wan_tpu.py").write_text(renderer_source(), encoding="utf-8")
    sys.argv = ["wan_tpu.py", str(WORK / "settings.json")]
    spec = importlib.util.spec_from_file_location("wan_tpu", WORK / "wan_tpu.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
