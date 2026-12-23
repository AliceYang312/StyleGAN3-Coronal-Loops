"""Validation and provenance helpers for the local paired StyleGAN3 workflow."""

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


def validate_split(path, resolution=None):
    """Reject incomplete pairs instead of silently dropping them in the loader."""
    from PIL import Image

    path = Path(path).expanduser().resolve()
    Image.init()
    names = []
    for kind in ("images", "masks"):
        folder = path / kind
        if not folder.is_dir():
            raise ValueError(f"Missing {kind} directory: {folder}")
        names.append({p.name for p in folder.iterdir()
                      if p.is_file() and p.suffix.lower() in Image.EXTENSION})
    if not names[0] or names[0] != names[1]:
        raise ValueError(
            f"Incomplete or empty pairs in {path}: "
            f"missing masks={sorted(names[0] - names[1])}, "
            f"missing images={sorted(names[1] - names[0])}"
        )
    for name in sorted(names[0]):
        for kind in ("images", "masks"):
            file = path / kind / name
            with Image.open(file) as image:
                image.load()
                width, height = image.size
                if image.mode != "L":
                    raise ValueError(f"Expected 8-bit grayscale (L): {file}, got {image.mode}")
                if width != height or width < 4 or width & (width - 1):
                    raise ValueError(f"Expected square power-of-two image: {file}, got {image.size}")
                if resolution is None:
                    resolution = width
                if width != resolution:
                    raise ValueError(f"Expected {resolution}x{resolution}: {file}, got {image.size}")
    return {"path": str(path), "count": len(names[0]), "resolution": resolution,
            "filenames": sorted(names[0])}


def find_checkpoint(training_root, minimum_kimg):
    """Select by numeric kimg, restricted to the one newly created run."""
    runs = [p for p in Path(training_root).iterdir()
            if p.is_dir() and (p / "training_options.json").is_file()]
    if len(runs) != 1:
        raise RuntimeError(f"Expected exactly one training run in {training_root}; found {len(runs)}")
    candidates = []
    for file in runs[0].glob("network-snapshot-*.pkl"):
        match = re.fullmatch(r"network-snapshot-(\d+)\.pkl", file.name)
        if match and file.stat().st_size:
            candidates.append((int(match[1]), file))
    if not candidates:
        raise RuntimeError(f"No nonempty checkpoint found in {runs[0]}")
    kimg, file = max(candidates)
    if kimg < minimum_kimg:
        raise RuntimeError(f"Training did not reach {minimum_kimg} kimg; latest checkpoint: {file}")
    return file


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)


def environment_report():
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = Path(CUDA_HOME) / "bin/nvcc" if CUDA_HOME else None
    nvcc = str(nvcc) if nvcc and nvcc.is_file() else shutil.which("nvcc")
    return {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "cuda_home": CUDA_HOME, "nvcc": nvcc,
        "nvcc_version": command_output([nvcc, "--version"]) if nvcc else None,
        "cxx": shutil.which(os.environ.get("CXX", "c++")),
        "nvidia_smi": command_output(["nvidia-smi"]),
        "gpus": [{"name": torch.cuda.get_device_name(i),
                  "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                 for i in range(torch.cuda.device_count())],
        "packages": dict(sorted((d.metadata["Name"], d.version)
                                for d in importlib.metadata.distributions()
                                if d.metadata["Name"])),
    }


def require_cuda(report):
    if not report["cuda_available"]:
        raise RuntimeError("CUDA is unavailable. Use an NVIDIA GPU and CUDA-enabled PyTorch. "
                           "CPU/MPS cannot run this training pipeline; use --dry-run for configuration checks.")
    if not report["nvcc"] or not report["cuda_home"] or not report["cxx"]:
        raise RuntimeError("Install a matching CUDA toolkit (nvcc), set CUDA_HOME, and provide a C++ compiler. "
                           "A PyTorch CUDA runtime alone cannot compile StyleGAN's custom operations.")
    if "ninja" not in {name.lower() for name in report["packages"]}:
        raise RuntimeError("Missing ninja; install requirements.txt in the active Python environment.")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_network_manifest(path):
    """Resolve explicitly chosen checkpoints relative to their JSON manifest."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as file:
        models = json.load(file)
    if not isinstance(models, dict) or not models:
        raise ValueError("Models JSON must be a nonempty object: model label -> checkpoint path")
    result = {}
    for name, value in models.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid model label {name!r}; use a simple directory name")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing checkpoint path for {name}")
        checkpoint = Path(value).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise ValueError(f"Missing or empty checkpoint for {name}: {checkpoint}")
        result[name] = str(checkpoint)
    return result
