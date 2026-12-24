# Environment details and troubleshooting

See the [main README](../README.md) for the single full-run workflow.

## Environment

Use Linux and a suitable NVIDIA GPU. The Bash launcher also works from a Linux shell under WSL2, but that setup has not been tested here. CPU-only and Apple Silicon/MPS machines cannot execute this CUDA training pipeline.

[Upstream StyleGAN3](https://github.com/NVlabs/stylegan3#requirements) specifies high-end NVIDIA GPUs with at least 12 GB VRAM. Treat 12 GB as a candidate for testing this modified model, not a measured minimum; 24 GB gives more headroom. This branch has additional mask-conditioning layers. Exact VRAM use and runtime still require a GPU smoke test. The OSC request for four GPUs, 64 GB RAM, and eight CPU cores is an allocation, not a minimum requirement.

### What is known versus tested

- **Historical OSC launcher before portability cleanup:** `miniconda3/24.1.2-py310`, `cuda/12.4.1`, environment name `stylegan3_osc`. This records a Python 3.10 module and CUDA toolkit 12.4.1, not the installed Python patch, PyTorch build, CUDA runtime, GPU model, or package freeze. The OSC environment was not accessible in this task.
- **Local checks on 2026-12-23:** macOS arm64, Python 3.10.18, PyTorch 2.8.0 with no CUDA, NumPy 1.26.4, SciPy 1.15.3, Pillow 11.3.0, Click 8.2.1, psutil 7.1.0, requests 2.32.5, setuptools 78.1.1. This environment can check imports, data loading, CLI configuration, and orchestration; it does not validate CUDA compilation or GPU training.
- **`requirements.txt`:** dependency declarations with compatibility bounds, **not** an exported/tested OSC lockfile. `numpy<2` retains the older NumPy API/ABI family; `setuptools<82` retains `pkg_resources`, still imported by the upstream gradfix helpers ([removal notes](https://setuptools.pypa.io/en/latest/history.html#v82-0-0)). PyTorch is installed separately so pip does not silently select a CPU or incompatible CUDA build.

### Install on a GPU machine

```bash
git clone --branch codex/single-run-local https://github.com/AliceYang312/StyleGAN3-Coronal-Loops.git
cd StyleGAN3-Coronal-Loops
conda create -n coronal-stylegan3 python=3.10 -y
conda activate coronal-stylegan3
python -m pip install --upgrade pip
```

Install an NVIDIA driver and a **full CUDA toolkit including `nvcc`**, plus a C++ compiler compatible with that toolkit. The toolkit must be suitable for the chosen PyTorch CUDA build and GPU architecture. A PyTorch wheel's CUDA runtime alone is insufficient for compiling the custom operations ([PyTorch extension documentation](https://docs.pytorch.org/docs/stable/cpp_extension.html)). Set `CUDA_HOME` and add its `bin` directory to `PATH` if they are not detected automatically.

For an existing CUDA 12.4 toolkit and a GPU supported by that toolchain, the following is a **published PyTorch installation candidate**, not a claim about the original OSC environment or a GPU-tested combination for this repository:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The version/build is listed in [PyTorch's official previous-version instructions](https://pytorch.org/get-started/previous-versions/#v251). For other toolkits or newer GPU architectures, select a compatible CUDA-enabled PyTorch build from the official instructions, then run the checks below. `torchvision` and `torchaudio` are not imported by this pipeline. Do not use `pip install -e .`: this repository is run directly from source and has no package installer.


## Optional diagnostics

These are separate checks; they are not additional steps required by the main full-run instructions.

```bash
bash run_local.sh --check-only
bash run_local.sh --dry-run
bash run_local.sh --smoke-test
```

These commands use the baseline configuration in the main README. `--check-only` inspects CUDA/toolchain prerequisites without compilation. `--dry-run` validates data and configuration without training. `--smoke-test` starts a separate 1-kimg training run and tests four held-out pairs; it does not resume into the subsequent full run. CUDA compilation and real GPU training remain unverified in the local Mac environment.

To reduce memory use, add `--batch-gpu 1 --mbstd-group 1 --test-batch 1` to the full-run command. This changes the minibatch-std setting; it does not guarantee a fit. Select a device with `CUDA_VISIBLE_DEVICES=0`.

Set `PYTHON=/absolute/path/to/python` to override the interpreter used by the launcher. The launcher locates code and default data relative to itself. Explicit relative CLI paths are resolved from your working directory. No Slurm or automatic conda activation is used for the local workflow.
