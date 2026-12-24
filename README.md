# Mask-Conditioned StyleGAN3 for Coronal Images

Train a conditional StyleGAN3 model from scratch on paired loop masks and grayscale solar images, then generate images for the held-out masks. This guide runs **one full 100-kimg training job on one NVIDIA GPU**, followed automatically by testing.

## Requirements

- Linux and **one NVIDIA GPU**. [Upstream StyleGAN3](https://github.com/NVlabs/stylegan3#requirements) specifies at least **12 GB VRAM**; this modified model's minimum has not been measured.
- Python 3.10, a compatible NVIDIA driver, CUDA-enabled PyTorch, and a **full CUDA toolkit with `nvcc`** plus a compatible C++ compiler. The PyTorch CUDA runtime alone does not provide the compiler.

## 1. Install

The runnable workflow and dataset are currently in [PR #1](https://github.com/AliceYang312/StyleGAN3-Coronal-Loops/pull/1). Until it is merged into `main`, clone this branch:

```bash
git clone --branch codex/single-run-local https://github.com/AliceYang312/StyleGAN3-Coronal-Loops.git
cd StyleGAN3-Coronal-Loops

conda create -n coronal-stylegan3 python=3.10 -y
conda activate coronal-stylegan3
python -m pip install --upgrade pip
```

For a CUDA 12.4 toolkit and a GPU supported by that toolchain, use this [official PyTorch installation option](https://pytorch.org/get-started/previous-versions/#v251):

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

This is an installation candidate, not a verified GPU environment for this branch. For another CUDA toolkit/GPU architecture, choose the corresponding PyTorch build. See [environment details](docs/environment.md) for compatibility, compiler setup, and the known OSC environment information.

## 2. Data

The repository includes **136 training pairs and 16 held-out pairs**, all 512 × 512 grayscale PNGs:

```text
data_train_test_gray/
├── train/images/   train/masks/
└── test/images/    test/masks/
```

Each image and its mask have the same filename. Use these original masks directly; no mask preprocessing is required. See the [dataset notes](data_train_test_gray/README.md) for provenance and checksums.

## 3. Run one full training job and test

With the environment activated, run:

```bash
bash run_local.sh
```

The script validates the data and CUDA prerequisites, trains once, finds that run's final checkpoint, and calls `test.py` on all 16 held-out pairs. It starts from scratch and does not launch a parameter search.

The selected configuration matches the baseline training command:

| Setting | Value |
| --- | --- |
| Model | Mask-conditioned `stylegan3-t` |
| GPUs | `1` |
| Batch / per-GPU microbatch / minibatch-std group | `4` / `2` / `2` |
| Training duration | `100` kimg |
| Gamma / seed | `8` / `0` |
| Tick / snapshot interval | `4` kimg / `10` ticks |
| Cutoff | Layers `8–11`, multiplier `1.0` |
| Augmentation / inherited metrics | `noaug` / `none` |

`100` kimg means 100,000 real-image presentations. `--batch-gpu=2` means two images per microbatch on the **same GPU**. First-time execution compiles custom CUDA operations. The held-out split is used for training previews and final visual comparisons.

## 4. Results

Each invocation creates a new directory under `training-runs/local/` containing:

- `training/<run>/network-snapshot-000100.pkl`: final checkpoint.
- `test-results/test_fakes.png` and `test-results/generated/`: generated held-out images.
- `test-results/comparisons/`: `MASK | REAL | FAKE` panels.
- `pipeline.json` and `environment.json`: commands, selected checkpoint, and actual environment.

Testing here means image generation and visual comparison; it does not calculate FID/KID. No pretrained checkpoint is required or included. Running the command again starts a separate training job.

CPU/data/path checks have passed; actual NVIDIA CUDA compilation, training, inference, and VRAM use remain unverified. See [validation notes](docs/local-validation.md). Optional troubleshooting and lower-memory settings are in [environment details](docs/environment.md); model notes and other research tools are in the [research reference](docs/research-guide.md).

## Attribution

Based on [NVIDIA StyleGAN3](https://github.com/NVlabs/stylegan3) and *Alias-Free Generative Adversarial Networks* (Karras et al., NeurIPS 2021). Preserve the incorporated NVIDIA notices and follow the [upstream license](https://github.com/NVlabs/stylegan3/blob/main/LICENSE.txt). This is experimental research code; physical fidelity has not been validated.
