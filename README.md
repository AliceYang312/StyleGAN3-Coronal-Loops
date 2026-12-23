# StyleGAN3 for Mask-Conditioned Coronal Loop Image Synthesis

Research code for generating grayscale solar coronal images from loop-tracing masks and random latent vectors. This project adapts NVIDIA's StyleGAN3 with spatial mask conditioning and provides scripts for graded-mask preprocessing, synthesis-frequency experiments, and visual evaluation.

The experiments use training from scratch. The approved 136 training + 16 held-out grayscale pairs are included in `data_train_test_gray/`. Trained checkpoints and generated results are not included.

## Research objective

Given a loop mask, generate a coronal image whose bright structures follow the supplied geometry while retaining realistic background emission and image texture. The dataset used in our experiments contains 136 training pairs and 16 held-out pairs at 512 × 512 resolution.

This is an experimental implementation. Smooth loop continuity, precise mask alignment, and generalization remain research challenges; the repository does not claim validated physical fidelity or state-of-the-art performance.

## Model modifications

### Spatial mask conditioning

- **Generator:** At selected synthesis layers, the mask is resized with bilinear interpolation and processed by a two-layer convolutional encoder with 16 feature channels. Its features are concatenated with the synthesis features and passed through a fusion convolution.
- **Learnable strength:** Each selected layer has a sigmoid gate, initialized to approximately 0.05, that scales a residual feature update: `updated_features = original_features + sigmoid(alpha) * fused_features`. The current implementation selects layers 0–13, excluding the final ToRGB layer.
- **Discriminator:** The image and mask are concatenated and fused by a learned input convolution before discrimination.
- **Normalization:** Training images use `image / 127.5 - 1`; masks use `mask / 255`. Masks are spatial conditions, not class labels.

Mask conditioning is implemented in `training/networks_stylegan3.py` and `training/networks_stylegan2.py`. The gate controls feature contributions; it does not by itself guarantee alignment or prevent overfitting.

### Graded masks

`create_graded_masks.py` expands trace support into a Gaussian distance profile:

```text
intensity(d) = 255 * exp(-d^2 / (2 * sigma^2)), if d <= radius
intensity(d) = 0,                              otherwise
```

Here, `d` is distance in pixels from the nearest nonzero trace pixel. All nonzero source pixels are treated as foreground, so original intermediate coverage values are not preserved. This is a conditioning representation, not a physical model of coronal emission.

### Synthesis cutoff experiments

`train.py` exposes `--cutoff-start`, `--cutoff-end`, and `--cutoff-scale` to experiment with synthesis cutoff frequencies over a selected layer range. A scale of `1.0` is the baseline multiplier. These settings are experimental and are not guaranteed to improve loop quality.

## Repository guide

| File | Purpose |
| --- | --- |
| `run_local.sh` / `local_pipeline.py` | Portable single-GPU training followed by testing, with preflight checks |
| `local_utils.py` | Full pair validation, environment reporting, and checkpoint discovery |
| `train.py` | Configure and launch paired mask–image training |
| `training/dataset.py` | Load paired images and masks |
| `training/networks_stylegan3.py` | Generator, mask encoders, gates, and cutoff controls |
| `training/networks_stylegan2.py` | Includes the mask-conditioned discriminator |
| `training/loss.py` | Adversarial training and regularization |
| `training/training_loop.py` | Training, EMA, checkpoints, and previews |
| `create_graded_masks.py` | Create a separate dataset with graded masks |
| `test.py` | Generate EMA samples and mask/real/generated comparison panels |
| `run_stylegan3.sh` | Configurable Slurm launcher retaining the historical four-GPU settings |
| `run_cutoff_grid.sh` | Launch nine cutoff experiments sequentially |
| `test_gs.py` | Evaluate configured runs with shared masks and latent vectors |
| `compare_gs.py` | Assemble comparisons across configured experiments |
| `stack_test_results.py` | Stack individual comparison panels |
| `dnnlib/`, `torch_utils/`, `metrics/` | Supporting StyleGAN utilities |

## Single-run workflow

Use `run_local.sh` for one training run plus held-out image generation. It invokes `train.py` once, then calls `test.py` with the final checkpoint from that invocation. The existing OSC, grid-search, and comparison scripts are retained as research history.

| Profile | Dataset | Cutoff | Status |
| --- | --- | --- | --- |
| `baseline` (default) | Included original grayscale masks | L8–L11 ×1.0 | Settings from the previous README |
| `graded-r7` | Separately generated radius 7, sigma 1.5 masks | L9–L11 ×1.05 | Settings named in the previous hardcoded `test.py` checkpoint path |

Neither the repository nor the available conversation identifies a scientifically selected “final/best” configuration. These explicit profiles preserve both recorded choices without claiming they are equivalent. Both use StyleGAN3-T, one GPU, batch 4, microbatch 2, minibatch-std group 2, gamma 8, no augmentation, no inherited metrics, seed 0, and 100 kimg. Optional cutoff/batch/seed arguments are shown by `--help`.

## Environment

Use Linux and a suitable NVIDIA GPU. The Bash launcher also works from a Linux shell under WSL2, but that setup has not been tested here. CPU-only and Apple Silicon/MPS machines cannot execute this CUDA training pipeline.

[Upstream StyleGAN3](https://github.com/NVlabs/stylegan3#requirements) specifies high-end NVIDIA GPUs with at least 12 GB VRAM. Treat 12 GB as a candidate for testing this modified model, not a measured minimum; 24 GB gives more headroom. This branch has additional mask-conditioning layers. Exact VRAM use and runtime still require a GPU smoke test. The OSC request for four GPUs, 64 GB RAM, and eight CPU cores is an allocation, not a minimum requirement.

### What is known versus tested

- **Historical OSC launcher before portability cleanup:** `miniconda3/24.1.2-py310`, `cuda/12.4.1`, environment name `stylegan3_osc`. This records a Python 3.10 module and CUDA toolkit 12.4.1, not the installed Python patch, PyTorch build, CUDA runtime, GPU model, or package freeze. The OSC environment was not accessible in this task.
- **Local checks on 2026-12-23:** macOS arm64, Python 3.10.18, PyTorch 2.8.0 with no CUDA, NumPy 1.26.4, SciPy 1.15.3, Pillow 11.3.0, Click 8.2.1, psutil 7.1.0, requests 2.32.5, setuptools 78.1.1. This environment can check imports, data loading, CLI configuration, and orchestration; it does not validate CUDA compilation or GPU training.
- **`requirements.txt`:** dependency declarations with compatibility bounds, **not** an exported/tested OSC lockfile. `numpy<2` retains the older NumPy API/ABI family; `setuptools<82` retains `pkg_resources`, still imported by the upstream gradfix helpers ([removal notes](https://setuptools.pypa.io/en/latest/history.html#v82-0-0)). PyTorch is installed separately so pip does not silently select a CPU or incompatible CUDA build.

### Install on a GPU machine

```bash
git clone https://github.com/AliceYang312/StyleGAN3-Coronal-Loops.git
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

### Check, smoke test, then train once

```bash
# Environment/toolchain inventory; does not compile custom operations.
bash run_local.sh --check-only

# Decode all pairs and ask the real training CLI to validate the configuration.
bash run_local.sh --dry-run

# One real 1-kimg training run, final checkpoint reload, four held-out samples.
bash run_local.sh --smoke-test

# One full 100-kimg training run, then all held-out samples.
bash run_local.sh
```

The smoke test processes 1,000 real-image presentations, not just one batch. It exercises custom CUDA operation compilation, G/D forward/backward (including regularization), snapshot saving, and inference. It uses the same model capacity/resolution as the full run. First-time CUDA compilation may take time. Smoke-test outputs are not evidence of trained image quality.

If memory is insufficient, try `--batch-gpu 1 --mbstd-group 1 --test-batch 1`; this reduces the microbatch and changes the minibatch-std setting. It is not a guaranteed fit. To select a physical GPU, use `CUDA_VISIBLE_DEVICES=0 bash run_local.sh`.

The launcher locates code and default data relative to itself; explicit relative `--data`, `--test-data`, and `--outdir` paths are resolved from the caller's working directory. Set `PYTHON=/absolute/path/to/python` to select an interpreter explicitly. No Slurm, OSC paths, or automatic conda activation are used.

Each invocation creates an isolated directory under `training-runs/local/`. It saves `pipeline.json`, `environment.json`, and `requirements-observed.txt`, with the actual installed versions and command arguments. Training creates its numbered child under `training/`; testing writes to `test-results/`. Only a nonempty final snapshot from this invocation is selected, by numeric kimg. A failed training command or missing/incomplete checkpoint stops the pipeline before testing. Retrying creates a new run, not a resume.

## Dataset layout

```text
data_train_test_gray/
├── train/
│   ├── images/
│   │   ├── image_0.png
│   │   └── ...
│   └── masks/
│       ├── image_0.png
│       └── ...
└── test/
    ├── images/
    │   ├── image_136.png
    │   └── ...
    └── masks/
        ├── image_136.png
        └── ...
```

The included dataset contains aligned 8-bit grayscale (`L`) PNG image–mask pairs with matching filenames at 512 × 512. See `data_train_test_gray/README.md` and `manifest.json` for the supplied split and byte-level checksums. The local workflow decodes every file and rejects missing/orphan pairs, inconsistent dimensions, and non-grayscale inputs before training; the underlying historical loader alone would silently drop unmatched images.

`--data` and `--test-data` point to the individual split directories containing `images/` and `masks/`. To use another authorized dataset, pass both split paths to `run_local.sh`; the default uses the included data.

## Train from scratch

Example configuration based on the experiment runner, with the baseline cutoff multiplier:

```bash
python train.py \
  --outdir=./training-runs \
  --cfg=stylegan3-t \
  --data=./data_train_test_gray/train \
  --test-data=./data_train_test_gray/test \
  --gpus=1 \
  --batch=4 \
  --batch-gpu=2 \
  --mbstd-group=2 \
  --gamma=8 \
  --metrics=none \
  --aug=noaug \
  --kimg=100 \
  --tick=4 \
  --snap=10 \
  --seed=0 \
  --cutoff-start=8 \
  --cutoff-end=11 \
  --cutoff-scale=1.0
```

- Omitting `--resume` starts from scratch.
- `--kimg=100` means 100,000 real-image presentations, not 100 epochs or 100,000 optimizer steps.
- `--snap` is measured in ticks; `--tick` is measured in kimg.
- Spatial masks are handled automatically. Do not use `--cond=True`, which is rejected for this paired workflow.
- The current discriminator augmentation path transforms the image without synchronizing the mask. The example therefore uses `--aug=noaug` to preserve spatial correspondence. Paired geometric augmentation requires deliberate coordination.
- `--metrics=none` avoids invoking inherited metrics without first checking their suitability for this mask-conditioned grayscale pipeline.
- `--test-data` supplies preview pairs, not optimizer training batches. If these previews guide model selection, treat that split as validation and reserve independent data for final evaluation.

Use `python train.py --help` for available options. Adding `--dry-run` prints the configuration without starting optimization; it does not verify GPU execution.

Training creates numbered directories under `training-runs/`, including configuration, logs, previews, and `network-snapshot-*.pkl` checkpoints.

## Create and train with graded masks

```bash
python create_graded_masks.py \
  --source ./data_train_test_gray \
  --output ./data_graded_mask_r5_sigma2 \
  --radius 5 \
  --sigma 2
```

The script copies the original images and writes graded masks for both splits into a new dataset. It refuses to overwrite an existing output directory. To train with this representation, change both training and test paths to the new dataset's splits. Match the mask preprocessing used during training when evaluating a checkpoint.

### Run the recorded graded-r7 configuration once

```bash
python create_graded_masks.py \
  --source ./data_train_test_gray \
  --output ./data_graded_mask_r7_sigma1.5 \
  --radius 7 --sigma 1.5
bash run_local.sh --profile graded-r7 --dry-run
bash run_local.sh --profile graded-r7
```

Preprocessing is explicit: the profile chooses the graded dataset path and cutoff values but does not regenerate or overwrite masks. Do not apply graded preprocessing twice. When overriding dataset paths, the caller must ensure their preprocessing matches the selected experiment.

## Generate and visualize test results

The local pipeline does this automatically. To test a trusted checkpoint separately:

```bash
python test.py \
  --network /path/to/network-snapshot-000100.pkl \
  --test-data ./data_train_test_gray/test \
  --outdir ./test-results \
  --batch-gpu 2 --seed 0
```

Use the same mask preprocessing as training. The output directory must be new or empty. `test.py` loads `G_ema`, prints learned mask gates, and processes every held-out pair exactly once in sorted filename order. `--max-samples N` limits this for smoke tests. The former fixed preview grid could repeat/subsample examples; this CLI enumerates them instead. Real images are references, never generator inputs.

Outputs include `test_masks.png`, `test_reals.png`, `test_fakes.png`, individual `generated/` images, and `comparisons/` panels labelled `MASK | REAL | FAKE`. `test_options.json` maps source filenames to outputs; `latents.npy` stores the actual latent vectors. Latents use a seeded CPU RNG so they do not change with inference batch size; they differ from the old script's CUDA RNG stream. This is visual generation/testing, not a quantitative FID/KID or physical-validity evaluation. Only load trusted pickle checkpoints.

## Cutoff grid search and comparisons

```bash
bash run_cutoff_grid.sh
```

The script runs nine experiments: start layers 8, 9, or 10; end layer 11; cutoff scales 1.05, 1.10, or 1.15. Each uses the training settings recorded in the shell script. It continues after individual failures and prints a completion summary.

To evaluate selected models, create a JSON object mapping model labels to actual checkpoint files. Paths in this file are resolved relative to the JSON file's directory, so the configuration can move with your experiments. For example, save `models.json` in the repository root and replace these placeholders with your actual checkpoint paths:

```json
{
  "L8-L11_x1.05": "training-runs/YOUR_L8_RUN/network-snapshot-000100.pkl",
  "L9-L11_x1.05": "training-runs/YOUR_L9_RUN/network-snapshot-000100.pkl"
}
```

Select only models you intend to compare; there is no requirement to have all nine. No script assumes the original machine's experiment numbers. Use trusted local pickle checkpoints and the same mask preprocessing as training.

```bash
python test_gs.py --models-json models.json --dry-run
python test_gs.py --models-json models.json --test-data data_train_test_gray/test --outdir test_from_models
python compare_gs.py --results-dir test_from_models --outdir grid_search_comparisons
python stack_test_results.py --input-dir test_from_models/L9-L11_x1.05/comparisons
```

`test_gs.py` retains shared latent vectors, held-out masks, and SSIM comparisons. It records the selected paths in `models_used.json`. `--dry-run` checks paths and paired data without unpickling or using CUDA. Real evaluation requires a new/empty output directory. Visualization grids pad unused cells when the sample count is not divisible by four; no padding samples enter SSIM. SSIM is not proof of physical realism or loop connectivity.

`compare_gs.py` discovers model subdirectories and matching sample indices, accepts both `sample_000.png` and `sample_0000.png`, and reads the panel resolution. Use `--models NAME ...` to select/reorder rows. It uses portable font names with a built-in fallback; an optional `--font` selects your font.

## Portable paths and auxiliary scripts

Default data/output paths are anchored to each script's repository directory. Explicit relative CLI paths are relative to the directory from which you invoke the command; `~` is expanded. The exception is checkpoint paths inside `--models-json`, which are relative to that JSON file. Missing inputs produce an explicit error instead of silently choosing another run.

| Script | Path options |
| --- | --- |
| `test.py` | Required `--network`, `--test-data`, `--outdir`; no personal paths |
| `test_gs.py` | Required `--models-json`; optional `--test-data`, `--outdir` |
| `compare_gs.py` | `--results-dir`, `--outdir`, optional `--font` |
| `stack_test_results.py` | Required `--input-dir`; optional `--output` (default: beside the input) |
| `check_alpha.py` | Required `--network`; inspection uses CPU |
| `histogram_equalization.py` | Required `--input`; optional `--output` (default: beside the input) |
| `check_data_leakage.py` | `--data-root` (default: included dataset); missing/empty splits fail |
| `create_graded_masks.py` | `--source`, `--output`; defaults are relative to the repository |
| `run_cutoff_grid.sh` | Environment overrides `PYTHON`, `TRAIN_DATA`, `TEST_DATA`, `OUTDIR`; forwards training CLI options |
| `run_stylegan3.sh` | Same overrides plus `REPO_DIR`, `GPUS`; forwards training CLI options |

Examples:

```bash
python check_alpha.py --network /path/to/chosen-checkpoint.pkl
python histogram_equalization.py --input /path/to/test_fakes.png
python check_data_leakage.py --data-root /path/to/data_train_test_gray
PYTHON=/path/to/python bash run_cutoff_grid.sh --dry-run
```

The Slurm launcher no longer loads OSC-specific modules or activates a named conda environment. Activate the desired Python/CUDA environment before submission and specify your own scheduler account/partition using `sbatch` options. Submit from the repository root, or export an absolute `REPO_DIR`. Slurm copies scripts into a spool directory, so this launcher uses `SLURM_SUBMIT_DIR` there instead of treating the spool directory as the repository. The historical four-GPU/300-kimg defaults remain; the launcher now includes the required test split. Use `run_local.sh` for the single-GPU training-plus-testing workflow.

`train.py`, `calc_metrics.py`, and `legacy.py` already expose input/output paths. A copied checkpoint may contain its original dataset path: `calc_metrics.py` now reports an unavailable saved path and requests `--data` explicitly. This path check does not validate the inherited metrics for the paired-mask workflow; the maintained training pipeline continues to use `--metrics=none`.

## Reproducibility and limitations

- Keep checkpoint, dataset split, mask preprocessing, seed, cutoff settings, and environment versions with each result.
- Use the same masks and latent vectors for comparisons between models.
- The training dataset is small; memorization and generalization require explicit evaluation.
- Mask encoders, gates, graded masks, and frequency changes are experimental. None guarantees smooth or correctly aligned loops.
- A Dice-style auxiliary loss exists in `training/loss.py` but defaults to zero; the example above does not enable it.
- Use the paired StyleGAN3 workflow documented here. Inherited CLI choices do not establish that every upstream configuration works with these modifications.

## References and attribution

This project builds on NVIDIA's StyleGAN3 implementation:

- Karras et al., **Alias-Free Generative Adversarial Networks**, NeurIPS 2021. [Paper](https://arxiv.org/abs/2106.12423)
- [Official NVIDIA StyleGAN3 repository](https://github.com/NVlabs/stylegan3)

Upstream NVIDIA copyright and license terms apply to the incorporated code. Preserve its notices and consult the [upstream license](https://github.com/NVlabs/stylegan3/blob/main/LICENSE.txt); this README does not grant a separate license for that code.

The approved original dataset is tracked. Generated graded datasets, model checkpoints, and experiment outputs remain excluded through `.gitignore`. The scheduler and research helpers now accept configurable paths; use `run_local.sh` for the maintained single-run local workflow. See [validation notes](docs/local-validation.md) for completed checks and remaining GPU validation.
