# StyleGAN3 for Mask-Conditioned Coronal Loop Image Synthesis

Research code for generating grayscale solar coronal images from loop-tracing masks and random latent vectors. This project adapts NVIDIA's StyleGAN3 with spatial mask conditioning and provides scripts for graded-mask preprocessing, synthesis-frequency experiments, and visual evaluation.

The experiments use training from scratch. Datasets, trained checkpoints, and generated results are not included in this repository.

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
| `train.py` | Configure and launch paired mask–image training |
| `training/dataset.py` | Load paired images and masks |
| `training/networks_stylegan3.py` | Generator, mask encoders, gates, and cutoff controls |
| `training/networks_stylegan2.py` | Includes the mask-conditioned discriminator |
| `training/loss.py` | Adversarial training and regularization |
| `training/training_loop.py` | Training, EMA, checkpoints, and previews |
| `create_graded_masks.py` | Create a separate dataset with graded masks |
| `test.py` | Generate EMA samples and mask/real/generated comparison panels |
| `run_cutoff_grid.sh` | Launch nine cutoff experiments sequentially |
| `test_gs.py` | Evaluate configured runs with shared masks and latent vectors |
| `compare_gs.py` | Assemble comparisons across configured experiments |
| `stack_test_results.py` | Stack individual comparison panels |
| `dnnlib/`, `torch_utils/`, `metrics/` | Supporting StyleGAN utilities |

## Environment

Use Linux with an NVIDIA GPU, a compatible NVIDIA driver, CUDA-enabled PyTorch, and a CUDA toolkit/compiler suitable for building StyleGAN3's custom operations. Follow the [upstream StyleGAN3 setup guidance](https://github.com/NVlabs/stylegan3#requirements) for the underlying runtime.

This repository currently does not provide a pinned environment or requirements file. Use the working research environment where available; an exact dependency specification is needed for full reproducibility. In addition to the upstream dependencies, the experiment scripts use SciPy, Pillow, NumPy, and scikit-image.

```bash
git clone https://github.com/AliceYang312/StyleGAN3-Coronal-Loops.git
cd StyleGAN3-Coronal-Loops
```

Activate your configured Python environment before running the commands below. Commands are executed from the repository root.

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

Use aligned grayscale image–mask pairs with matching filenames, spatial dimensions, and train/test resolution. The paired loader keeps images with matching masks; check pair completeness before training. The graded-mask utility explicitly validates matching PNG filenames.

`--data` and `--test-data` point to the individual split directories containing `images/` and `masks/`. Data must be supplied separately.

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

## Generate and visualize test results

`test.py` currently uses editable constants rather than command-line arguments. Set these near the top of the file:

```python
NETWORK_PKL = "/path/to/run/network-snapshot-000100.pkl"
TEST_DATA = "/path/to/data_train_test_gray/test"
OUTDIR = "/path/to/test_results"
COMPARISON_DIR = os.path.join(OUTDIR, "comparisons")
BATCH_GPU = 4
SEED = 0
```

Also change the experiment-specific filename assigned to `fake_grid_path` if needed. Then run:

```bash
python test.py
```

The script loads `G_ema`, prints learned mask-conditioning gate values, and generates from latent vectors and masks. Real test images are loaded for reference panels but are not inputs to the generator. Outputs include mask and real grids, a generated-image grid, and individual `MASK | REAL | FAKE` panels.

The snapshot-grid helper can repeat or subsample dataset entries to fill its layout. Use `test_gs.py` when comparing the explicitly enumerated test samples across configured runs. Use separate output directories to avoid overwriting previous results.

## Cutoff grid search and comparisons

```bash
bash run_cutoff_grid.sh
```

The script runs nine experiments: start layers 8, 9, or 10; end layer 11; cutoff scales 1.05, 1.10, or 1.15. Each uses the training settings recorded in the shell script. It continues after individual failures and prints a completion summary.

Before evaluating, edit the local paths and model mapping in `test_gs.py`; the checked-in paths refer to the original lab machine. The script uses shared latent vectors and masks across runs and reports SSIM-based comparisons. SSIM is a reference similarity measure, not proof of loop connectivity, physical realism, or sample diversity.

```bash
python test_gs.py
python compare_gs.py
python stack_test_results.py
```

Configure the input/output paths in each comparison script before running it. These helpers are research scripts, not a portable command-line pipeline.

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

Datasets, model checkpoints, and generated experiment outputs are excluded from version control through `.gitignore`.
