# Local workflow validation — 2026-12-23

Base reviewed: GitHub `main`, commit `510a70b8e2fbbeea0036d4a0f6be55f604628897`.

## Scripts and profiles

The maintained single-run path is `run_local.sh` → `local_pipeline.py` → `train.py` → `test.py`, using the existing `training/`, `torch_utils/`, `dnnlib/`, and `metrics/` modules. `create_graded_masks.py` is an optional preprocessing step.

Default baseline: StyleGAN3-T, one GPU, batch 4, batch-gpu 2, mbstd-group 2, gamma 8, noaug, metrics none, 100 kimg, tick 4, snap 10, seed 0, cutoff L8–L11 ×1.0. The alternate `graded-r7` profile records the old test checkpoint's radius 7 / sigma 1.5 and L9–L11 ×1.05. The maintainer subsequently confirmed the screenshot baseline as the configuration for the public single-run README; this selection does not assert scientific superiority.

The model/loss implementations and experiment settings were preserved. The subsequent portability pass below parameterizes the scheduler/research scripts and preprocess defaults.

## Dataset checks

- User-supplied actual PNGs were copied byte-for-byte after explicit authorization to publish the entire dataset.
- 136 train pairs + 16 held-out pairs; 304 PNG files; 22,670,741 bytes of PNG data.
- Every PNG decoded successfully as 512 × 512 8-bit grayscale. No missing/orphan pairs or empty masks were found.
- Source and copied bytes matched. `data_train_test_gray/manifest.json` records each path, size, and SHA-256 checksum.
- No byte-identical image files crossed the supplied train/test split. Near-duplicates and temporal/observational leakage were not assessed.
- The actual supplied data were used for the CLI/dataset checks. No fabricated dataset or model weights were published.

## Environment checks

Observed local interpreter: Python 3.10.18 on macOS arm64, PyTorch 2.8.0 (`torch.version.cuda=None`, CUDA unavailable), NumPy 1.26.4, SciPy 1.15.3, Pillow 11.3.0, Click 8.2.1, psutil 7.1.0, requests 2.32.5, setuptools 78.1.1.

The original OSC script at the base commit records `miniconda3/24.1.2-py310` and `cuda/12.4.1`; its live conda environment was not accessible. No exact OSC package versions are asserted. The README's PyTorch 2.5.1/cu124 command is an official published installation candidate, not a GPU-tested lockfile.

## Completed checks

- `bash -n run_local.sh` and Python compilation of the new/edited entry points.
- `test.py --help` and import without loading checkpoints or creating outputs.
- Real `train.py --dry-run` on the complete included baseline data.
- Actual graded-mask preprocessing with radius 7 / sigma 1.5, followed by the real graded-profile training dry-run. Derived data remain ignored.
- Launch from outside the repository with a repository path containing spaces.
- Invalid microbatch configuration fails before training.
- `python -m unittest discover -s tests -v`: **12 tests passed**, covering the actual dataset, missing pairs/resolution mismatch, numeric checkpoint ordering, incomplete/empty/ambiguous checkpoints, isolation from stale runs, training and inference failure propagation, and smoke-test arguments.
- `--check-only` and `--smoke-test` exit nonzero with an explicit CUDA-unavailable error on this Mac, without creating a training run.
- `git diff --check` passed.

Orchestration unit tests stub the external train/test commands and use opaque temporary checkpoint placeholders that are never unpickled. They establish command wiring and failure handling only; they do not establish training or inference success.

## Still required on NVIDIA hardware

```bash
bash run_local.sh --check-only
bash run_local.sh --smoke-test
bash run_local.sh
```

CUDA extension compilation, actual G/D optimization, checkpoint reload into CUDA, inference output rendering, GPU memory usage, runtime, and full training quality remain unverified. A successful GPU run saves its actual environment and command manifest. The smoke run is 1 kimg and four held-out generated samples; the full default run is 100 kimg and all held-out samples. These are separate invocations, each starting from scratch.

## Follow-up: portable paths across research helpers

Audited all Python and shell scripts. `test.py` already uses explicit CLI paths. Replaced personal workstation/OSC paths and fixed old experiment IDs in `test_gs.py`, `compare_gs.py`, `stack_test_results.py`, `check_alpha.py`, `check_data_leakage.py`, `histogram_equalization.py`, and the scheduler launcher. Preprocessing and grid-runner defaults now resolve from the repository rather than the caller's current directory. `calc_metrics.py` gives an explicit `--data` instruction when a checkpoint's saved dataset path is unavailable.

The grid evaluator takes a user-selected checkpoint manifest, resolves its relative paths from the manifest's directory, and can validate paths/data without CUDA. The comparison helper discovers matching sample indices instead of requiring nine particular folder names. Existing model, loss, and SSIM calculations are unchanged. The Slurm wrapper retains four-GPU/300-kimg settings, accepts environment overrides, and uses `SLURM_SUBMIT_DIR` when Slurm runs its spooled copy; the user supplies the cluster account and activated environment.

Validation for this follow-up:

- **20 CPU tests passed** (the original 12 plus 8 portability tests).
- All helper `--help` commands work from outside the repository.
- Relative manifest paths work when both directories and checkpoint filenames contain spaces; invalid/missing paths fail explicitly.
- The grid evaluator's dry-run validates the actual included held-out data without loading the temporary checkpoint-discovery fixture.
- Stacking, histogram equalization, and model-panel comparison execute with paths containing spaces. Temporary layout fixtures use an existing sample, are cleaned up, and are not published as generated GAN outputs.
- Missing audit directories fail before any misleading `PASS` result.
- A simulated Slurm spool copy resolves the real repository via `SLURM_SUBMIT_DIR` and completes the real training CLI dry-run. No scheduler job was submitted.
- All nine configurations in `run_cutoff_grid.sh --dry-run` passed from an external working directory.
- Python/Bash syntax checks and `git diff --check` passed; no personal workstation/OSC directory or old numbered-run path remains in executable source.

CUDA execution and real scheduler submission remain unverified. No newly generated model weights or scientific results are asserted by these path checks.

## README focused on one full run

The maintainer explicitly selected the screenshot baseline: original masks, cutoff L8–L11 ×1.0, one GPU, batch 4 / microbatch 2 / minibatch-std group 2, gamma 8, no augmentation, no inherited metrics, 100 kimg, tick 4, snap 10, seed 0. The main README now gives `bash run_local.sh` as its only training invocation; it automatically runs held-out inference afterwards. Optional smoke tests, environment history, graded-mask experiments, scheduler helpers, and grid-search instructions are kept in separate reference documents. No training code/defaults changed in this documentation cleanup.
