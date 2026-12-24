#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=stylegan3_cd_4gpu
#SBATCH --output=slurm-%j.out

# Historical four-GPU training settings; activate your environment before sbatch.
# Supply your cluster account/partition using sbatch options, not a lab-specific ID.
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'HELP'
Usage: bash run_stylegan3.sh [train.py options]
For Slurm, submit from the repository root, or export REPO_DIR=/path/to/repo.
Activate a configured Python/CUDA environment before submitting.
Overrides: PYTHON, REPO_DIR, TRAIN_DATA, TEST_DATA, OUTDIR, GPUS.
Defaults preserve the historical 4-GPU, 300-kimg run. --dry-run checks config only.
For one local GPU plus automatic testing, use run_local.sh instead.
HELP
    exit 0
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Slurm copies a batch script to a spool directory; use its submit directory there.
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}}"
if [[ ! -f "$REPO_DIR/train.py" ]]; then
    printf 'Cannot find train.py in %s. Set REPO_DIR to the repository root.\n' "$REPO_DIR" >&2
    exit 1
fi
exec "${PYTHON:-python}" "$REPO_DIR/train.py" \
  --outdir="${OUTDIR:-$REPO_DIR/training-runs}" \
  --cfg=stylegan3-t \
  --data="${TRAIN_DATA:-$REPO_DIR/data_train_test_gray/train}" \
  --test-data="${TEST_DATA:-$REPO_DIR/data_train_test_gray/test}" \
  --gpus="${GPUS:-4}" \
  --batch=4 \
  --mbstd-group=1 \
  --gamma=8 \
  --metrics=none \
  --aug=noaug \
  --kimg=300 \
  --snap=10 \
  "$@"
