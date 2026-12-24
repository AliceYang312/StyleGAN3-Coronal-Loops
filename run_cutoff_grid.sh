#!/usr/bin/env bash
set -uo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'HELP'
Usage: bash run_cutoff_grid.sh [train.py options]
Run the historical nine configurations. Use --dry-run to validate without training.
Overrides: PYTHON, TRAIN_DATA, TEST_DATA, OUTDIR.
Default code/data/output paths are relative to this script, independent of your cwd.
HELP
    exit 0
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================
# StyleGAN3 cutoff-frequency grid search
#
# Layer ranges:
#   L8-L11
#   L9-L11
#   L10-L11
#
# Cutoff scales:
#   1.05
#   1.10
#   1.15
#
# Total: 9 experiments
# ============================================================

START_LAYERS=(8 9 10)
SCALES=(1.05 1.10 1.15)

FAILED_RUNS=()
SUCCESSFUL_RUNS=()

echo
echo "============================================================"
echo "Starting StyleGAN3 cutoff grid search"
echo "Total experiments: 9"
echo "============================================================"
echo


for START in "${START_LAYERS[@]}"
do
    for SCALE in "${SCALES[@]}"
    do

        EXPERIMENT="L${START}-L11_x${SCALE}"

        echo
        echo "============================================================"
        echo "Starting experiment: ${EXPERIMENT}"
        echo "Modified layers:     L${START}-L11"
        echo "Cutoff scale:        ${SCALE}"
        echo "============================================================"
        echo

        "${PYTHON:-python}" "$SCRIPT_DIR/train.py" \
          --outdir="${OUTDIR:-$SCRIPT_DIR/training-runs}" \
          --cfg=stylegan3-t \
          --data="${TRAIN_DATA:-$SCRIPT_DIR/data_train_test_gray/train}" \
          --test-data="${TEST_DATA:-$SCRIPT_DIR/data_train_test_gray/test}" \
          --gpus=1 \
          --batch=4 \
          --batch-gpu=2 \
          --mbstd-group=2 \
          --gamma=8 \
          --metrics=none \
          --aug=noaug \
          --kimg=100 \
          --snap=10 \
          --seed=0 \
          --cutoff-start="$START" \
          --cutoff-end=11 \
          --cutoff-scale="$SCALE" \
          "$@"

        EXIT_CODE=$?

        if [ $EXIT_CODE -eq 0 ]; then

            SUCCESSFUL_RUNS+=("$EXPERIMENT")

            echo
            echo "------------------------------------------------------------"
            echo "SUCCESS: ${EXPERIMENT}"
            echo "------------------------------------------------------------"

        else

            FAILED_RUNS+=("$EXPERIMENT")

            echo
            echo "------------------------------------------------------------"
            echo "FAILED: ${EXPERIMENT}"
            echo "Exit code: ${EXIT_CODE}"
            echo "Continuing to next experiment..."
            echo "------------------------------------------------------------"

        fi

    done
done


echo
echo
echo "============================================================"
echo "GRID SEARCH COMPLETE"
echo "============================================================"

echo
echo "Successful experiments:"
echo "------------------------------------------------------------"

if [ ${#SUCCESSFUL_RUNS[@]} -eq 0 ]; then
    echo "None"
else
    for RUN in "${SUCCESSFUL_RUNS[@]}"
    do
        echo "  $RUN"
    done
fi


echo
echo "Failed experiments:"
echo "------------------------------------------------------------"

if [ ${#FAILED_RUNS[@]} -eq 0 ]; then
    echo "None"
else
    for RUN in "${FAILED_RUNS[@]}"
    do
        echo "  $RUN"
    done
fi

echo
echo "============================================================"
echo "Finished."
echo "============================================================"

# Continue all experiments but report failure to the calling shell.
if [ ${#FAILED_RUNS[@]} -gt 0 ]; then
    exit 1
fi
