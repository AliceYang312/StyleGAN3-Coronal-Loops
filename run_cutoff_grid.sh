#!/bin/bash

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
          --snap=10 \
          --seed=0 \
          --cutoff-start="$START" \
          --cutoff-end=11 \
          --cutoff-scale="$SCALE"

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