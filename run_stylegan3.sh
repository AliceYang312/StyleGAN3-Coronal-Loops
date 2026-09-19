#!/bin/bash
#SBATCH --account=PCS0218
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=stylegan3_cd_4gpu
#SBATCH --output=slurm-%j.out

module purge
module load miniconda3/24.1.2-py310
module load cuda/12.4.1

conda activate stylegan3_osc
cd /fs/scratch/PCS0218/xingyy/StyleGAN3_CD

echo "===== JOB INFO ====="
echo "Hostname: $(hostname)"
echo "Start time: $(date)"
echo "Working dir: $(pwd)"
nvidia-smi

python - <<'EOF'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"device {i}:", torch.cuda.get_device_name(i))
EOF

python train.py \
  --outdir=./training-runs \
  --cfg=stylegan3-t \
  --data=./data_train_test_gray/train \
  --gpus=4 \
  --batch=4 \
  --mbstd-group=1 \
  --gamma=8 \
  --metrics=none \
  --aug=noaug \
  --kimg=300 \
  --snap=10