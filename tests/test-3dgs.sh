#!/bin/bash
#SBATCH --job-name=3dgs-test
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --account=upftfg45_normal
#SBATCH --qos=normal
#SBATCH --output=logs/3dgs-test-%j.out

module load conda_25
module load gcc/14.3.0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate 3dgs

nvidia-smi --query-gpu=name,driver_version --format=csv
python - << 'EOF'
import torch, diff_gaussian_rasterization, simple_knn
from simple_knn._C import distCUDA2
print("cuda available:", torch.cuda.is_available())
pts = torch.rand(1000, 3, device="cuda")
print("simple_knn ok:", distCUDA2(pts).shape)
EOF