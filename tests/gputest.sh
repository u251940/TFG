#!/bin/bash
#SBATCH --job-name=gputest
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --account=upftfg45_normal
#SBATCH --qos=normal

module load conda_25
source $(conda info --base)/etc/profile.d/conda.sh
conda activate tfg

nvidia-smi
python -c "import torch; print('cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"