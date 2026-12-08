#!/bin/bash
#SBATCH --job-name=3dgs
#SBATCH --output=/home/mvohman/gaussian-splatting/logs/3dgs_%j.out
#SBATCH --error=/home/mvohman/gaussian-splatting/logs/3dgs_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --account=upftfg45_normal
#SBATCH --qos=normal
#SBATCH --time=01:00:00

set -eo pipefail

REPO_DIR=/home/mvohman/gaussian-splatting
SCENE_DIR=$REPO_DIR/datasets/tandt/train
OUT_DIR=/home/mvohman/TFG/results/3dgs_train_${SLURM_JOB_ID}
ITERATIONS=30000

module load conda_25
module load gcc/14.3.0
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
conda activate 3dgs
set -u

cd "$REPO_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

# 1) COLMAP (skipped if sparse reconstruction already exists)
if [ ! -d "$SCENE_DIR/sparse/0" ]; then
    echo "[1/4] Running COLMAP via convert.py"
    python convert.py -s "$SCENE_DIR"
else
    echo "[1/4] COLMAP output found, skipping"
fi

# 2) Train (--eval holds out test views so metrics are meaningful)
echo "[2/4] Training"
python train.py \
    -s "$SCENE_DIR" \
    -m "$OUT_DIR" \
    --iterations "$ITERATIONS" \
    --save_iterations 7000 "$ITERATIONS" \
    --eval

# 3) Render train/test views to images
echo "[3/4] Rendering"
python render.py -m "$OUT_DIR"

# 4) PSNR / SSIM / LPIPS
echo "[4/4] Metrics"
python metrics.py -m "$OUT_DIR"

# Optional: stitch test renders into a video for quick viewing
if command -v ffmpeg >/dev/null 2>&1; then
    R="$OUT_DIR/test/ours_${ITERATIONS}/renders"
    [ -d "$R" ] && ffmpeg -y -framerate 10 -pattern_type glob -i "$R/*.png" \
        -c:v libx264 -pix_fmt yuv420p "$OUT_DIR/test_renders.mp4" || true
fi

echo "Done. Splat file: $OUT_DIR/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"