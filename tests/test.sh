#!/bin/bash
#SBATCH --job-name=test
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G

echo "Running on: $(hostname)"
date
sleep 20
echo "Done"