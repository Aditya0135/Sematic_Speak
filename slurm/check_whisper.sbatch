#!/bin/bash
#SBATCH --job-name=whisper-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -e
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate whisper

cd "$SLURM_SUBMIT_DIR"
python -u scripts/check_whisper.py "$@"
