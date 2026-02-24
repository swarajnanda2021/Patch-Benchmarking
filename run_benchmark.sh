#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=256G
#SBATCH --partition=gpu
#SBATCH --time=5-00:00:00
#SBATCH --job-name=benchmark
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ssl-v1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -m benchmarking.src.main \
    --cluster_config "${SCRIPT_DIR}/cluster.yaml" \
    --runs_config "${SCRIPT_DIR}/runs.yaml" \
    "$@"
