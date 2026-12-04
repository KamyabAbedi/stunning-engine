#!/bin/bash
# Download model weights to nlp-data on a CPU node (never inside a GPU job).
# usage: sbatch scripts/download_models.sbatch <hf-id> [<hf-id> ...]

#SBATCH --job-name=hf-download
#SBATCH --partition=p_low
#SBATCH --nodelist=dgx1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=0-06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/mnt/nlp-data/home/users/%u/logs/%x-%j.out

set -euo pipefail
export NLP=/mnt/nlp-data/home/users/$USER
export HF_HOME=$NLP/hf_cache
export UV_CACHE_DIR=$NLP/uv_cache
export UV_PYTHON_INSTALL_DIR=$NLP/uv_python
export HF_HUB_DISABLE_XET=1         # plain HTTP downloads; xet was very slow on this network
export PATH="$HOME/.local/bin:$PATH"

for model in "$@"; do
  echo "=== $(date '+%F %T') downloading $model"
  uvx --from huggingface_hub hf download "$model"
done
echo "=== $(date '+%F %T') done"; du -sh "$HF_HOME"