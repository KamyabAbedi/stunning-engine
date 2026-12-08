#!/bin/bash
# Run the VLM follower task for one model on one H100.
#
# usage:  sbatch scripts/run_vlm.sbatch <model-key> [run-vlm options]
#   smoke: sbatch --time=0-00:40:00 scripts/run_vlm.sbatch qwen3_5_9b --pilot --limit 2
#   pilot: sbatch --time=0-01:30:00 scripts/run_vlm.sbatch qwen3_5_9b --pilot
#   full:  sbatch --time=0-06:00:00 scripts/run_vlm.sbatch qwen3_5_9b
#
# p_low jobs can be preempted; Slurm requeues them and run-vlm skips finished tasks.

#SBATCH --job-name=code-replies
#SBATCH --partition=p_low
#SBATCH --nodelist=dgx-h100-em2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/mnt/nlp-data/home/users/%u/logs/%x-%j.out
#SBATCH --error=/mnt/nlp-data/home/users/%u/logs/%x-%j.err


set -euo pipefail
MODEL_KEY=${1:?usage: sbatch scripts/run_vlm.sbatch <model-key> [run-vlm options]}
shift

export NLP=/mnt/nlp-data/home/users/$USER
export HF_HOME=$NLP/hf_cache
export UV_CACHE_DIR=$NLP/uv_cache
export UV_PYTHON_INSTALL_DIR=$NLP/uv_python
export HF_HUB_OFFLINE=1        # weights are downloaded beforehand, never inside a GPU job
export USE_HUB_KERNELS=NO      # no kernel downloads from the Hub; use built-in PyTorch layers
export PATH="$HOME/.local/bin:$PATH"

cd "$NLP/presup-maptask"
# Copy the model to the node's local disk: loading straight from network storage is too slow.
read -r HF_ID REVISION < <(uv run --no-sync python -c "import tomllib; c = tomllib.load(open('configs/coders.toml','rb'))['$MODEL_KEY']; print(c['hf_id'], c['revision'])")
MODEL_DIR="models--${HF_ID//\//--}"
LOCAL_HUB=/tmp/$USER/hf_hub
mkdir -p "$LOCAL_HUB"
df -h /tmp | tail -1
echo "=== $(date '+%T') copying $MODEL_DIR to local disk"
mkdir -p "$LOCAL_HUB/$MODEL_DIR/snapshots"
cp -rL "$HF_HOME/hub/$MODEL_DIR/snapshots/$REVISION" "$LOCAL_HUB/$MODEL_DIR/snapshots/"
echo "=== $(date '+%T') copy done ($(du -sh "$LOCAL_HUB/$MODEL_DIR" | cut -f1))"
export HF_HUB_CACHE=$LOCAL_HUB
trap 'rm -rf "$LOCAL_HUB/$MODEL_DIR"' EXIT
echo "=== $(date '+%F %T') host=$(hostname) job=$SLURM_JOB_ID restarts=${SLURM_RESTART_COUNT:-0} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --no-sync: use the environment installed once with `uv sync --group gpu`
uv run --no-sync code-replies --coder-key "$MODEL_KEY" "$@"
echo "=== $(date '+%F %T') done"