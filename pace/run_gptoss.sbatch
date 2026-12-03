#!/bin/bash
#SBATCH --job-name=convai-gptoss
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=run-gptoss-%j.log
#
# Second model: the same experiment as run_min.sbatch with openai/gpt-oss-20b.
# Only the model changes. Prompts, detector (v2.1), tasks, tools, seeds, max_tokens,
# and the 20-turn limit are the code of the Llama main run (commit ef025fc).
# Two things change with the model and cannot stay the same:
#   * Chat format: gpt-oss uses its built-in format (vLLM parser "openai").
#     The Llama JSON template is not used.
#   * Sampling: still the model's defaults (no temperature is sent). gpt-oss sets none
#     in generation_config.json, so vLLM uses temperature 1.0 and top-p 1.0.
#
# ONE-TIME DOWNLOAD on a login node, about 13.8 GB into scratch. The two ignore
# patterns skip two extra copies of the same weights (about 27.6 GB):
#   source ~/miniconda3/etc/profile.d/conda.sh && conda activate ~/scratch/vllm-env
#   HF_HOME=~/scratch/hf_cache python -c "from huggingface_hub import snapshot_download; \
#     print(snapshot_download('openai/gpt-oss-20b', ignore_patterns=['original/*', 'metal/*']))"
#
# TO SUBMIT EVERYTHING AT ONCE (check run, then the test set in 6 parts): pace/submit_gptoss_all.sh
#
# STEP 1, check run on the development set (the default): 24 tasks x 4 conditions x 1 rep
# = 96 episodes. Submit from the repository folder on PACE:   sbatch pace/run_gptoss.sbatch
# Worst case this uses 1.5 GPU-hours (the time limit above).
# STEP 2, main run on the test set, only after the check run has been reviewed:
#   sbatch --time=HH:MM:SS --export=ALL,TASKS=tasks_test.jsonl,REPS=3,OUT=results/main-gpt-oss-20b.jsonl pace/run_gptoss.sbatch
# If a job is cut off, submit the same command again: finished episodes are skipped.
# Change OUT whenever the code or a setting changes, or old and new episodes mix in one file.

set -u
MODEL="openai/gpt-oss-20b"
MODEL_CACHE="models--openai--gpt-oss-20b"
OUT="${OUT:-results/pilot-gpt-oss-20b.jsonl}"
REPS="${REPS:-1}"
TASKS="${TASKS:-tasks_dev.jsonl}"
ENV_DIR="$HOME/scratch/vllm-env"
PORT=$((20000 + SLURM_JOB_ID % 10000))
VLLM_LOG="run-gptoss-${SLURM_JOB_ID}-vllm.log"

cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$HOME/scratch/hf_cache"
export HF_HUB_OFFLINE=1   # use the cached model only; fail fast instead of downloading

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"

# Stop at once if the model is missing or only partly downloaded (3 weight files expected).
SNAPSHOT_DIR=$(ls -d "$HF_HOME/hub/$MODEL_CACHE/snapshots/"* 2>/dev/null | head -n 1)
SHARDS=$(ls "$SNAPSHOT_DIR"/model-*-of-00002.safetensors 2>/dev/null | wc -l)
if [ -z "$SNAPSHOT_DIR" ] || [ "$SHARDS" -ne 3 ]; then
    echo "model not found or incomplete in $HF_HOME/hub/$MODEL_CACHE (weight files: $SHARDS of 3)."
    echo "Download it first, see the top of pace/run_gptoss.sbatch."
    exit 1
fi

echo "node: $(hostname)   port: $PORT   date: $(date)"
echo "code commit: $(git rev-parse HEAD)"
echo "vllm: $(python -c 'import vllm; print(vllm.__version__)')"
echo "model snapshot: $(basename "$SNAPSHOT_DIR")"
echo "model generation_config.json: $(tr -d '\n' < "$SNAPSHOT_DIR/generation_config.json")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --enable-auto-tool-choice --tool-call-parser openai \
    --max-model-len 8192 > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT   # never leave the server running

# Wait for the server (at most 15 minutes). Stop at once if vLLM dies.
READY=0
for i in $(seq 1 180); do
    if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then
        READY=1
        echo "server ready after about $((i * 5)) seconds"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        break
    fi
    sleep 5
done
if [ "$READY" -ne 1 ]; then
    echo "vLLM did not start. Last lines of $VLLM_LOG:"
    tail -n 40 "$VLLM_LOG"
    exit 1
fi
echo "sampling settings reported by vLLM:"
grep -i -E "sampling param|generation config" "$VLLM_LOG" | head -n 5

python run.py --base-url "http://127.0.0.1:$PORT" --model "$MODEL" \
    --tasks "$TASKS" --reps "$REPS" --out "$OUT"
STATUS=$?
echo "finished with status $STATUS at $(date)"
exit $STATUS
