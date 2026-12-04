#!/bin/bash
#SBATCH --job-name=convai-min
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=run-min-%j.log
#
# Minimal experiment: 1 scenario x 2 agent strategies x 2 user rules x 5 repetitions
# = 20 episodes with Llama 3.1 8B. Starts vLLM, runs run.py, exits.
# Submit from the repository folder on PACE:   sbatch pace/run_min.sbatch
# Worst case this uses 0.75 GPU-hour (the 45 minute time limit above).
# If the job is cut off, submit it again: finished episodes are skipped.
# To write a NEW result file (e.g. a rerun after a code change), set OUT:
#   sbatch --export=ALL,OUT=results/min-llama3.1-8b-v2.jsonl pace/run_min.sbatch
# Without a new OUT, run.py sees the old episodes as done and skips all of them.
# TASKS and REPS can be set the same way, e.g. the pilot on the development set:
#   sbatch --export=ALL,TASKS=tasks_dev.jsonl,REPS=3,OUT=results/pilot-llama3.1-8b.jsonl pace/run_min.sbatch
# For a long run, raise the time limit on the command line too: sbatch --time=03:00:00 ...
# AGENTS picks the strategies (default base,clarify). THE ABLATION (review agent only,
# test set, same seeds as the main run; 720 episodes, about 40 minutes):
#   sbatch --time=01:30:00 --export=ALL,TASKS=tasks_test.jsonl,REPS=3,AGENTS=review,OUT=results/ablation-review-llama3.1-8b.jsonl pace/run_min.sbatch
# (Inside --export a comma separates variables, so AGENTS can hold one name only there.)

set -u
MODEL="meta-llama/Llama-3.1-8B-Instruct"
MODEL_CACHE="models--meta-llama--Llama-3.1-8B-Instruct"
OUT="${OUT:-results/min-llama3.1-8b.jsonl}"
REPS="${REPS:-5}"
TASKS="${TASKS:-tasks.jsonl}"
AGENTS="${AGENTS:-base,clarify}"
ENV_DIR="$HOME/scratch/vllm-env"
TEMPLATE="$HOME/scratch/vllm-templates/tool_chat_template_llama3.1_json.jinja"
PORT=$((20000 + SLURM_JOB_ID % 10000))
VLLM_LOG="run-min-${SLURM_JOB_ID}-vllm.log"

cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$HOME/scratch/hf_cache"
export HF_HUB_OFFLINE=1   # use the cached model only; fail fast instead of downloading

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"

SNAPSHOT_DIR=$(ls -d "$HF_HOME/hub/$MODEL_CACHE/snapshots/"* | head -n 1)
echo "node: $(hostname)   port: $PORT   date: $(date)"
echo "code commit: $(git rev-parse HEAD)"
echo "vllm: $(python -c 'import vllm; print(vllm.__version__)')"
echo "model snapshot: $(basename "$SNAPSHOT_DIR")"
echo "model generation_config.json: $(tr -d '\n' < "$SNAPSHOT_DIR/generation_config.json")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f "$TEMPLATE" ]; then
    echo "chat template not found: $TEMPLATE"
    exit 1
fi

vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --enable-auto-tool-choice --tool-call-parser llama3_json --chat-template "$TEMPLATE" \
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
    --tasks "$TASKS" --reps "$REPS" --agents "$AGENTS" --out "$OUT"
STATUS=$?
echo "finished with status $STATUS at $(date)"
exit $STATUS
