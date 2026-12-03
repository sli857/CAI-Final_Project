#!/bin/bash
# Submit the whole gpt-oss-20b run at once. On a PACE login node:
#   bash pace/submit_gptoss_all.sh
#
# 0. Downloads openai/gpt-oss-20b into scratch if it is not there yet (about 13.8 GB).
#    Keep the terminal open until the job list is printed.
# 1. Check run on the development set: 96 episodes -> results/pilot-gpt-oss-20b.jsonl
# 2. Only if the check run ends without an error: the test set in 6 parts of 20 tasks
#    (tasks_test_parts/, 240 episodes each), all at the same time, one result file per part
#    -> results/main-gpt-oss-20b-partNN.jsonl
# 3. For each part, one follow-up job that runs only if the part was cut off by the time
#    limit or failed. It continues where the part stopped.
# Every job has the 1.5-hour limit of run_gptoss.sbatch. Worst case: 13 jobs x 1.5 h =
# 19.5 GPU-hours. Slurm removes jobs whose condition can no longer be met.
# The check run stops the main run only if it crashes. It does not judge the results.
# Do not pull, edit, or switch branches in this repository on PACE until every job has
# ended: each job reads the code when it starts.
set -eu
cd "$(dirname "$0")/.."
SBATCH="${SBATCH:-sbatch}"   # tests replace these two with stubs
SQUEUE="${SQUEUE:-squeue}"

# Submitting twice would make two jobs write the same result file.
if "$SQUEUE" -u "$USER" -h -o %j | grep -q '^gptoss-'; then
    echo "gptoss jobs are already queued or running (squeue -u $USER). Nothing submitted."
    exit 1
fi
echo "code: commit $(git rev-parse --short HEAD) on branch $(git rev-parse --abbrev-ref HEAD)"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$HOME/scratch/vllm-env"
export HF_HOME="$HOME/scratch/hf_cache"
SNAP=$(ls -d "$HF_HOME/hub/models--openai--gpt-oss-20b/snapshots/"* 2>/dev/null | head -n 1 || true)
if [ -z "$SNAP" ] || [ "$(ls "$SNAP"/model-*-of-00002.safetensors 2>/dev/null | wc -l)" -ne 3 ]; then
    echo "downloading openai/gpt-oss-20b (about 13.8 GB). If this stops, run this script again."
    python -c "from huggingface_hub import snapshot_download; \
print(snapshot_download('openai/gpt-oss-20b', ignore_patterns=['original/*', 'metal/*']))"
else
    echo "model already downloaded: $SNAP"
fi

check=$("$SBATCH" --parsable --job-name=gptoss-check pace/run_gptoss.sbatch)
check=${check%%;*}
echo "check run (dev set, 96 episodes): job $check"

for part in tasks_test_parts/part*.jsonl; do
    name=$(basename "$part" .jsonl)
    vars="ALL,TASKS=$part,REPS=3,OUT=results/main-gpt-oss-20b-$name.jsonl"
    first=$("$SBATCH" --parsable --job-name="gptoss-$name" --export="$vars" \
        --dependency="afterok:$check" --kill-on-invalid-dep=yes pace/run_gptoss.sbatch)
    first=${first%%;*}
    again=$("$SBATCH" --parsable --job-name="gptoss-$name-b" --export="$vars" \
        --dependency="afterok:$check,afternotok:$first" --kill-on-invalid-dep=yes pace/run_gptoss.sbatch)
    again=${again%%;*}
    echo "$name: job $first, follow-up $again (runs only if $first is cut off or fails)"
done

echo
"$SQUEUE" -u "$USER"
echo "All submitted. Tomorrow: sacct -u $USER -S today --format=JobID,JobName%20,State,Elapsed"
