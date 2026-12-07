# Disclosure Timing and Agent Clarification

Code for the ECE 6256 / CS 6604 (Fall 2026) final project
"Does User Disclosure Timing Change the Measured Benefit of Agent Clarification?"

Status: work in progress. The sandbox, the scripted user, the conversation
loop, and the runner exist and are tested. A minimal run of 20 episodes with
Llama 3.1 8B on PACE-ICE is in `results/`. It is a pipeline check with one
scenario and a known simulator bug, not an experimental result. See
`NOTES.md` for details.

## Layout

| File | Purpose |
|---|---|
| `sandbox.py` | Appointment table, three tools, and the goal check |
| `user_sim.py` | Scripted user with the proactive and on-demand rules, and the target-question detector |
| `episode.py` | One conversation between an agent and the scripted user |
| `agent.py` | The two system prompts (verbatim), tool definitions, and the model call |
| `run.py` | Runs all conditions and appends one JSON line per episode |
| `tasks.jsonl` | Tasks, one JSON object per line |
| `test_sandbox.py`, `test_episode.py`, `test_user_sim.py`, `test_make_tasks.py`, `test_run.py` | Checks that run without any model |
| `make_tasks.py` | Generates the development set (24 tasks) and test set (120 tasks), with checks and a balance report |
| `tasks_dev.jsonl`, `tasks_test.jsonl` | Generated task sets (do not edit by hand without noting it; rerun `--check`) |
| `audit_detector.py` | Exports agent messages for labeling and scores the detector against the labels |
| `audit/` | Labeling rules and audit sheets for the detector |
| `pace/` | Slurm scripts for PACE-ICE |

## Setup

### Local: tests, task generation, analysis

Python 3.12 or newer. The code uses only the standard library, so there is
nothing to install for local work. The one exception is the figure made by
`analyze.py`, which needs matplotlib 3.11.2 (`pip install -r requirements-analysis.txt`).

```bash
python3 test_sandbox.py
python3 test_episode.py
python3 test_user_sim.py
python3 test_make_tasks.py
python3 test_run.py
```

Each script prints a final line that says all checks passed.

### PACE-ICE: model runs

All model runs used one conda environment on PACE-ICE (`~/scratch/vllm-env`) and
one NVIDIA H100 80GB per job. Every job log prints the vLLM version and the model
snapshot it used.

| Component | Version |
|---|---|
| Python | 3.12 |
| vLLM | 0.32.0 |
| torch, transformers | 2.13.0 (CUDA 13.0 build), 5.19.0 |
| `meta-llama/Llama-3.1-8B-Instruct` | snapshot `0e9e39f249a16976918f6564b8830bc894c89659` |
| `openai/gpt-oss-20b` | snapshot `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Chat template (Llama only) | `tool_chat_template_llama3.1_json.jinja` from the vLLM v0.32.0 source |

The package versions are pinned in `requirements-pace.txt`. To recreate the
environment and the model cache on a login node (Llama 3.1 is gated, so the
Hugging Face account must have accepted its license and be logged in):

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -p ~/scratch/vllm-env python=3.12
conda activate ~/scratch/vllm-env
pip install -r requirements-pace.txt
HF_HOME=~/scratch/hf_cache python -c "from huggingface_hub import snapshot_download as get; \
  print(get('meta-llama/Llama-3.1-8B-Instruct', ignore_patterns=['original/*'])); \
  print(get('openai/gpt-oss-20b', ignore_patterns=['original/*', 'metal/*']))"
```

The printed folder names end in the snapshot ids; check them against the table.
Then copy the chat template to
`~/scratch/vllm-templates/tool_chat_template_llama3.1_json.jinja`, where
`pace/run_min.sbatch` expects it. Keep one snapshot per model in the cache,
because the job log reports the first snapshot folder it finds.

## Running on PACE-ICE

Models are served with vLLM on PACE-ICE. `pace/hello_vllm.sbatch` starts a
server, sends two tool-calling requests, and exits. It is a connectivity
check, not an experiment.

```bash
sbatch pace/hello_vllm.sbatch
```

`pace/run_min.sbatch` runs the minimal experiment: one scenario, two agent
strategies, two user rules, five repetitions (20 episodes). Results are
appended to `results/min-llama3.1-8b.jsonl`.

```bash
sbatch pace/run_min.sbatch
```

To rerun the same episodes after a code change, write to a new file so the old
results stay as a record (otherwise every episode is skipped as already done):

```bash
sbatch --export=ALL,OUT=results/min-llama3.1-8b-v2.jsonl pace/run_min.sbatch
```

## Task sets

```bash
python3 make_tasks.py                 # regenerate tasks_dev.jsonl and tasks_test.jsonl (deterministic)
python3 make_tasks.py --check --review-csv audit/task_review.csv   # check files, write a review sheet
```

Test set: 100 ambiguous tasks and 20 controls; cancellation and rescheduling half each;
requests that name nothing, a provider, or a day; 2 or 3 matching appointments; the
target's position among the matches balanced. The development set (20 + 4, different
seed, no shared tasks) is for the pilot and for tuning prompts and simulator rules.

Pilot on the development set (24 tasks x 4 conditions x 3 repetitions = 288 episodes):

```bash
sbatch --export=ALL,TASKS=tasks_dev.jsonl,REPS=3,OUT=results/pilot-llama3.1-8b.jsonl pace/run_min.sbatch
```

The main run (1,440 episodes per model) needs a longer limit, e.g. `sbatch --time=03:00:00 --export=ALL,TASKS=tasks_test.jsonl,REPS=3,OUT=... pace/run_min.sbatch`.

## Ablation: a general review instruction

The proposal's ablation replaces the target-specific clarify paragraph with a general
instruction to review the request before acting (`review` in `agent.py`): same base prompt,
same opening clause, about the same length, and no mention of several matching
appointments or of asking the user. It runs on the test set with the same seeds as the
main run, so its episodes pair with the main run's `base` and `clarify` episodes
(120 tasks x 2 user rules x 3 repetitions = 720 episodes):

```bash
sbatch --time=01:30:00 --export=ALL,TASKS=tasks_test.jsonl,REPS=3,AGENTS=review,OUT=results/ablation-review-llama3.1-8b.jsonl pace/run_min.sbatch
```

## Detector audit

The on-demand user answers only when `is_target_question` says the agent asked
which appointment. To measure how often it is right:

```bash
python3 audit_detector.py export results/min-llama3.1-8b.jsonl audit/min-llama3.1-8b.csv
# fill in the label column by hand, following audit/LABELING.md
python3 audit_detector.py score audit/min-llama3.1-8b.csv
```

## Reproducing the paper's tables and figures

Every number, table and figure in the paper comes from the committed result files through
one script (about 15 seconds; the figure needs `pip install -r requirements-analysis.txt`):

```bash
python3 analyze.py                  # everything below
python3 analyze.py --only table1    # one output at a time
```

| Paper | Command | Output |
|---|---|---|
| Table 1, main results (both models) | `python3 analyze.py --only table1` | `paper/tables/table1_main.tex` |
| Table 2, ablation | `python3 analyze.py --only table2` | `paper/tables/table2_ablation.tex` |
| Table 3, success by task type | `python3 analyze.py --only table4` | `paper/tables/table4_disagg.tex` |
| Table 4, process metrics | `python3 analyze.py --only table3` | `paper/tables/table3_process.tex` |
| Figure 1, process metrics with CIs | `python3 analyze.py --only figure1` | `paper/figures/figure1_process.pdf` |
| Every number quoted in the text | `python3 analyze.py --only numbers` | `paper/numbers.md`, `paper/numbers.json` |
| Compute used | `python3 analyze.py --only compute` | `paper/compute.md` |

(The table numbers in the paper may differ from the file names; the file names stay fixed.)
CIs are paired bootstrap intervals over tasks with a fixed seed, so reruns give the same values.

## Data statement

- **Source.** All tasks are synthetic. `make_tasks.py` generates the development
  set (24 tasks, seed 1126) and the test set (120 tasks, seed 2026) from fixed
  sentence templates. `tasks.jsonl` holds the one hand-written task of the
  pipeline check. Provider names are five common surnames ("Dr. Lee", "Dr. Patel",
  ...), and appointment days, times and ids are drawn at random. No task describes
  a real person or a real appointment.
- **Users and language.** No human participants took part. The user side of every
  conversation is the scripted simulator in `user_sim.py`, which writes English
  sentences from templates. The agent side is text generated by Llama 3.1 8B
  Instruct and gpt-oss-20b.
- **Contents.** `results/*.jsonl` hold the full conversations and the simulator's
  log for each episode; `results/*-episodes.csv` hold one row per episode.
  `audit/` holds labels written by members of the project team (detector audit
  and task review). No crowd workers were used.
- **Personal data.** The tasks, conversations and labels contain no personal data.
- **License.** The code and data in this repository are released under the MIT
  License (`LICENSE`). The model weights are not included; they are covered by
  their own licenses (Llama 3.1 Community License; Apache 2.0 for gpt-oss-20b).
- **Intended use and limits.** The data is meant for studying how agents clarify
  ambiguous requests. It covers one narrow domain (cancelling and rescheduling
  appointments with a doctor) in English with a scripted user, so it does not
  show how real users phrase requests or disclose information.

## AI use

The code in this repository was drafted with Claude Code (Anthropic). Team
members review and test the code and are responsible for it.
