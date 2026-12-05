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

Python 3.12 or newer. The code uses only the standard library, so there is
nothing to install for local work.

```bash
python3 test_sandbox.py
python3 test_episode.py
python3 test_user_sim.py
python3 test_make_tasks.py
python3 test_run.py
```

Each script prints a final line that says all checks passed.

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

## AI use

The code in this repository was drafted with Claude Code (Anthropic). Team
members review and test the code and are responsible for it.
