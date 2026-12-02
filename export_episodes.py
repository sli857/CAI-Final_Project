"""Flatten a result file into a CSV with one row per episode, for analysis.

Example:
  python3 export_episodes.py results/main-llama3.1-8b.jsonl tasks_test.jsonl \
      results/main-llama3.1-8b-episodes.csv

Each row has the condition, the task attributes from the task file, and the
episode fields logged by run.py. The full conversations (messages, user_log) stay in
the JSONL file. This script only copies and counts; it computes no success rates.
"""
import csv
import json
import sys

from sandbox import load_tasks

COLUMNS = [
    # condition
    "task_id", "agent", "user_rule", "rep", "seed",
    # task attributes (from the task file)
    "kind", "action", "spec", "n_candidates", "target_rank", "n_appointments",
    # outcome
    "success", "end_reason",
    # process (see results/README.md)
    "assistant_turns", "user_replies", "target_questions", "target_source_at_first_write",
    "first_write_before_any_user_reply", "n_writes", "n_tool_calls", "n_tool_errors",
    # cost
    "model_calls", "prompt_tokens", "completion_tokens", "seconds",
    # bookkeeping
    "error", "model", "code_commit",
]


def tool_counts(messages):
    """Number of tool calls, and how many of them returned an error."""
    calls = sum(len(m.get("tool_calls") or []) for m in messages if m["role"] == "assistant")
    errors = sum("error" in json.loads(m["content"]) for m in messages if m["role"] == "tool")
    return calls, errors


def flatten(row, task):
    calls, errors = tool_counts(row.get("messages", []))
    stats = row.get("stats") or {}
    out = {key: row.get(key) for key in COLUMNS if key in row}
    out.update({key: task.get(key) for key in ("spec", "n_candidates", "target_rank", "n_appointments")})
    out.update(n_writes=len(row.get("writes") or []), n_tool_calls=calls, n_tool_errors=errors,
               **{key: stats.get(key) for key in ("model_calls", "prompt_tokens",
                                                   "completion_tokens", "seconds")})
    for key in ("success", "first_write_before_any_user_reply"):
        if isinstance(out.get(key), bool):
            out[key] = int(out[key])  # 1/0 is easier to average in a spreadsheet
    return out


def main(results_path, tasks_path, out_path):
    tasks = {t["task_id"]: t for t in load_tasks(tasks_path)}
    with open(results_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    missing = {r["task_id"] for r in rows} - set(tasks)
    if missing:
        sys.exit(f"tasks not in {tasks_path}: {sorted(missing)[:5]}")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(flatten(row, tasks[row["task_id"]]))
    print(f"wrote {len(rows)} episodes to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
