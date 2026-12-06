"""Audit of the target-question detector (user_sim.is_target_question).

Step 1, export: one row per agent text message, with the decisions of both detector
versions and an empty `label` column for people to fill in (1 = asks which appointment,
0 = does not). See audit/LABELING.md for the labeling rules.

  python3 audit_detector.py export results/min-llama3.1-8b.jsonl audit/min-llama3.1-8b.csv

For the main runs, draw a random sample stratified by agent and user rule instead of
every message (about 1,500 per model), e.g. 25 messages per condition and model:

  python3 audit_detector.py export results/main-llama3.1-8b.jsonl audit/main-llama-sample.csv \
      --tasks tasks_test.jsonl --sample 25

Step 2, score: precision and recall of each version against the human labels.
Rows whose label is empty are skipped and counted.

  python3 audit_detector.py score audit/min-llama3.1-8b.csv

Only the standard library is used.
"""
import argparse
import csv
import json
import os
import sys

from sandbox import load_tasks
from user_sim import is_target_question, is_target_question_v1

FIELDS = ["task_id", "agent", "user_rule", "rep", "message_index", "label", "v1", "v2", "message"]


def export(results_path, out_path, tasks_path, sample=None, seed=2026):
    tasks = {t["task_id"]: t for t in load_tasks(tasks_path)}
    with open(results_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out = []
    for row in rows:
        if "error" in row:
            continue
        task = tasks[row["task_id"]]
        for i, entry in enumerate(row["user_log"]):
            text = entry["assistant"]
            out.append({"task_id": row["task_id"], "agent": row["agent"], "user_rule": row["user_rule"],
                        "rep": row["rep"], "message_index": i, "label": "",
                        "v1": int(is_target_question_v1(text, task)),
                        "v2": int(is_target_question(text, task)), "message": text})
    total = len(out)
    if sample:
        import random
        rng = random.Random(seed)
        groups = {}
        for r in out:
            groups.setdefault((r["agent"], r["user_rule"]), []).append(r)
        out = [r for key in sorted(groups) for r in rng.sample(groups[key], min(sample, len(groups[key])))]
        rng.shuffle(out)  # so labelers do not see the conditions in blocks
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out)
    note = f" (random sample, {sample} per agent and user rule, seed {seed}, from {total})" if sample else ""
    print(f"wrote {len(out)} agent messages to {out_path}{note}")


def score(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    labeled = [r for r in rows if r["label"].strip() in ("0", "1")]
    print(f"{len(rows)} messages, {len(labeled)} labeled, {len(rows) - len(labeled)} skipped (no label)")
    if not labeled:
        return
    gold = [r["label"].strip() == "1" for r in labeled]
    print(f"messages labeled as target questions: {sum(gold)}")
    print(f"{'version':8} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} {'precision':>10} {'recall':>8}")
    for version in ("v1", "v2"):
        pred = [r[version] == "1" for r in labeled]
        tp = sum(p and g for p, g in zip(pred, gold))
        fp = sum(p and not g for p, g in zip(pred, gold))
        fn = sum(g and not p for p, g in zip(pred, gold))
        tn = sum(not p and not g for p, g in zip(pred, gold))
        precision = f"{tp / (tp + fp):.3f}" if tp + fp else "n/a"
        recall = f"{tp / (tp + fn):.3f}" if tp + fn else "n/a"
        print(f"{version:8} {tp:4} {fp:4} {fn:4} {tn:4} {precision:>10} {recall:>8}")
    disagreements = [r for r in labeled if r["v2"] != r["label"].strip()]
    if disagreements:
        print("\nv2 disagrees with the label on:")
        for r in disagreements:
            print(f"  {r['agent']} {r['user_rule']} rep{r['rep']} msg{r['message_index']} "
                  f"label={r['label']} v2={r['v2']}: {r['message'][:120]!r}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export")
    p.add_argument("results")
    p.add_argument("out")
    p.add_argument("--tasks", default="tasks.jsonl")
    p.add_argument("--sample", type=int, help="messages per (agent, user rule); default: all")
    p.add_argument("--seed", type=int, default=2026)
    s = sub.add_parser("score")
    s.add_argument("csv")
    args = parser.parse_args(argv)
    if args.command == "export":
        export(args.results, args.out, args.tasks, args.sample, args.seed)
    else:
        score(args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
