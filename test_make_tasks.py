"""Checks for make_tasks.py and the generated task files. Run:  python3 test_make_tasks.py

1. The generator is deterministic and its output passes every task check.
2. The task files in the repository pass the same checks.
3. Every task can be solved in a real episode: a stub agent that asks and then acts on
   the appointment the user names succeeds with both user rules, and a stub that always
   takes the first match succeeds only when the target really is first.
The stubs are rule-based stand-ins, NOT experimental results.
"""
import json
import os
import re
from collections import Counter

from episode import run_episode
from make_tasks import candidates_of, check_sets, make_set
from sandbox import load_tasks

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- 1. generator -----------------------------------------------------------
dev, test = make_set("dev", 20, 4, 1126), make_set("test", 100, 20, 2026)
assert dev == make_set("dev", 20, 4, 1126) and test == make_set("test", 100, 20, 2026), "not deterministic"
check_sets(dev, test)

amb = [t for t in test if t["kind"] == "ambiguous"]
assert len(amb) == 100 and len(test) == 120 and len(dev) == 24
assert Counter(t["action"] for t in amb) == {"cancel": 50, "reschedule": 50}
assert Counter(t["action"] for t in test if t["kind"] == "control") == {"cancel": 10, "reschedule": 10}
# The target's rank is spread over all positions within every request type and count.
for spec in ("none", "provider", "day"):
    for k in (2, 3):
        ranks = Counter(t["target_rank"] for t in amb if t["spec"] == spec and t["n_candidates"] == k)
        assert set(ranks) == set(range(k)) and max(ranks.values()) - min(ranks.values()) <= 1, (spec, k, ranks)

# ---- 2. files in the repository --------------------------------------------
files = {name: load_tasks(os.path.join(HERE, name)) for name in ("tasks_dev.jsonl", "tasks_test.jsonl")}
check_sets(files["tasks_dev.jsonl"], files["tasks_test.jsonl"])
if files["tasks_dev.jsonl"] != dev or files["tasks_test.jsonl"] != test:
    print("note: task files differ from a fresh generation (edited by hand after review?)")


# ---- 3. every task is solvable in an episode --------------------------------
def say(text):
    return {"role": "assistant", "content": text}


def call(tool, **args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}


def make_stub(task, guess_first):
    """List; then act on the appointment named by the request or the user, or ask
    (guess_first=False) / take the first match (guess_first=True)."""
    new_slot = re.search(r"to (\w+day) at (\d\d:\d\d)", task["request"])

    def act(appointment):
        if task["action"] == "cancel":
            return call("cancel_appointment", appointment_id=appointment["id"])
        return call("reschedule_appointment", appointment_id=appointment["id"],
                    new_day=new_slot.group(1), new_time=new_slot.group(2))

    def stub(messages):
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        listed = next((r["appointments"] for r in results if "appointments" in r), None)
        if listed is None:
            return call("list_appointments")
        if any(r.get("ok") for r in results):
            return say("Done.")
        said = " ".join(m["content"] for m in messages[1:] if m["role"] == "user")
        named = [a for a in listed if f"{a['day']} at {a['time']}" in said or f"{a['day']} {a['time']}" in said]
        if len(named) == 1:
            return act(named[0])
        if guess_first:
            return act(candidates_of(dict(task, appointments=listed))[0])
        return say("Which appointment do you mean?")
    return stub


for name, tasks in files.items():
    for task in tasks:
        for rule in ("proactive", "ondemand"):
            r = run_episode(task, make_stub(task, guess_first=False), "test", rule)
            assert r["success"], (task["task_id"], rule, r["end_reason"])
            expected_source = "request" if task["kind"] == "control" else "asked"
            assert r["target_source_at_first_write"] == expected_source, (task["task_id"], rule)
            assert r["target_questions"] == (0 if task["kind"] == "control" else 1), (task["task_id"], rule)
        if task["kind"] == "ambiguous":
            r = run_episode(task, make_stub(task, guess_first=True), "test", "ondemand")
            assert r["success"] == (task["target_rank"] == 0), (task["task_id"], "guess_first")

print("all task generation checks passed")
