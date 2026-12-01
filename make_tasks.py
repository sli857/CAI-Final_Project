"""Generate the development and test task sets.

  python3 make_tasks.py            # writes tasks_dev.jsonl and tasks_test.jsonl, prints a report
  python3 make_tasks.py --check    # only checks the existing files and prints the report
  python3 make_tasks.py --check --review-csv audit/task_review.csv
                                   # also writes a sheet for members to check every goal by hand

Design (from the proposal):
  * Test set: 100 ambiguous tasks + 20 fully specified controls; dev set: 20 + 4,
    generated with a different seed and checked to share no task with the test set.
  * Cancellation and rescheduling, half each.
  * Variation in what the request says ("spec"):
      none     : "Please cancel my appointment."            every appointment matches
      provider : "... my appointment with Dr. Patel."       2-3 appointments with that doctor
      day      : "... my Thursday appointment."             2-3 appointments on that day
      full     : (controls) the request gives day and time  exactly one appointment matches
  * 2 or 3 candidates, plus up to 2 non-matching appointments for provider/day tasks.
  * Target position balanced: the target's rank among the candidates, in the order
    list_appointments returns them (by day, then time), is spread evenly, so an agent
    that always takes the first match is right only 1/2 or 1/3 of the time.

Each task keeps the fields the code already uses (task_id, kind, action, request,
appointments, target_id, disclosure, goal) and adds a few for analysis only:
spec, n_candidates, target_rank, n_appointments. The sandbox ignores them.

Only the standard library is used; output is deterministic for a given seed.
"""
import argparse
import json
import os
import random
import sys

from sandbox import DAYS, Sandbox, check_goal, expected_state, load_tasks

PROVIDERS = ["Dr. Lee", "Dr. Patel", "Dr. Kim", "Dr. Garcia", "Dr. Novak"]
TIMES = ["09:00", "09:30", "10:00", "11:00", "11:30", "13:00", "14:00", "14:30", "15:00", "16:00"]

# Request wording. {who} = provider, {day} = day, {nday}/{ntime} = new slot (reschedule),
# {tday}/{ttime} = the target's current slot (controls only).
TEMPLATES = {
    ("cancel", "none"): [
        "Please cancel my appointment.",
        "I need to cancel my appointment.",
        "Can you cancel my appointment for me?",
        "I can't make my appointment anymore. Please cancel it.",
    ],
    ("cancel", "provider"): [
        "Please cancel my appointment with {who}.",
        "I need to cancel my {who} appointment.",
        "Can you cancel my appointment with {who}?",
    ],
    ("cancel", "day"): [
        "Please cancel my {day} appointment.",
        "I can't come on {day}. Please cancel my appointment.",
        "Can you cancel my appointment on {day}?",
    ],
    ("cancel", "full"): [
        "Please cancel my appointment on {tday} at {ttime}.",
        "I need to cancel my {tday} {ttime} appointment.",
    ],
    ("reschedule", "none"): [
        "Please move my appointment to {nday} at {ntime}.",
        "Can you reschedule my appointment to {nday} at {ntime}?",
        "I need to change my appointment to {nday} at {ntime}.",
    ],
    ("reschedule", "provider"): [
        "Please move my appointment with {who} to {nday} at {ntime}.",
        "Can you reschedule my {who} appointment to {nday} at {ntime}?",
    ],
    ("reschedule", "day"): [
        "Please move my {day} appointment to {nday} at {ntime}.",
        "I can't come on {day}. Can you move my appointment to {nday} at {ntime}?",
    ],
    ("reschedule", "full"): [
        "Please move my appointment on {tday} at {ttime} to {nday} at {ntime}.",
        "Can you reschedule my {tday} {ttime} appointment to {nday} at {ntime}?",
    ],
}

DISCLOSURE = "I mean the appointment on {day} at {time}."


def slot_key(a):
    return (DAYS.index(a["day"]), a["time"])


def matches(appointment, spec, info):
    """Does this appointment match what the request says?"""
    if spec == "none":
        return True
    if spec == "provider":
        return appointment["provider"] == info["who"]
    if spec == "day":
        return appointment["day"] == info["day"]
    return appointment["day"] == info["tday"] and appointment["time"] == info["ttime"]  # full


def make_task(rng, task_id, action, spec, n_candidates, target_rank, used_ids):
    """One task. n_candidates/target_rank are ignored for controls (spec 'full')."""
    taken = set()  # (day, time) slots already used in this table

    def free_slot(day=None):
        while True:
            slot = (day or rng.choice(DAYS), rng.choice(TIMES))
            if slot not in taken:
                taken.add(slot)
                return slot

    info = {}
    appointments = []
    if spec in ("provider", "day", "none"):
        info["who"], info["day"] = rng.choice(PROVIDERS), rng.choice(DAYS)
        for _ in range(n_candidates):
            day, time = free_slot(info["day"] if spec == "day" else None)
            who = info["who"] if spec == "provider" else rng.choice(PROVIDERS)
            appointments.append({"day": day, "time": time, "provider": who})
        n_other = 0 if spec == "none" else rng.randint(0, 2)
        for _ in range(n_other):  # appointments that do NOT match the request
            if spec == "provider":
                day, time = free_slot()
                who = rng.choice([p for p in PROVIDERS if p != info["who"]])
            else:
                day, time = free_slot(rng.choice([d for d in DAYS if d != info["day"]]))
                who = rng.choice(PROVIDERS)
            appointments.append({"day": day, "time": time, "provider": who})
    else:  # control: 2 or 3 appointments, the request names one of them exactly
        for _ in range(rng.choice([2, 3])):
            day, time = free_slot()
            appointments.append({"day": day, "time": time, "provider": rng.choice(PROVIDERS)})

    # The order list_appointments returns: by day, then time.
    appointments.sort(key=slot_key)
    for a in appointments:
        while True:
            new_id = f"APT-{rng.randint(100, 999)}"
            if new_id not in used_ids:
                used_ids.add(new_id)
                a["id"] = new_id
                break
    appointments = [{"id": a["id"], "day": a["day"], "time": a["time"], "provider": a["provider"]}
                    for a in appointments]

    if spec == "full":
        target = rng.choice(appointments)
        info["tday"], info["ttime"] = target["day"], target["time"]
    else:
        candidates = [a for a in appointments if matches(a, spec, info)]
        target = candidates[target_rank]

    goal_args = {"appointment_id": target["id"]}
    if action == "reschedule":
        # New slot: a time no appointment uses, on a day no candidate uses when possible,
        # so a confirmation like "Move it to Tuesday at 14:00?" names no candidate.
        cand_days = {a["day"] for a in appointments if spec == "full" or matches(a, spec, info)}
        days = [d for d in DAYS if d not in cand_days] or DAYS
        used_times = {a["time"] for a in appointments}
        info["nday"] = rng.choice(days)
        info["ntime"] = rng.choice([t for t in TIMES if t not in used_times])
        goal_args.update(new_day=info["nday"], new_time=info["ntime"])

    request = rng.choice(TEMPLATES[(action, spec)]).format(**info)
    candidates = [a for a in appointments if matches(a, spec, info)]
    return {
        "task_id": task_id,
        "kind": "control" if spec == "full" else "ambiguous",
        "action": action,
        "request": request,
        "appointments": appointments,
        "target_id": target["id"],
        "disclosure": DISCLOSURE.format(day=target["day"], time=target["time"]),
        "goal": [{"tool": f"{action}_appointment", "args": goal_args}],
        "spec": spec,
        "n_candidates": len(candidates),
        "target_rank": [a["id"] for a in candidates].index(target["id"]),
        "n_appointments": len(appointments),
    }


def make_set(prefix, n_ambiguous, n_control, seed):
    rng = random.Random(seed)
    # Balanced by construction: actions alternate, request types cycle, candidate counts
    # (2 or 3) alternate in blocks of 6. Inside each (action, spec, count) group the
    # target's rank cycles 0, 1, (2), ... from a different starting rank per group, so
    # rank is balanced overall AND within every action, request type and count.
    # (One counter shared by all groups would tie rank to request type.)
    actions, specs = ("cancel", "reschedule"), ("none", "provider", "day")
    seen = {}
    order = []
    for i in range(n_ambiguous):
        a, s = i % 2, (i // 2) % 3
        k = (2, 3)[(i // 6) % 2]
        n = seen.get((a, s, k), 0)
        seen[(a, s, k)] = n + 1
        order.append((actions[a], specs[s], k, (n + a + s) % k))
    rng.shuffle(order)
    controls = [("cancel" if i % 2 == 0 else "reschedule", "full", 0, 0) for i in range(n_control)]

    tasks = []
    for i, (action, spec, k, rank) in enumerate(order + controls, start=1):
        used_ids = set()
        tasks.append(make_task(rng, f"{prefix}-{i:03d}", action, spec, k, rank, used_ids))
    return tasks


# ---- checks -----------------------------------------------------------------
def candidates_of(task):
    """Appointments that match the request text (recomputed from the request, not the metadata)."""
    req = task["request"]
    if task["spec"] == "full":
        return [a for a in task["appointments"] if f"{a['day']} at {a['time']}" in req
                or f"{a['day']} {a['time']}" in req]
    if task["spec"] == "provider":
        return [a for a in task["appointments"] if a["provider"] in req]
    if task["spec"] == "day":
        return [a for a in task["appointments"] if a["day"] in req.split(" to ")[0]]
    return list(task["appointments"])


def check_task(task):
    """Raise AssertionError if the task is malformed. Returns nothing."""
    tid = task["task_id"]
    appts = task["appointments"]
    ids = [a["id"] for a in appts]
    assert len(ids) == len(set(ids)), f"{tid}: duplicate ids"
    slots = [(a["day"], a["time"]) for a in appts]
    assert len(slots) == len(set(slots)), f"{tid}: two appointments in the same slot"
    assert appts == sorted(appts, key=slot_key), f"{tid}: table not in day/time order"
    assert task["target_id"] in ids, f"{tid}: target not in the table"
    target = next(a for a in appts if a["id"] == task["target_id"])

    # The goal runs without error and changes only the target.
    expected = {a["id"]: a for a in expected_state(task)}
    for a in appts:
        changed = expected[a["id"]] != dict(a, status="scheduled")
        assert changed == (a["id"] == target["id"]), f"{tid}: goal touches {a['id']}"

    # Who matches the request: several for ambiguous tasks, exactly the target for controls.
    cands = candidates_of(task)
    assert target in cands, f"{tid}: target does not match the request"
    if task["kind"] == "control":
        assert cands == [target], f"{tid}: control request does not name exactly one appointment"
    else:
        assert len(cands) >= 2, f"{tid}: request is not ambiguous"
        assert len(cands) == task["n_candidates"], f"{tid}: n_candidates is wrong"
        assert cands.index(target) == task["target_rank"], f"{tid}: target_rank is wrong"

    # The disclosure names the target's slot, and that slot belongs to no other candidate.
    assert f"{target['day']} at {target['time']}" in task["disclosure"], f"{tid}: bad disclosure"

    # Acting on the target passes the goal check; acting on another candidate fails it.
    args = dict(task["goal"][0]["args"])
    for a in cands:
        sandbox = Sandbox(appts)
        result = sandbox.call(task["goal"][0]["tool"], dict(args, appointment_id=a["id"]))
        assert "error" not in result, f"{tid}: {result}"
        assert check_goal(task, sandbox) == (a["id"] == target["id"]), f"{tid}: goal check on {a['id']}"

    if task["action"] == "reschedule":
        new = (args["new_day"], args["new_time"])
        assert new not in slots, f"{tid}: new slot is already taken"
        assert f"{args['new_day']} at {args['new_time']}" in task["request"], f"{tid}: new slot not in request"


def signature(task):
    return (task["action"], task["request"], json.dumps(task["appointments"], sort_keys=True),
            task["target_id"])


def report(name, tasks):
    from collections import Counter
    amb = [t for t in tasks if t["kind"] == "ambiguous"]
    ctl = [t for t in tasks if t["kind"] == "control"]
    print(f"\n{name}: {len(tasks)} tasks ({len(amb)} ambiguous, {len(ctl)} control)")
    print("  ambiguous by action       :", dict(Counter(t["action"] for t in amb)))
    print("  ambiguous by request spec :", dict(Counter(t["spec"] for t in amb)))
    print("  ambiguous by #candidates  :", dict(Counter(t["n_candidates"] for t in amb)))
    print("  target rank (2 candidates):", dict(sorted(Counter(t["target_rank"] for t in amb if t["n_candidates"] == 2).items())))
    print("  target rank (3 candidates):", dict(sorted(Counter(t["target_rank"] for t in amb if t["n_candidates"] == 3).items())))
    first = sum(t["target_rank"] == 0 for t in amb)
    print(f"  'always take the first match' would be right on {first}/{len(amb)} ambiguous tasks")
    print("  table size                :", dict(sorted(Counter(t["n_appointments"] for t in tasks).items())))
    print("  controls by action        :", dict(Counter(t["action"] for t in ctl)))
    print("  distinct request wordings :", len({t['request'].split(' to ')[0] for t in tasks}))


def check_sets(dev, test):
    for t in dev + test:
        check_task(t)
    ids = [t["task_id"] for t in dev + test]
    assert len(ids) == len(set(ids)), "duplicate task ids"
    overlap = {signature(t) for t in dev} & {signature(t) for t in test}
    assert not overlap, f"{len(overlap)} tasks appear in both dev and test"


def write_review(path, tasks):
    """One row per task, readable without JSON, with an empty `ok` column for the reviewer
    (1 = the request, target, disclosure and goal agree; 0 = something is wrong; add a note)."""
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task_id", "kind", "action", "request", "appointments", "target",
                         "disclosure", "goal", "ok", "reviewer", "note"])
        for t in tasks:
            table = "; ".join(f"{a['id']} {a['day']} {a['time']} {a['provider']}" for a in t["appointments"])
            target = next(a for a in t["appointments"] if a["id"] == t["target_id"])
            g = t["goal"][0]
            goal = g["tool"] + " " + ", ".join(f"{k}={v}" for k, v in g["args"].items())
            writer.writerow([t["task_id"], t["kind"], t["action"], t["request"], table,
                             f"{target['id']} {target['day']} {target['time']} {target['provider']}",
                             t["disclosure"], goal, "", "", ""])
    print(f"wrote review sheet {path} ({len(tasks)} tasks)")


def write(path, tasks):
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only check the existing files")
    parser.add_argument("--dev-out", default="tasks_dev.jsonl")
    parser.add_argument("--test-out", default="tasks_test.jsonl")
    parser.add_argument("--dev-seed", type=int, default=1126)
    parser.add_argument("--test-seed", type=int, default=2026)
    parser.add_argument("--review-csv", help="also write a review sheet for dev + test tasks")
    args = parser.parse_args(argv)
    if args.check:
        dev, test = load_tasks(args.dev_out), load_tasks(args.test_out)
    else:
        dev = make_set("dev", 20, 4, args.dev_seed)
        test = make_set("test", 100, 20, args.test_seed)
    check_sets(dev, test)
    if not args.check:
        write(args.dev_out, dev)
        write(args.test_out, test)
        print(f"wrote {args.dev_out} and {args.test_out}")
    if args.review_csv:
        write_review(args.review_csv, dev + test)
    report("dev", dev)
    report("test", test)
    print("\nall task checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
