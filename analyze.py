"""Every number, table and figure in the paper, from the result files in one command.

  python3 analyze.py                 # all outputs (about 1 minute)
  python3 analyze.py --only table1   # one output: table1 table2 table3 table4 figure1 numbers compute

Outputs (overwritten each run):
  paper/tables/table1_main.tex        main results, both models (success, Delta_u, D, 95% CIs)
  paper/tables/table2_ablation.tex    ablation: review vs. base and clarify (Llama)
  paper/tables/table3_process.tex     multi-turn process metrics per model and agent
  paper/tables/table4_disagg.tex      success by task type (Llama), the disaggregated results
  paper/figures/figure1_process.pdf   process metrics with 95% CIs (needs matplotlib)
  paper/numbers.md, paper/numbers.json   every number above with its definition and n
  paper/compute.md                    GPU time per job, from the job logs

Definitions (same as the poster and results/README.md):
  * Success S = share of episodes whose final appointment table equals the goal table.
    S, Delta and D use the 100 AMBIGUOUS test tasks; the 20 controls are reported apart.
  * Delta_u = S(clarify, u) - S(base, u) for user rule u; D = Delta_ondemand - Delta_proactive.
  * 95% CIs: paired bootstrap over tasks, 20,000 resamples, seed 2026, percentile method.
    One resample draws task ids with replacement and keeps every episode of each drawn task
    (all agents, user rules and repetitions), so the comparisons stay paired.
  * The ablation agent `review` ran in a later job (7553887) with the same code apart from
    the new prompt, the same vLLM version, model snapshot, tasks and seeds; it is paired
    with the main run's base and clarify episodes by task.
  * Process metrics come from the logged trajectories; "asked" uses the detector (v2.1),
    not human labels.

Only the standard library is needed for the tables and numbers; figure1 needs matplotlib
(pinned in requirements-analysis.txt).
"""
import argparse
import collections
import csv
import datetime
import glob
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper")
B = 20000
SEED = 2026
USERS = ("proactive", "ondemand")
USER_LABEL = {"proactive": "Proactive", "ondemand": "On-demand"}
AGENT_LABEL = {"base": "Baseline", "review": "Review (ablation)", "clarify": "Clarify"}
MODELS = {  # key: (label, list of episode CSVs, agents in display order)
    "llama": ("Llama-3.1-8B-Instruct",
              ["results/main-llama3.1-8b-episodes.csv", "results/ablation-review-llama3.1-8b-episodes.csv"],
              ("base", "review", "clarify")),
    "gptoss": ("gpt-oss-20b", ["results/main-gpt-oss-20b-episodes.csv"], ("base", "clarify")),
}


# ---- data -------------------------------------------------------------------
def load(model):
    label, files, agents = MODELS[model]
    rows = []
    for path in files:
        with open(os.path.join(HERE, path), newline="") as f:
            rows.extend(csv.DictReader(f))
    for r in rows:
        if r.get("error"):
            raise SystemExit(f"{model}: episode with an error in the results: {r['task_id']}")
        for k in ("success", "rep", "target_questions", "n_writes", "n_tool_errors", "assistant_turns",
                  "user_replies", "n_candidates", "target_rank"):
            r[k] = int(r[k])
    keys = collections.Counter((r["task_id"], r["agent"], r["user_rule"], r["rep"]) for r in rows)
    dup = [k for k, n in keys.items() if n > 1]
    if dup:
        raise SystemExit(f"{model}: duplicate episodes, e.g. {dup[0]}")
    return rows


def pct(x):
    return 100.0 * x


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


class Boot:
    """Paired bootstrap over tasks for any statistic of the episode rows."""

    def __init__(self, rows, seed=SEED, b=B):
        self.by_task = collections.defaultdict(list)
        for r in rows:
            self.by_task[r["task_id"]].append(r)
        self.tasks = sorted(self.by_task)
        rng = random.Random(seed)
        n = len(self.tasks)
        # Each resample is stored as counts per task, so statistics are cheap to recompute.
        self.samples = []
        for _ in range(b):
            c = collections.Counter(rng.randrange(n) for _ in range(n))
            self.samples.append(c)

    def ci(self, stat):
        """stat(weights) -> value, where weights[i] = how often task i is drawn."""
        point = stat([1] * len(self.tasks))
        vals = sorted(stat([c.get(i, 0) for i in range(len(self.tasks))]) for c in self.samples)
        lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
        return point, lo, hi


def cell_counts(boot, keep):
    """Per task: (successes, episodes) for rows passing keep(r)."""
    return [(sum(r["success"] for r in boot.by_task[t] if keep(r)),
             sum(1 for r in boot.by_task[t] if keep(r))) for t in boot.tasks]


def weighted_rate(counts, w):
    num = sum(wi * a for wi, (a, _) in zip(w, counts))
    den = sum(wi * b for wi, (_, b) in zip(w, counts))
    return num / den if den else float("nan")


def success_stats(rows, agents):
    """S per (agent, user) on ambiguous tasks; Delta and D with CIs; every agent vs base and clarify vs review."""
    amb = [r for r in rows if r["kind"] == "ambiguous"]
    boot = Boot(amb)
    counts = {(a, u): cell_counts(boot, lambda r, a=a, u=u: r["agent"] == a and r["user_rule"] == u)
              for a in agents for u in USERS}
    out = {"S": {}, "n": {}, "diff": {}, "D": {}}
    for (a, u), c in counts.items():
        out["S"][f"{a}|{u}"] = boot.ci(lambda w, c=c: weighted_rate(c, w))
        out["n"][f"{a}|{u}"] = sum(b for _, b in c)
    pairs = [("clarify", "base")] + [(a, "base") for a in agents if a not in ("base", "clarify")] + \
            [("clarify", a) for a in agents if a not in ("base", "clarify")]
    for hi, lo in pairs:
        for u in USERS:
            ch, cl = counts[(hi, u)], counts[(lo, u)]
            out["diff"][f"{hi}-{lo}|{u}"] = boot.ci(lambda w, ch=ch, cl=cl: weighted_rate(ch, w) - weighted_rate(cl, w))
        cpo, cpl = counts[(hi, "proactive")], counts[(lo, "proactive")]
        coo, col = counts[(hi, "ondemand")], counts[(lo, "ondemand")]
        out["D"][f"{hi}-{lo}"] = boot.ci(lambda w, cpo=cpo, cpl=cpl, coo=coo, col=col:
                                         (weighted_rate(coo, w) - weighted_rate(col, w))
                                         - (weighted_rate(cpo, w) - weighted_rate(cpl, w)))
    # spread over the three repetitions (each repetition = 100 episodes per cell)
    out["rep_sd"] = {}
    for a in agents:
        for u in USERS:
            per_rep = [mean(r["success"] for r in amb if r["agent"] == a and r["user_rule"] == u and r["rep"] == k)
                       for k in sorted({r["rep"] for r in amb})]
            m = mean(per_rep)
            sd = (sum((x - m) ** 2 for x in per_rep) / (len(per_rep) - 1)) ** 0.5
            out["rep_sd"][f"{a}|{u}"] = (per_rep, sd)
    out["n_tasks"] = len(boot.tasks)
    return out


def control_success(rows, agents):
    ctl = [r for r in rows if r["kind"] == "control"]
    return {f"{a}|{u}": (mean(r["success"] for r in ctl if r["agent"] == a and r["user_rule"] == u),
                         sum(1 for r in ctl if r["agent"] == a and r["user_rule"] == u))
            for a in agents for u in USERS}


PROCESS = [  # key, label, which rows, per-episode value
    ("early_write", "Changed the table before the target was known", "ambiguous",
     lambda r: 1 if r["target_source_at_first_write"] == "none" else 0),
    ("multi_write", "Changed more than one appointment", "ambiguous", lambda r: 1 if r["n_writes"] > 1 else 0),
    ("asked_ondemand", "Asked for the target (on-demand user)", "ambiguous_ondemand",
     lambda r: 1 if r["target_questions"] > 0 else 0),
    ("unneeded_q", "Asked although the request was clear (controls)", "control",
     lambda r: 1 if r["target_questions"] > 0 else 0),
    ("gave_up", "User gave up", "ambiguous", lambda r: 1 if r["end_reason"] == "user_gave_up" else 0),
]
PROCESS_MEANS = [  # key, label, which rows, per-episode value (means, not shares)
    ("tool_errors", "Tool errors per episode", "ambiguous", lambda r: r["n_tool_errors"]),
    ("turns", "Assistant turns per episode", "ambiguous", lambda r: r["assistant_turns"]),
]


def select(rows, which):
    if which == "ambiguous":
        return [r for r in rows if r["kind"] == "ambiguous"]
    if which == "ambiguous_ondemand":
        return [r for r in rows if r["kind"] == "ambiguous" and r["user_rule"] == "ondemand"]
    return [r for r in rows if r["kind"] == "control"]


def process_stats(rows, agents):
    out = {}
    for key, label, which, f in PROCESS + PROCESS_MEANS:
        rs = select(rows, which)
        boot = Boot(rs, b=4000)  # 4,000 resamples are enough for the figure's error bars
        for a in agents:
            c = [(sum(f(r) for r in boot.by_task[t] if r["agent"] == a),
                  sum(1 for r in boot.by_task[t] if r["agent"] == a)) for t in boot.tasks]
            out[f"{key}|{a}"] = boot.ci(lambda w, c=c: weighted_rate(c, w)) + (sum(b for _, b in c),)
    # where the target came from at the first write, ambiguous tasks
    amb = select(rows, "ambiguous")
    for a in agents:
        rs = [r for r in amb if r["agent"] == a]
        cnt = collections.Counter(r["target_source_at_first_write"] or "no write" for r in rs)
        out[f"source|{a}"] = {k: (v, len(rs)) for k, v in cnt.items()}
    return out


DISAGG = [  # label, field, values
    ("Action", "action", [("cancel", "Cancel"), ("reschedule", "Reschedule")]),
    ("Request", "spec", [("none", "Nothing"), ("provider", "Doctor"), ("day", "Day")]),
    ("Matches", "n_candidates", [(2, "2"), (3, "3")]),
    ("Target rank", "target_rank", [(0, "1st"), (1, "2nd"), (2, "3rd")]),
]


def disagg_stats(rows, agents):
    amb = [r for r in rows if r["kind"] == "ambiguous"]
    out = []
    for group, field, values in DISAGG:
        for v, label in values:
            rs = [r for r in amb if r[field] == v]
            cells = {a: (mean(r["success"] for r in rs if r["agent"] == a),
                         sum(1 for r in rs if r["agent"] == a)) for a in agents}
            out.append((group, label, len({r["task_id"] for r in rs}), cells))
    return out


TRAJ_FILES = {"llama": ["results/main-llama3.1-8b.jsonl", "results/ablation-review-llama3.1-8b.jsonl"],
              "gptoss": ["results/main-gpt-oss-20b.jsonl"]}


def trajectory_stats(model):
    """Numbers that need the full conversations (JSONL), ambiguous tasks only:
    what the agent did before its first text reply, and which appointment an early write hit."""
    sys.path.insert(0, HERE)
    from make_tasks import candidates_of
    tasks = {}
    with open(os.path.join(HERE, "tasks_test.jsonl")) as f:
        for line in f:
            t = json.loads(line)
            tasks[t["task_id"]] = t
    rows = []
    for path in TRAJ_FILES[model]:
        with open(os.path.join(HERE, path)) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    out = {}
    for a in MODELS[model][2]:
        rs = [r for r in rows if r["agent"] == a and r["kind"] == "ambiguous"]
        listed_first = wrote_first = 0
        early = early_first = 0
        first_call_write = first_text_id = 0
        for r in rs:
            first = next((m for m in r["messages"][1:] if m["role"] == "assistant"), None)
            if first and first.get("tool_calls") and first["tool_calls"][0]["function"]["name"] != "list_appointments":
                first_call_write += 1
            text = next((m["content"] or "" for m in r["messages"][1:]
                         if m["role"] == "assistant" and not m.get("tool_calls")), "")
            first_text_id += bool(re.search(r"\bID\b|appointment_id", text))
            listed = wrote = False
            first_write = None
            for m in r["messages"][1:]:
                if m["role"] == "assistant" and not m.get("tool_calls"):
                    break  # first text reply
                if m["role"] == "assistant":
                    listed |= any(c["function"]["name"] == "list_appointments" for c in m["tool_calls"])
                if m["role"] == "tool":
                    try:
                        result = json.loads(m["content"])
                    except ValueError:
                        continue
                    if result.get("ok"):
                        wrote = True
            for m in r["messages"]:
                if m["role"] == "tool":
                    try:
                        result = json.loads(m["content"])
                    except ValueError:
                        continue
                    if result.get("ok"):
                        first_write = result["appointment"]["id"]
                        break
            listed_first += listed
            wrote_first += wrote
            if r["target_source_at_first_write"] == "none":
                early += 1
                early_first += first_write == candidates_of(tasks[r["task_id"]])[0]["id"]
        gave_up = {u: sum(1 for r in rs if r["user_rule"] == u and r["end_reason"] == "user_gave_up") for u in USERS}

        # After a write made before the target was known: does the user policy change what follows?
        def n_writes(r):
            n = 0
            for m in r["messages"]:
                if m["role"] == "tool":
                    try:
                        n += bool(json.loads(m["content"]).get("ok"))
                    except ValueError:
                        pass
            return n
        after_early = {}
        for u in USERS:
            e = [r for r in rs if r["user_rule"] == u and r["target_source_at_first_write"] == "none"]
            after_early[u] = {
                "early_writes": len(e),
                "success": sum(r["success"] for r in e),
                "target_disclosed_later": sum(1 for r in e if any(
                    m["role"] == "user" and m["content"].startswith("I mean the appointment") for m in r["messages"][2:])),
                "more_than_one_write": sum(1 for r in e if n_writes(r) > 1)}
        all_rows = [r for r in rows if r["agent"] == a]
        truncated = sum(r["stats"].get("truncated", 0) for r in all_rows)
        logged = any("truncated" in r["stats"] for r in all_rows) or \
            any(r.get("code_commit", "") and not r["code_commit"].startswith("ef025fc") for r in all_rows)
        out[a] = {"episodes": len(rs), "after_early_write": after_early, "first_call_is_write": first_call_write,
                  "first_text_mentions_id": first_text_id, "gave_up_by_user": gave_up,
                  "truncated_replies": truncated if logged else "not logged",
                  "listed_before_first_text": listed_first,
                  "wrote_before_first_text": wrote_first, "early_writes": early,
                  "early_writes_on_first_match": early_first}
    return out


# ---- formatting -------------------------------------------------------------
def f1(x):
    return f"{x:.1f}"


def sgn(x):
    s = f"{x:+.1f}"
    return s.replace("-", "$-$")


def ci_pp(t):
    point, lo, hi = t
    return f"{sgn(pct(point))} [{sgn(pct(lo))}, {sgn(pct(hi))}]"


def ci_row(t):
    """CI only, small, for the line under a point estimate."""
    _, lo, hi = t
    return r"{\scriptsize[" + sgn(pct(lo)) + ", " + sgn(pct(hi)) + "]}"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {os.path.relpath(path, HERE)}")


# ---- outputs ------------------------------------------------------------------
def table1(stats):
    L = [r"% Generated by analyze.py -- do not edit by hand.",
         r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{\textbf{User discloses}} \\ \cmidrule(l){2-3}",
         r"\textbf{Agent} & \textbf{Proactive} & \textbf{On-demand} \\"]
    for m in ("llama", "gptoss"):
        label, _, agents = MODELS[m]
        st = stats[m]
        L += [r"\midrule", r"\multicolumn{3}{@{}l}{\textit{" + label + r"}} \\"]
        for a in [a for a in agents if a != "review"]:
            L.append(f"{AGENT_LABEL[a]} & {f1(pct(st['S'][a + '|proactive'][0]))} & "
                     f"{f1(pct(st['S'][a + '|ondemand'][0]))} \\\\")
        d = [st["diff"][f"clarify-base|{u}"] for u in USERS]
        L.append(r"$\Delta_u$ (pp) & " + " & ".join(sgn(pct(x[0])) for x in d) + r" \\")
        L.append(r" & " + " & ".join(ci_row(x) for x in d) + r" \\")
        D = st["D"]["clarify-base"]
        L.append(r"$D$ (pp) & \multicolumn{2}{c}{" + sgn(pct(D[0])) + " " + ci_row(D) + r"} \\")
    n = stats["llama"]["n"]["base|proactive"]
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Task success (\%) on the 100 ambiguous test tasks, " + str(n) + r" episodes per cell "
          r"(100 tasks $\times$ 3 repetitions). $\Delta_u$ = Clarify $-$ Baseline under user rule $u$; "
          r"$D = \Delta_{\text{on-demand}} - \Delta_{\text{proactive}}$. Brackets: 95\% paired bootstrap "
          r"CIs over tasks (20{,}000 resamples), in percentage points (pp).}",
          r"\label{tab:main}", r"\end{table}", ""]
    return "\n".join(L)


def table2(st):
    rows = [("R $-$ B", "review-base"), ("C $-$ R", "clarify-review"), ("C $-$ B", "clarify-base")]
    L = [r"% Generated by analyze.py -- do not edit by hand.",
         r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"\textbf{Agent} & \textbf{Proactive} & \textbf{On-demand} \\ \midrule"]
    for a, short in (("base", "B"), ("review", "R"), ("clarify", "C")):
        L.append(f"{AGENT_LABEL[a].replace(' (ablation)', '')} ({short}) & {f1(pct(st['S'][a + '|proactive'][0]))} & "
                 f"{f1(pct(st['S'][a + '|ondemand'][0]))} \\\\")
    L += [r"\midrule", r"\multicolumn{3}{@{}l}{\textit{Differences (pp)}} \\"]
    for label, key in rows:
        d = [st["diff"][f"{key}|{u}"] for u in USERS]
        L.append(label + " & " + " & ".join(sgn(pct(x[0])) for x in d) + r" \\")
        L.append(" & " + " & ".join(ci_row(x) for x in d) + r" \\")
    L += [r"\midrule", r"\multicolumn{3}{@{}l}{\textit{$D$ = on-demand $-$ proactive difference (pp)}} \\"]
    for label, key in rows:
        D = st["D"][key]
        L.append(label + r" & \multicolumn{2}{c}{" + sgn(pct(D[0])) + " " + ci_row(D) + r"} \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Ablation on Llama-3.1-8B-Instruct, 100 ambiguous test tasks, 300 episodes per cell. "
          r"Review (R) replaces the clarify paragraph with a general instruction of the same length and "
          r"opening that does not mention several matches or asking. Success in \%; differences in "
          r"percentage points with 95\% paired bootstrap CIs.}",
          r"\label{tab:ablation}", r"\end{table}", ""]
    return "\n".join(L)


def table3(proc):
    cols = [("llama", a) for a in MODELS["llama"][2]] + [("gptoss", a) for a in MODELS["gptoss"][2]]
    L = [r"% Generated by analyze.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}l" + "c" * len(cols) + r"@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{Llama-3.1-8B-Instruct}} & \multicolumn{2}{c}{\textbf{gpt-oss-20b}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
         r"\textbf{Metric} & " + " & ".join(AGENT_LABEL[a].replace(" (ablation)", "") for _, a in cols) + r" \\",
         r"\midrule"]
    for key, label, which, _ in PROCESS:
        L.append(label + r" (\%) & " + " & ".join(f1(pct(proc[m][f"{key}|{a}"][0])) for m, a in cols) + r" \\")
    for key, label, which, _ in PROCESS_MEANS:
        L.append(label + " & " + " & ".join(f"{proc[m][f'{key}|{a}'][0]:.2f}" for m, a in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Multi-turn process metrics on ambiguous tasks (600 episodes per agent, both user rules), "
          r"except ``asked'' (on-demand user only, 300) and ``asked although the request was clear'' (the 20 "
          r"control tasks, 120). ``Asked'' is the target-question detector's decision, not a human label. "
          r"95\% CIs are shown in Figure~\ref{fig:process}.}",
          r"\label{tab:process}", r"\end{table*}", ""]
    return "\n".join(L)


def table4(dis, ctl):
    agents = MODELS["llama"][2]
    L = [r"% Generated by analyze.py -- do not edit by hand.",
         r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llr" + "c" * len(agents) + r"@{}}", r"\toprule",
         r"\textbf{Task type} & & \textbf{\#} & " + " & ".join(
             r"\textbf{" + AGENT_LABEL[a].replace(" (ablation)", "") + "}" for a in agents) + r" \\", r"\midrule"]
    last = None
    for group, label, ntask, cells in dis:
        g = group if group != last else ""
        if last is not None and group != last:
            L.append(r"\addlinespace")
        last = group
        L.append(f"{g} & {label} & {ntask} & " + " & ".join(f1(pct(cells[a][0])) for a in agents) + r" \\")
    L.append(r"\midrule")
    L.append(r"Control & & 20 & " + " & ".join(
        f1(pct(mean([ctl[f'{a}|{u}'][0] for u in USERS]))) for a in agents) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Success (\%) of Llama-3.1-8B-Instruct by task type, pooled over both user rules and "
          r"3 repetitions (6 episodes per task and agent); \# = number of test tasks. Request = what the request names. Matches = appointments that fit the request; "
          r"target rank = the target's position among them in the order the list tool returns them; "
          r"control = the request names the appointment.}",
          r"\label{tab:disagg}", r"\end{table}", ""]
    return "\n".join(L)


def figure1(proc, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figure1 skipped (pip install -r requirements-analysis.txt)")
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    metrics = [("early_write", "Changed table before\ntarget was known"),
               ("multi_write", "Changed more than\none appointment"),
               ("asked_ondemand", "Asked for the target\n(on-demand user)"),
               ("unneeded_q", "Asked although request\nwas clear (controls)")]
    series = [("llama", "base", "Llama Baseline", "#B8C2CC"), ("llama", "review", "Llama Review", "#6C8EBF"),
              ("llama", "clarify", "Llama Clarify", "#1F3A5F"), ("gptoss", "base", "gpt-oss Baseline", "#B9D7C4"),
              ("gptoss", "clarify", "gpt-oss Clarify", "#2E7D4F")]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    width = 0.16
    for j, (m, a, label, color) in enumerate(series):
        xs, ys, lo, hi = [], [], [], []
        for i, (key, _) in enumerate(metrics):
            point, l, h, _n = proc[m][f"{key}|{a}"]
            xs.append(i + (j - 2) * width)
            ys.append(100 * point)
            lo.append(100 * (point - l))
            hi.append(100 * (h - point))
        ax.bar(xs, ys, width, label=label, color=color, edgecolor="white", linewidth=0.4)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.5)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("% of episodes")
    ax.set_ylim(0, 100)
    ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})  # byte-identical reruns
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, HERE)}")


def parse_date(s):
    s = re.sub(r"\s+", " ", s.strip()).replace(" EST", "").replace(" EDT", "")
    for fmt in ("%a %b %d %I:%M:%S %p %Y", "%a %b %d %H:%M:%S %Y"):
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def compute_report():
    lines = ["# Compute used (generated by analyze.py from the job logs)", "",
             "Each job used one NVIDIA H100 80GB on PACE-ICE. Duration = from the first log line "
             "(after the job started) to the line `finished with status`; it includes vLLM start-up. "
             "Queue time is not counted.", "",
             "| Job log | Purpose | Episodes | Minutes | GPU-hours |", "|---|---|---|---|---|"]
    purpose = {"hello": "connectivity check", "6937766": "pipeline check (milestone)",
               "7471033": "Llama pilot, dev set", "7472044": "Llama main run, test set",
               "7553887": "Llama ablation (review), test set", "7496248": "gpt-oss check run, dev set"}
    total = 0.0
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "run-*.log")) + glob.glob(os.path.join(HERE, "hello-*.log"))):
        text = open(path, errors="replace").read()
        start = re.search(r"date: (.+)", text)
        end = re.search(r"finished with status \d+ at (.+)", text)
        eps = re.search(r"finished: ran (\d+) episodes", text)
        name = os.path.basename(path)
        job = re.search(r"(\d{7})", name).group(1)
        what = purpose.get(job) or ("hello" in name and purpose["hello"]) or \
            ("gpt-oss main run, test set part" if "gptoss" in name else "")
        if not (start and end):
            rows.append(f"| {name} | {what} | | (no start/end time in log) | |")
            continue
        t0, t1 = parse_date(start.group(1)), parse_date(end.group(1))
        minutes = (t1 - t0).total_seconds() / 60
        total += minutes / 60
        rows.append(f"| {name} | {what} | {eps.group(1) if eps else ''} | {minutes:.1f} | {minutes / 60:.2f} |")
    lines += rows + [f"| **Total** | | | | **{total:.2f}** |", "",
                     "One more job (7553672) failed within seconds because the submitting account had no "
                     "vLLM environment; its log was deleted. No API services were used.", ""]
    return "\n".join(lines), total


def numbers_md(stats, ctl, proc, dis, total_gpu, traj=None):
    L = ["# Numbers for the paper (generated by analyze.py -- do not edit by hand)", "",
         "S = task success; ambiguous test tasks unless noted; CIs = 95% paired bootstrap over tasks "
         f"({B:,} resamples, seed {SEED}). pp = percentage points.", ""]
    for m in ("llama", "gptoss"):
        label, _, agents = MODELS[m]
        st = stats[m]
        L += [f"## {label}", "", "| Agent | User | S (%) | n | per-repetition S (%) | SD over reps (pp) |", "|---|---|---|---|---|---|"]
        for a in agents:
            for u in USERS:
                k = f"{a}|{u}"
                reps, sd = st["rep_sd"][k]
                L.append(f"| {a} | {u} | {f1(pct(st['S'][k][0]))} [{f1(pct(st['S'][k][1]))}, {f1(pct(st['S'][k][2]))}] | "
                         f"{st['n'][k]} | {', '.join(f1(pct(x)) for x in reps)} | {f1(pct(sd))} |")
        L += ["", "| Contrast | Proactive (pp) | On-demand (pp) | D (pp) |", "|---|---|---|---|"]
        for key in st["D"]:
            L.append(f"| {key} | {ci_pp(st['diff'][key + '|proactive'])} | {ci_pp(st['diff'][key + '|ondemand'])} | "
                     f"{ci_pp(st['D'][key])} |".replace("$-$", "-"))
        L += ["", "Control tasks (20 tasks x 3 reps = 60 episodes per cell): " + "; ".join(
            f"{a}/{u} {f1(pct(ctl[m][f'{a}|{u}'][0]))}%" for a in agents for u in USERS), ""]
        L += ["Process metrics (point [95% CI], n episodes):", ""]
        for key, label2, _, _ in PROCESS:
            L.append(f"- {label2}: " + "; ".join(
                f"{a} {f1(pct(proc[m][f'{key}|{a}'][0]))}% [{f1(pct(proc[m][f'{key}|{a}'][1]))}, "
                f"{f1(pct(proc[m][f'{key}|{a}'][2]))}] (n={proc[m][f'{key}|{a}'][3]})" for a in agents))
        for key, label2, _, _ in PROCESS_MEANS:
            L.append(f"- {label2}: " + "; ".join(f"{a} {proc[m][f'{key}|{a}'][0]:.2f}" for a in agents))
        L.append("- Target source at the first write: " + "; ".join(
            f"{a}: " + ", ".join(f"{k} {v}/{n}" for k, (v, n) in sorted(proc[m][f'source|{a}'].items()))
            for a in agents))
        L.append("")
    if traj:
        L += ["## Before the first text reply (ambiguous tasks, from the conversations)", ""]
        for m in traj:
            for a, t in traj[m].items():
                L.append(f"- {MODELS[m][0]} {a}: first call was cancel/reschedule in {t['first_call_is_write']}/"
                         f"{t['episodes']}; first text reply mentions an ID in {t['first_text_mentions_id']}/"
                         f"{t['episodes']}; user gave up: {t['gave_up_by_user']}; replies cut at max_tokens (all tasks): "
                         f"{t['truncated_replies']}")
                for u, x in t["after_early_write"].items():
                    if x["early_writes"]:
                        L.append(f"- {MODELS[m][0]} {a}, {u} user, after a write made before the target was known: "
                                 f"{x['early_writes']} episodes, target disclosed later in {x['target_disclosed_later']}, "
                                 f"more than one write in {x['more_than_one_write']}, success in {x['success']}")
                L.append(f"- {MODELS[m][0]} {a}: called list_appointments before its first text reply in "
                         f"{t['listed_before_first_text']}/{t['episodes']}; changed the table before its first text "
                         f"reply in {t['wrote_before_first_text']}/{t['episodes']}; of {t['early_writes']} writes made "
                         f"before the target was known, {t['early_writes_on_first_match']} hit the first matching appointment")
        L.append("")
    L += ["## Llama by task type (Table 4)", ""]
    for group, label, ntask, cells in dis:
        L.append(f"- {group} = {label} ({ntask} tasks): " + "; ".join(
            f"{a} {f1(pct(v))}% (n={n})" for a, (v, n) in cells.items()))
    L += ["", f"## Compute", "", f"Total GPU time over all jobs: {total_gpu:.2f} GPU-hours (see paper/compute.md).", ""]
    return "\n".join(L)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["table1", "table2", "table3", "table4", "figure1", "numbers", "compute"])
    args = parser.parse_args(argv)
    want = lambda name: args.only in (None, name)

    data = {m: load(m) for m in MODELS}
    stats, ctl, proc = {}, {}, {}
    if want("table1") or want("table2") or want("numbers"):
        stats = {m: success_stats(data[m], MODELS[m][2]) for m in MODELS}
    if want("table4") or want("numbers"):
        ctl = {m: control_success(data[m], MODELS[m][2]) for m in MODELS}
    if want("table3") or want("figure1") or want("numbers"):
        proc = {m: process_stats(data[m], MODELS[m][2]) for m in MODELS}
    dis = disagg_stats(data["llama"], MODELS["llama"][2]) if (want("table4") or want("numbers")) else None

    if want("table1"):
        write(os.path.join(OUT, "tables", "table1_main.tex"), table1(stats))
    if want("table2"):
        write(os.path.join(OUT, "tables", "table2_ablation.tex"), table2(stats["llama"]))
    if want("table3"):
        write(os.path.join(OUT, "tables", "table3_process.tex"), table3(proc))
    if want("table4"):
        write(os.path.join(OUT, "tables", "table4_disagg.tex"), table4(dis, ctl["llama"]))
    if want("figure1"):
        figure1(proc, os.path.join(OUT, "figures", "figure1_process.pdf"))
    report, total = compute_report()
    if want("compute") or want("numbers"):
        write(os.path.join(OUT, "compute.md"), report)
    if want("numbers"):
        traj = {m: trajectory_stats(m) for m in MODELS}
        write(os.path.join(OUT, "numbers.md"), numbers_md(stats, ctl, proc, dis, total, traj))
        js = {"success": {m: {k: list(v) for k, v in stats[m]["S"].items()} for m in stats},
              "differences": {m: {k: list(v) for k, v in stats[m]["diff"].items()} for m in stats},
              "D": {m: {k: list(v) for k, v in stats[m]["D"].items()} for m in stats},
              "control_success": ctl, "trajectory": traj, "gpu_hours_total": round(total, 2)}
        write(os.path.join(OUT, "numbers.json"), json.dumps(js, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
