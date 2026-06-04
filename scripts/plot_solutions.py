#!/usr/bin/env python3
"""Plot per-server load bar charts for the best stored solutions.

For every m in results_jobs{0,1}/m{N}.json that contains a solution array,
render a bar chart of total load per server and save to
images/solutions_<dataset>/server_loads_m{N}.png.

Usage:
  python scripts/plot_solutions.py                 # both jobs0 and jobs1
  python scripts/plot_solutions.py jobs0           # only jobs0
  python scripts/plot_solutions.py jobs1 11 16     # only jobs1 m=11 and m=16
  python scripts/plot_solutions.py jobs0.txt 7     # explicit jobs file + m
"""

import json
import os
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def load_jobs(path):
    vals = []
    with open(path) as f:
        for line in f:
            vals.extend(int(x) for x in line.split())
    return vals


def server_loads(solution, jobs, m):
    loads = [0] * m
    for task_idx, server in enumerate(solution):
        loads[server] += jobs[task_idx]
    return loads


def plot_one(m, loads, makespan, out_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    x = list(range(m))
    bars = ax.bar(x, loads, color="steelblue", edgecolor="black", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([f"С{i}" for i in x])
    ax.set_xlabel("Сервер")
    ax.set_ylabel("Укупно време (милисекунде)")
    ax.set_title(f"Расподела оптерећења по серверима \u2014 {m} сервера")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ymax = max(loads) if loads else 1
    for bar, load in zip(bars, loads):
        h = bar.get_height()
        cx = bar.get_x() + bar.get_width() / 2
        label = f"{load:,}"
        if h >= 0.15 * ymax:
            ax.text(cx, h / 2, label, rotation=90, ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold")
        else:
            ax.text(cx, h + 0.01 * ymax, label, rotation=90, ha="center",
                    va="bottom", color="black", fontsize=8, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}", file=sys.stderr)


def m_from_filename(name):
    match = re.match(r"m(\d+)\.json$", name)
    return int(match.group(1)) if match else None


def process(jobs_label, jobs_path, target_ms):
    jobs = load_jobs(jobs_path)
    results_dir = f"results_{jobs_label}"
    if not os.path.isdir(results_dir):
        print(f"skipping {jobs_label}: {results_dir}/ missing", file=sys.stderr)
        return
    out_dir = os.path.join("images", f"solutions_{jobs_label}")

    available = sorted(
        m for m in (m_from_filename(f) for f in os.listdir(results_dir))
        if m is not None
    )
    ms = target_ms if target_ms else available
    print(f"{jobs_label}: rendering m \u2208 {ms}", file=sys.stderr)

    for m in ms:
        json_path = os.path.join(results_dir, f"m{m}.json")
        if not os.path.isfile(json_path):
            print(f"  m={m}: {json_path} not found", file=sys.stderr)
            continue
        with open(json_path) as f:
            data = json.load(f)
        sol = data.get("solution")
        if not sol:
            print(f"  m={m}: no solution array stored", file=sys.stderr)
            continue
        if len(sol) != len(jobs):
            print(f"  m={m}: solution length {len(sol)} != jobs length "
                  f"{len(jobs)} \u2014 mismatched dataset?", file=sys.stderr)
            continue
        loads = server_loads(sol, jobs, m)
        makespan = max(loads)
        recorded = data.get("best_fitness")
        if recorded is not None and recorded != makespan:
            print(f"  m={m}: WARNING recorded fitness {recorded:,} != "
                  f"recomputed makespan {makespan:,}", file=sys.stderr)
        out = os.path.join(out_dir, f"server_loads_m{m}.png")
        plot_one(m, loads, makespan, out)


def main():
    args = sys.argv[1:]
    datasets = []
    ms = []
    for a in args:
        low = a.lower()
        if low in ("jobs0", "jobs1"):
            datasets.append((low, f"{low}.txt"))
        elif low.endswith(".txt"):
            base = os.path.splitext(os.path.basename(a))[0]
            datasets.append((base, a))
        else:
            try:
                ms.append(int(a))
            except ValueError:
                print(f"unrecognized argument: {a}", file=sys.stderr)
                sys.exit(1)

    if not datasets:
        datasets = [("jobs0", "jobs0.txt"), ("jobs1", "jobs1.txt")]

    for label, path in datasets:
        if not os.path.isfile(path):
            print(f"skipping {label}: {path} missing", file=sys.stderr)
            continue
        process(label, path, ms)


if __name__ == "__main__":
    main()
