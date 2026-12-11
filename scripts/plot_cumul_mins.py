#!/usr/bin/env python3
"""Plot cumulative-minimum makespan curves.

Every input shares one sparse schema (best_fitness, change_gens,
change_values, ...), so each positional argument is one such JSON file: a
single file draws one curve, two or more are overlaid on the same axes. The
output path is required.

Usage:
  python scripts/plot_cumul_mins.py FILE [FILE ...] --out PATH [options]

Options:
  --out PATH    output image path (required)
  --log         logarithmic x-axis (default: linear)
  --jobs PATH   job-durations file; supplying it draws the theoretical-min
                line ceil(total_workload / m).
  --label STR   legend label for the NEXT input file (default: filename +
                best_fitness). Repeatable, one per file.

m (server count) is parsed from each input filename's mN token; it sets the
title and the theoretical-min line, so every file must carry a parseable mN
and overlaid files must share the same m.
"""

import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from jobsio import load_jobs
from plotstyle import FIGSIZE, DPI, MillionsFormatter


def parse_m(name):
    """Server count from a result filename's mN token, or None if absent."""
    match = re.search(r"(?:^|[_])m(\d+)(?:[._]|$)", name)
    return int(match.group(1)) if match else None


def load_curve(path):
    with open(path) as f:
        data = json.load(f)
    if "change_gens" not in data or "change_values" not in data:
        sys.exit(f"error: {path}: missing change_gens/change_values")
    return data


def curve_xy(data, log_x):
    """Return (gens, values); shift gens by 1 on log-x so gen 0 lands at x=1."""
    gens = list(data["change_gens"])
    values = list(data["change_values"])
    if log_x:
        gens = [g + 1 for g in gens]
    return gens, values


def theoretical_min(jobs_path, m):
    return math.ceil(sum(load_jobs(jobs_path)) / m)


def render(sources, out, log_x, theory_opt, title):
    """sources: list of (label, gens, values). Draws all curves + theory line."""
    fig, ax = plt.subplots(figsize=FIGSIZE)

    single_x = None
    for label, gens, values in sources:
        if len(values) == 1:                     # best found at gen 0, never improved
            ax.scatter(gens, values, s=120, zorder=5, label=label)
            single_x = gens[0]
        else:
            ax.step(gens, values, where="post", linewidth=1.4, label=label)

    if theory_opt is not None:
        ax.axhline(theory_opt, color="black", linestyle="--", linewidth=0.8,
                   label=f"теоријски минимум ({theory_opt:,})")

    ax.set_xlabel("Генерација" + (" (логаритамска размера)" if log_x else ""))
    ax.set_ylabel("Време извршавања (милисекунде)")
    ax.set_title(title)
    if log_x:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(sources) == 1 and single_x is not None:
            ax.set_xlim(single_x - 0.5, single_x + 1)
    ax.yaxis.set_major_formatter(MillionsFormatter())
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="upper right")
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"saved {out} ({len(sources)} curve(s))", file=sys.stderr)


def main():
    args = sys.argv[1:]
    items = []            # list of (path, label_override_or_None)
    out = None
    log_x = False
    jobs_path = None
    pending_label = None

    def need_value(flag, idx):
        if idx + 1 >= len(args):
            sys.exit(f"error: {flag} requires a value")
        return args[idx + 1]

    i = 0
    while i < len(args):
        a = args[i]
        if a == "--out":
            out = need_value(a, i); i += 1
        elif a == "--log":
            log_x = True
        elif a == "--jobs":
            jobs_path = need_value(a, i); i += 1
        elif a == "--label":
            pending_label = need_value(a, i); i += 1
        elif a.startswith("--"):
            sys.exit(f"error: unrecognized argument: {a}")
        else:
            items.append((a, pending_label)); pending_label = None
        i += 1

    if not items:
        sys.exit("error: no input JSON files given")
    if out is None:
        sys.exit("error: --out PATH is required")

    # m (server count) comes from each filename's mN token; it drives both the
    # title and the theoretical-min line, so it must be present and unambiguous.
    m_by_path = {p: parse_m(os.path.basename(p)) for p, _ in items}
    missing = [p for p, v in m_by_path.items() if v is None]
    if missing:
        names = ", ".join(os.path.basename(p) for p in missing)
        sys.exit(f"error: cannot parse m from filename(s): {names}")
    distinct = set(m_by_path.values())
    if len(distinct) > 1:
        sys.exit(f"error: input files have differing m ({sorted(distinct)}); "
                 "expected one server count per plot")
    m = next(iter(distinct))

    theory_opt = theoretical_min(jobs_path, m) if jobs_path else None
    title = f"Кумулативни минимум — {m} сервера"

    sources = []
    for path, label in items:
        data = load_curve(path)
        gens, values = curve_xy(data, log_x)
        if label is None:
            if len(items) == 1 and len(values) == 1:
                # Lone curve that never improved past its initial value: label
                # it with the result itself rather than the source filename.
                bf = data.get("best_fitness", values[0])
                found_gen = data["change_gens"][0]
                label = f"најбоље ({bf:,})  (нађено на генерацији {found_gen:,})"
            elif len(items) > 1:
                label = os.path.splitext(os.path.basename(path))[0]
                bf = data.get("best_fitness")
                if bf is not None:
                    label = f"{label} ({bf:,})"
            # else: lone multi-point curve with no explicit label — leave
            # unlabeled so it's excluded from the legend.
        sources.append((label, gens, values))

    render(sources, out, log_x, theory_opt, title)


if __name__ == "__main__":
    main()
