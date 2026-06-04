#!/usr/bin/env python3
"""Plot cumulative-minimum makespan curves.

Per-dataset defaults (no overrides):
  jobs0 → linear x-axis, no theoretical-minimum reference line
  jobs1 → log x-axis,    with theoretical-minimum reference line

Modes:
  1) Per-dataset bulk:
       python scripts/plot_cumul_mins.py                # both jobs0 + jobs1, every m
       python scripts/plot_cumul_mins.py jobs1          # all jobs1 m's
       python scripts/plot_cumul_mins.py jobs0 11 16    # jobs0 m=11 and m=16
     Reads results_<dataset>/m{N}.json, writes
     images/cumulative_mins_<dataset>/cumul_mins_m{N}[suffix].png.

  2) Sidecar file:
       python scripts/plot_cumul_mins.py --file PATH --m M [--dataset jobs1]
     Writes images/cumulative_mins_<dataset>/<basename-of-PATH>[suffix].png.

  3) Combined overlay:
       python scripts/plot_cumul_mins.py --combine --m M [--dataset jobs1] \\
              11 --file curves/other.json
     Overlays one curve per source (only the first/best curve per source).
     Output goes to --out PATH (default:
     images/cumulative_mins_<dataset>/combined_m{M}[suffix].png).

  4) Std-vs-mini comparison (jobs1 only):
       python scripts/plot_cumul_mins.py --compare              # all jobs1 m's
       python scripts/plot_cumul_mins.py --compare 11 16        # subset
     For each m, auto-locates the std-GA dense per-restart curve and the
     mini-GA sparse cumulative curve, overlays them, and writes to
     images/cumulative_mins_jobs1/compare_m{N}_logx.png.

Flags:
  --out PATH    override output path (combine mode)
  --label STR   label for the NEXT --file (override default)
  --dataset DS  dataset for --file/--combine theoretical-min and axis defaults
                (jobs0 or jobs1; defaults to jobs1)
"""

import json
import math
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

DATASETS = ("jobs0", "jobs1")

DATASET_DEFAULTS = {
    # ds: (log_x, show_theoretical_line)
    "jobs0": (False, False),
    "jobs1": (True, True),
}


def jobs_path(ds):
    return f"{ds}.txt"


def results_dir(ds):
    return f"results_{ds}"


def out_dir(ds):
    return os.path.join("images", f"cumulative_mins_{ds}")


def _single_curve(data):
    """Return the one best curve dict, supporting both JSON schemas, or None.

    New schema stores a single sparse curve at the top level (no "curves"
    array). Legacy schema stored a list under "curves"; its first entry is
    the best (fastest-converging) one.
    """
    curves = data.get("curves")
    if curves is not None:                       # legacy multi-curve schema
        return curves[0] if curves else None
    if "change_gens" in data:                    # new sparse schema
        return {"converge_gen": data.get("converge_gen", 0),
                "change_gens": data["change_gens"],
                "change_values": data["change_values"]}
    if "values" in data:                         # legacy bare dense curve
        return {"converge_gen": data.get("converge_gen", 0),
                "values": data["values"]}
    return None


def _curves_list(data):
    """Adapter returning a list of 0 or 1 curve (the best) for either schema."""
    c = _single_curve(data)
    return [c] if c else []


def total_workload(ds):
    total = 0
    with open(jobs_path(ds)) as f:
        for line in f:
            total += sum(int(x) for x in line.split())
    return total


def theoretical_min(ds, m):
    return math.ceil(total_workload(ds) / m)


def _curve_to_step(curve, log_x):
    """Return (gens, values, is_sparse).

    Sparse  : {"change_gens": [...], "change_values": [...]} → step plot.
    Legacy  : {"values": [v0, v1, ...]} → dense plot.

    For log-x we cannot start at gen 0; shift by 1 so the first sample
    lands on x=1.
    """
    if "change_gens" in curve and "change_values" in curve:
        gens = list(curve["change_gens"])
        values = list(curve["change_values"])
        if log_x:
            gens = [g + 1 for g in gens]
        return gens, values, True
    else:
        values = curve["values"]
        gens = list(range(1, len(values) + 1)) if log_x else list(range(len(values)))
        return gens, values, False


def _render(curves, opt, title, out_path, log_x, show_theor):
    fig, ax = plt.subplots(figsize=(12, 7))

    curve = curves[0]
    gens, values, sparse = _curve_to_step(curve, log_x)
    has_label = False
    if len(values) == 1:
        # single-point curve: best found at gen 0 (or x=1 on log-x).
        x0 = gens[0]
        ax.scatter([x0], [values[0]], s=120, color="tab:blue", zorder=5,
                   label=f"најбоље ({values[0]:,})  (нађено на генерацији 0)")
        # leave a bit of horizontal padding so the dot isn't pinned to the axis
        if not log_x:
            ax.set_xlim(-0.5, 1)
        has_label = True
    elif sparse:
        ax.step(gens, values, where="post", linewidth=1.2)
    else:
        ax.plot(gens, values, linewidth=1.2)

    if show_theor:
        ax.axhline(opt, color="black", linestyle="--", linewidth=0.8,
                   label=f"теоријски минимум ({opt:,})")
        has_label = True

    ax.set_xlabel("Генерација" + (" (логаритамска размера)" if log_x else ""))
    ax.set_ylabel("Време извршавања (милисекунде)")
    ax.set_title(title)
    if log_x:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    if has_label:
        ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    if "change_gens" in curve:
        desc = (f"{len(curve['change_gens']):,} change points, "
                f"converge_gen={curve.get('converge_gen')}")
    else:
        desc = f"{len(curve['values']):,} dense gens"
    print(f"saved {out_path} (best curve only, {desc})", file=sys.stderr)


def _suffix(log_x):
    return "_logx" if log_x else ""


def plot_for_m(ds, m):
    log_x, show_theor = DATASET_DEFAULTS[ds]
    json_path = os.path.join(results_dir(ds), f"m{m}.json")
    if not os.path.isfile(json_path):
        print(f"{ds} m={m}: {json_path} not found", file=sys.stderr)
        return
    with open(json_path) as f:
        data = json.load(f)
    curves = _curves_list(data)
    if not curves:
        print(f"{ds} m={m}: no curves stored in {json_path}", file=sys.stderr)
        return
    opt = theoretical_min(ds, m)
    out = os.path.join(out_dir(ds), f"cumul_mins_m{m}{_suffix(log_x)}.png")
    title = f"Кумулативни минимум — {m} сервера"
    _render(curves, opt, title, out, log_x, show_theor)


def plot_for_file(path, m, ds):
    log_x, show_theor = DATASET_DEFAULTS[ds]
    with open(path) as f:
        data = json.load(f)
    curves = _curves_list(data)
    if not curves:
        print(f"{path}: no curves stored", file=sys.stderr)
        return
    opt = theoretical_min(ds, m)
    base = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(out_dir(ds), f"{base}{_suffix(log_x)}.png")
    title = (f"Кумулативни минимум — {m} сервера"
             f"\nиз {os.path.basename(path)}")
    _render(curves, opt, title, out, log_x, show_theor)


def plot_combined(sources, m, ds, out):
    """sources: list of (label, curves_list). Plots first curve per source."""
    log_x, show_theor = DATASET_DEFAULTS[ds]
    fig, ax = plt.subplots(figsize=(12, 7))

    for label, curves in sources:
        curve = curves[0]
        gens, values, sparse = _curve_to_step(curve, log_x)
        if sparse:
            ax.step(gens, values, where="post", label=label, linewidth=1.4)
        else:
            ax.plot(gens, values, label=label, linewidth=1.4)

    opt = theoretical_min(ds, m)
    if show_theor:
        ax.axhline(opt, color="black", linestyle="--", linewidth=0.8,
                   label=f"теоријски минимум ({opt:,})")

    ax.set_xlabel("Генерација" + (" (логаритамска размера)" if log_x else ""))
    ax.set_ylabel("Време извршавања (милисекунде)")
    ax.set_title(f"Кумулативни минимум — {m} сервера")
    if log_x:
        ax.set_xscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out} ({len(sources)} source(s))", file=sys.stderr)


def _scan_sidecars(kind, m):
    """Yield (path, data) for curves/ sidecars matching kind and m."""
    if not os.path.isdir("curves"):
        return
    for f in sorted(os.listdir("curves")):
        if not f.endswith(".json"):
            continue
        # filename convention: std12h_m{N}.json, miniga12h*_m{N}*.json
        prefix_ok = (
            (kind == "std" and f.startswith("std")) or
            (kind == "mini" and f.startswith("mini"))
        )
        if not prefix_ok:
            continue
        # extract m: look for `_m<digits>` followed by . or _ or end
        import re
        match = re.search(r"_m(\d+)(?:[._]|$)", f)
        if not match or int(match.group(1)) != m:
            continue
        path = os.path.join("curves", f)
        try:
            data = json.load(open(path))
        except (OSError, json.JSONDecodeError):
            continue
        yield path, data


def _resolve_curve(ds, m, kind):
    """Return (curve_dict, best_fitness, source_label) for the given kind, or None.

    Provenance, not curve representation, determines the kind (all curves are
    now stored sparsely): results_<ds>/mN.json is the standard GA's output;
    curves/ sidecars are classified by filename prefix (std* / mini*).
    """
    # 1) the standard GA writes results_<ds>/mN.json — use it for kind "std".
    if kind == "std":
        main_path = os.path.join(results_dir(ds), f"m{m}.json")
        if os.path.isfile(main_path):
            try:
                data = json.load(open(main_path))
                curves = _curves_list(data)
                if curves:
                    return curves[0], data["best_fitness"], f"results_{ds}/m{m}.json"
            except (OSError, json.JSONDecodeError):
                pass
    # 2) fall back to sidecars in curves/ (already filtered to kind by prefix).
    best = None
    for path, data in _scan_sidecars(kind, m):
        curves = _curves_list(data)
        if not curves:
            continue
        fit = data.get("best_fitness")
        if best is None or (fit is not None and fit < best[1]):
            best = (curves[0], fit, os.path.basename(path))
    return best


def compare_for_m(ds, m):
    """Overlay the std-GA and mini-GA curves for m on a single plot."""
    log_x, show_theor = DATASET_DEFAULTS[ds]
    std = _resolve_curve(ds, m, "std")
    mini = _resolve_curve(ds, m, "mini")
    if std is None and mini is None:
        print(f"{ds} m={m}: no std or mini curves found", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    for spec, color, name in (
        (std, "tab:orange", "стандардни ГА"),
        (mini, "tab:blue", "мини ГА"),
    ):
        if spec is None:
            continue
        curve, fit, src = spec
        gens, values, sparse = _curve_to_step(curve, log_x)
        label = f"{name} ({fit:,})"
        if sparse:
            ax.step(gens, values, where="post", color=color, linewidth=1.4,
                    label=label)
        else:
            ax.plot(gens, values, color=color, linewidth=1.4, label=label)

    opt = theoretical_min(ds, m)
    if show_theor:
        ax.axhline(opt, color="black", linestyle="--", linewidth=0.8,
                   label=f"теоријски минимум ({opt:,})")

    ax.set_xlabel("Генерација" + (" (логаритамска размера)" if log_x else ""))
    ax.set_ylabel("Време извршавања (милисекунде)")
    ax.set_title(f"Поређење стандардног и мини ГА — {m} сервера")
    if log_x:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(out_dir(ds), f"compare_m{m}{_suffix(log_x)}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close(fig)
    std_desc = "std=missing" if std is None else f"std←{std[2]}"
    mini_desc = "mini=missing" if mini is None else f"mini←{mini[2]}"
    print(f"saved {out} ({std_desc}, {mini_desc})", file=sys.stderr)


def _available_ms(ds):
    rd = results_dir(ds)
    if not os.path.isdir(rd):
        return []
    out = []
    for f in os.listdir(rd):
        if f.startswith("m") and f.endswith(".json"):
            try:
                out.append(int(f[1:-5]))
            except ValueError:
                pass
    return sorted(out)


def main():
    args = sys.argv[1:]

    ms = []
    files = []            # list of (path, label_override_or_None)
    file_m = None
    out_path = None
    combine = False
    compare = False
    pending_label = None
    datasets = []
    sidecar_ds = None

    i = 0
    while i < len(args):
        a = args[i]
        if a == "--combine":
            combine = True
        elif a == "--compare":
            compare = True
        elif a == "--out" and i + 1 < len(args):
            out_path = args[i + 1]; i += 1
        elif a == "--label" and i + 1 < len(args):
            pending_label = args[i + 1]; i += 1
        elif a == "--file" and i + 1 < len(args):
            files.append((args[i + 1], pending_label))
            pending_label = None; i += 1
        elif a == "--m" and i + 1 < len(args):
            file_m = int(args[i + 1]); i += 1
        elif a == "--dataset" and i + 1 < len(args):
            sidecar_ds = args[i + 1]; i += 1
        elif a.lower() in DATASETS:
            datasets.append(a.lower())
        else:
            try:
                ms.append(int(a))
            except ValueError:
                print(f"unrecognized argument: {a}", file=sys.stderr)
                sys.exit(2)
        i += 1

    if compare:
        ds = sidecar_ds or (datasets[0] if datasets else "jobs1")
        target_ms = ms if ms else _available_ms(ds)
        print(f"{ds}: comparing std vs mini for m ∈ {target_ms}", file=sys.stderr)
        for m in target_ms:
            compare_for_m(ds, m)
        return

    if files or combine:
        ds = sidecar_ds or (datasets[0] if datasets else "jobs1")
        if file_m is None:
            print("error: --file/--combine require --m N", file=sys.stderr)
            sys.exit(1)
        if combine:
            sources = []
            for m in ms:
                path = os.path.join(results_dir(ds), f"m{m}.json")
                if not os.path.isfile(path):
                    continue
                data = json.load(open(path))
                curves = _curves_list(data)
                if curves:
                    sources.append(
                        (f"m={m} најбоље на диску ({data['best_fitness']:,})",
                         curves))
            for path, lbl in files:
                data = json.load(open(path))
                curves = _curves_list(data)
                if curves:
                    lbl = lbl or os.path.splitext(os.path.basename(path))[0]
                    lbl = f"{lbl} ({data.get('best_fitness', '?'):,})"
                    sources.append((lbl, curves))
            if not sources:
                print("error: --combine got no curves to plot", file=sys.stderr)
                sys.exit(1)
            if out_path is None:
                log_x, _ = DATASET_DEFAULTS[ds]
                out_path = os.path.join(
                    out_dir(ds), f"combined_m{file_m}{_suffix(log_x)}.png")
            plot_combined(sources, file_m, ds, out_path)
        else:
            for path, _ in files:
                plot_for_file(path, file_m, ds)
        return

    if not datasets:
        datasets = list(DATASETS)
    for ds in datasets:
        if not os.path.isfile(jobs_path(ds)):
            print(f"skipping {ds}: {jobs_path(ds)} missing", file=sys.stderr)
            continue
        log_x, show_theor = DATASET_DEFAULTS[ds]
        target_ms = ms if ms else _available_ms(ds)
        print(f"{ds}: rendering m ∈ {target_ms} "
              f"(log_x={log_x}, theoretical_line={show_theor})",
              file=sys.stderr)
        for m in target_ms:
            plot_for_m(ds, m)


if __name__ == "__main__":
    main()
