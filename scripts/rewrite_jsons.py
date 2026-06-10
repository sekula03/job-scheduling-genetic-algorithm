#!/usr/bin/env python3
"""Rewrite result/curve JSONs to the single sparse-curve schema.

Old schema (per-m result files and curves/ sidecars):
    {... "curves": [ {"converge_gen": G, "values": [v0, v1, ...]}, ... ]}
  or sparse curves:
    {... "curves": [ {"converge_gen": G, "change_gens":[...], "change_values":[...]}, ...]}

New schema: a single best curve, stored sparsely at the top level (no
"curves" array). The best curve is the first stored one (all stored
curves share best_fitness).

    {
      "best_fitness": <int>,
      "unique_solutions": <int>,   # result files only
      "solution": [...],           # result files only
      "change_gens": [...],
      "change_values": [...]
    }

Dense "values" are compressed to transition points (the curve is a step
function, so this is lossless). Files already in the new schema are left
untouched.

Usage:
    python scripts/rewrite_jsons.py                 # default targets
    python scripts/rewrite_jsons.py results_jobs1 curves
    python scripts/rewrite_jsons.py --dry-run
"""

import json
import os
import sys

DEFAULT_TARGETS = ["results_jobs0", "results_jobs1", "curves"]


def sparsify(values):
    """Dense step-function values -> (change_gens, change_values)."""
    gens, vals = [], []
    for g, v in enumerate(values):
        if not vals or v != vals[-1]:
            gens.append(g)
            vals.append(v)
    return gens, vals


def best_curve(curves):
    """Pick the best curve: the first stored one."""
    return curves[0]


def to_sparse(curve):
    """Return (change_gens, change_values) for one curve."""
    if "change_gens" in curve and "change_values" in curve:
        return list(curve["change_gens"]), list(curve["change_values"])
    return sparsify(curve.get("values", []))


def render(data):
    """Build the new-schema JSON text, matching genalg's output layout."""
    lines = ["{"]
    lines.append(f'  "best_fitness": {data["best_fitness"]},')

    has_solution = "solution" in data
    if has_solution:
        lines.append(f'  "unique_solutions": {data.get("unique_solutions", 0)},')
        sol = ", ".join(str(x) for x in data["solution"])
        lines.append(f'  "solution": [{sol}],')

    curves = data.get("curves", [])
    if curves:
        gens, vals = to_sparse(best_curve(curves))
    else:
        gens, vals = [], []

    lines.append(f'  "change_gens": [{", ".join(str(x) for x in gens)}],')
    lines.append(f'  "change_values": [{", ".join(str(x) for x in vals)}]')
    lines.append("}")
    return "\n".join(lines) + "\n"


def convert_file(path, dry_run):
    with open(path) as f:
        data = json.load(f)

    if "curves" not in data:
        print(f"  skip (already new schema): {path}")
        return False

    old_size = os.path.getsize(path)
    text = render(data)
    if dry_run:
        print(f"  would rewrite: {path} ({old_size:,} B -> {len(text):,} B)")
        return True

    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    print(f"  rewrote: {path} ({old_size:,} B -> {len(text):,} B)")
    return True


def main():
    args = sys.argv[1:]
    dry_run = "--dry-run" in args
    targets = [a for a in args if a != "--dry-run"] or DEFAULT_TARGETS

    converted = 0
    for target in targets:
        if not os.path.isdir(target):
            print(f"target not found, skipping: {target}", file=sys.stderr)
            continue
        print(f"{target}:")
        for name in sorted(os.listdir(target)):
            if name.endswith(".json"):
                if convert_file(os.path.join(target, name), dry_run):
                    converted += 1

    verb = "would convert" if dry_run else "converted"
    print(f"\n{verb} {converted} file(s)")


if __name__ == "__main__":
    main()
