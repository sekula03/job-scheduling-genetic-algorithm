#!/usr/bin/env python3
"""Print distribution statistics for a single job-durations file.

Reads whitespace-separated integers from a .txt file and prints basic
statistics, spread, shape, concentration and quantiles.

Usage:
  python scripts/analyze_data.py jobs0.txt
  python scripts/analyze_data.py path/to/any_file.txt
"""

import math
import os
import sys

from jobsio import load_jobs


def analyze(name, data):
    n = len(data)
    s = sorted(data)
    total = sum(data)
    mean = total / n
    median = (s[n//2] + s[(n-1)//2]) / 2
    variance = sum((x - mean)**2 for x in data) / n
    std = math.sqrt(variance)
    cv = std / mean

    skewness = sum(((x - mean) / std)**3 for x in data) / n
    kurtosis = sum(((x - mean) / std)**4 for x in data) / n - 3

    top5_sum = sum(s[-n//20:])
    bot5_sum = sum(s[:n//20])

    print(f"{'='*65}")
    print(f"  {name}  (n = {n})")
    print(f"{'='*65}")
    print()
    print(f"  Basic statistics:")
    print(f"    Min:           {s[0]:>15,}")
    print(f"    Max:           {s[-1]:>15,}")
    print(f"    Mean:          {mean:>15,.1f}")
    print(f"    Median:        {median:>15,.1f}")
    print(f"    Total:         {total:>15,}")
    print()
    print(f"  Spread:")
    print(f"    Std dev:       {std:>15,.1f}")
    print(f"    CV (std/mean): {cv:>15.4f}   {'(uniform)' if cv < 0.3 else '(moderate)' if cv < 0.6 else '(high spread)' if cv < 1.0 else '(very skewed)'}")
    print(f"    Max / Min:     {s[-1]/s[0]:>15.1f}x")
    print(f"    Max / Mean:    {s[-1]/mean:>15.2f}x")
    print(f"    Range:         {s[-1] - s[0]:>15,}")
    print()
    print(f"  Shape:")
    print(f"    Skewness:      {skewness:>15.3f}   {'(symmetric)' if abs(skewness) < 0.5 else '(moderate skew)' if abs(skewness) < 1 else '(highly skewed)'}")
    print(f"    Kurtosis:      {kurtosis:>15.3f}   {'(platykurtic/flat)' if kurtosis < -0.5 else '(mesokurtic/normal)' if kurtosis < 0.5 else '(leptokurtic/peaked)'}")
    print()
    print(f"  Concentration:")
    print(f"    Top 5% share:  {top5_sum/total*100:>14.1f}%  of total workload")
    print(f"    Bot 5% share:  {bot5_sum/total*100:>14.1f}%  of total workload")
    print(f"    Top 10 items:  {sum(s[-10:])/total*100:>14.1f}%  of total workload")
    print()
    print(f"  Quantiles:")
    for p in [10, 25, 50, 75, 90]:
        idx = int(n * p / 100)
        print(f"    P{p:<3}           {s[idx]:>15,}")
    print()

def main(argv):
    if len(argv) != 2:
        sys.exit("Usage: python scripts/analyze_data.py <file.txt>")
    name = argv[1]
    if not name.lower().endswith(".txt"):
        sys.exit(f"Error: expected a .txt file, got '{name}'")
    if os.path.basename(name) != name:
        sys.exit(f"Error: pass a bare filename in the project root, not a path: '{name}'")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, name)
    if not os.path.isfile(path):
        sys.exit(f"Error: '{name}' not found in project root")
    analyze(name, load_jobs(path))

if __name__ == "__main__":
    main(sys.argv)
