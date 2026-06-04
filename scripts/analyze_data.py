import math
import sys

def load_jobs(path):
    vals = []
    with open(path) as f:
        for line in f:
            vals.extend(int(x) for x in line.split())
    return vals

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

    print(f"  Scheduling impact:")
    perfect_m2 = total / 2
    print(f"    Perfect m=2:   {perfect_m2:>15,.1f}  (total / 2)")
    print(f"    Max task:      {s[-1]:>15,}  ({s[-1]/perfect_m2*100:.1f}% of perfect m=2)")
    if s[-1] > perfect_m2:
        print(f"    *** Max task EXCEEDS perfect m=2 — hard lower bound ***")
    slack = perfect_m2 - s[-1]
    print(f"    Slack:         {slack:>15,.1f}  (room to redistribute)")
    print(f"    Slack/mean:    {slack/mean:>15.1f}   tasks worth of slack")
    print()

jobs0 = load_jobs("jobs0.txt")
jobs1 = load_jobs("jobs1.txt")

analyze("jobs0.txt", jobs0)
analyze("jobs1.txt", jobs1)

print("="*65)
print("  Comparison summary")
print("="*65)
print()
cv_0 = math.sqrt(sum((x - sum(jobs0)/len(jobs0))**2 for x in jobs0) / len(jobs0)) / (sum(jobs0)/len(jobs0))
cv_1 = math.sqrt(sum((x - sum(jobs1)/len(jobs1))**2 for x in jobs1) / len(jobs1)) / (sum(jobs1)/len(jobs1))
print(f"  {'Metric':<25} {'jobs0.txt':>15} {'jobs1.txt':>15}")
print(f"  {'─'*25} {'─'*15} {'─'*15}")
print(f"  {'n':<25} {len(jobs0):>15,} {len(jobs1):>15,}")
print(f"  {'CV (std/mean)':<25} {cv_0:>15.4f} {cv_1:>15.4f}")
print(f"  {'Max/Min':<25} {max(jobs0)/min(jobs0):>15.1f}x {max(jobs1)/min(jobs1):>15.1f}x")
print(f"  {'Max/Mean':<25} {max(jobs0)/(sum(jobs0)/len(jobs0)):>15.2f}x {max(jobs1)/(sum(jobs1)/len(jobs1)):>15.2f}x")
s0 = sorted(jobs0)
s1 = sorted(jobs1)
print(f"  {'Top 5% share':<25} {sum(s0[-len(s0)//20:]) / sum(s0) * 100:>14.1f}% {sum(s1[-len(s1)//20:]) / sum(s1) * 100:>14.1f}%")
print(f"  {'Skewness':<25} {sum(((x - sum(jobs0)/len(jobs0)) / (math.sqrt(sum((x - sum(jobs0)/len(jobs0))**2 for x in jobs0) / len(jobs0))))**3 for x in jobs0) / len(jobs0):>15.3f} {sum(((x - sum(jobs1)/len(jobs1)) / (math.sqrt(sum((x - sum(jobs1)/len(jobs1))**2 for x in jobs1) / len(jobs1))))**3 for x in jobs1) / len(jobs1):>15.3f}")
print()
