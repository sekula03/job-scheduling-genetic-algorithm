import json, sys
d = json.load(sys.stdin)
for m in sorted(d.keys(), key=int):
    e = d[m]
    bf = e["best_fitness"]
    nu = e["num_unique"]
    fg = e["first_found_gen"]
    print(f"  m={m:>2}  fitness={bf:>15}  unique={nu:>12}  first_gen={fg:>4}")
