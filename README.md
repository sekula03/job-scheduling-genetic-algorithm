# Scheduling Jobs on Identical Servers with a Genetic Algorithm


A high-performance genetic algorithm (GA) in C++17 for the **P || C<sub>max</sub>** scheduling problem: assign *n* independent jobs with known durations to *m* identical parallel servers so the makespan (load of the busiest server) is minimal. Beyond finding the best makespan, the algorithm also counts **all semantically distinct optimal schedules**, treating schedules that differ only by a relabelling of servers as the same.

On a realistic 1000-job instance, the tuned GA came within **0.0007 %** of the theoretical lower bound for every server count from 2 to 16, and reached the bound exactly for 2 and 3 servers. A 1-minute run got within 0.003 %.

The full thesis (in Serbian) is in [`Thesis.pdf`](Thesis.pdf).

## Repository contents

| Path | Description |
|------|-------------|
| [`genalg.cpp`](genalg.cpp) | The genetic algorithm: operators, solution counters, I/O and CLI, in one file. |
| [`json.hpp`](json.hpp) | [nlohmann/json](https://github.com/nlohmann/json) v3.12.0, vendored single-header JSON library. |
| [`jobs0.txt`](jobs0.txt) | Small dataset: 29 job durations (ms), heavily skewed. |
| [`jobs1.txt`](jobs1.txt) | Large dataset: 1000 job durations (ms), fairly uniform. |
| [`Thesis.pdf`](Thesis.pdf) | The thesis. |
| [`scripts/jobsio.py`](scripts/jobsio.py) | Shared loader and validator for job-duration files. |
| [`scripts/analyze_data.py`](scripts/analyze_data.py) | Distribution statistics for a dataset (spread, skewness, kurtosis, top-k share, percentiles). |
| [`scripts/plot_solutions.py`](scripts/plot_solutions.py) | Per-server load bar charts for the best stored schedule of each server count. |
| [`scripts/plot_cumul_mins.py`](scripts/plot_cumul_mins.py) | Convergence curves (cumulative-minimum makespan by generation), one or more overlaid, linear or log axis. |
| [`scripts/plotstyle.py`](scripts/plotstyle.py) | Shared matplotlib style that matches the thesis typography. |
| [`images/`](images) | Rendered figures: per-server load charts (`solutions_*`) and convergence curves (`cumulative_mins_*`) for both datasets. |

## Building and running

The code targets Unix-like systems (it uses `unistd.h` and `flock`); it was tested on macOS and on Linux under WSL.

```sh
g++ -std=c++17 -O2 -o genalg genalg.cpp
./genalg -f jobs1.txt -s 16 -p 25000 -g 60000 -m 10 -k 1 -t 60
```

| Flag | Meaning | Range | Default |
|------|---------|-------|---------|
| `-f` | Input file (whitespace-separated positive integers) | path | `jobs0.txt` |
| `-s` | Number of servers | 2–16 | 2 |
| `-p` | Population size (even) | ≥ 2 | 10000 |
| `-m` | Mating pool size, % of population | 1–100 | 20 |
| `-g` | Generations per restart | ≥ 1 | 5000 |
| `-c` | Crossover rate, % | 0–100 | 80 |
| `-r` | Maximum restarts (0 = unlimited) | ≥ 0 | 0 |
| `-t` | Time limit, minutes | ≥ 1 | 720 |
| `-k` | Seeded (LPT-based) individuals, % of population | 0–100 | 0 |
| `-e` | Elitism: carry the best schedule found so far into each new restart | flag | off |

Each run writes a `.log` file (configuration, run time, restarts, and whether a new best was found) and a JSON result (best makespan, number of distinct optimal schedules, the schedule itself, and a sparse convergence curve) into `runs_<dataset>/`. The best result per server count is kept in `results_<dataset>/m<N>.json`. That file is locked while it is updated, so many runs can be executed in parallel safely.

The Python scripts need Python 3.10+ and matplotlib.

## Thesis summary

### Problem

The motivating scenario is a CI pipeline (GitHub Actions, Jenkins) that must run many independent test jobs, with durations known from history, on a fixed pool of identical workers, and give developers feedback as fast as possible. In Graham notation this is **P || C<sub>max</sub>**, which is NP-hard. A schedule is a vector *R* where *R<sub>i</sub>* is the server assigned to job *i*. Its fitness is the makespan, max<sub>k</sub> Σ<sub>i: R<sub>i</sub>=k</sub> T<sub>i</sub>. The lower bound used throughout is ⌈total / m⌉, or the longest job if that is larger.

### Algorithm

- **Representation:** one gene per job, holding the index of its server.
- **Selection:** decimation (the best *k* individuals form the mating pool). This was chosen over tournament selection, which converged worse on the harder 3-server case.
- **Crossover:** single-point. On the large set it found 4.7× more distinct optima, converged 10.6× faster and ran 1.5× faster than uniform crossover.
- **Mutation:** per-gene rate 1/*n*, so on average one gene mutates. Higher rates measurably degraded results.
- **Restarts:** the population is periodically reinitialized to escape poor starting points.
- **Seeding:** optional individuals from LPT (Longest Processing Time first) and from LPT on random permutations of the jobs, plus an elitist mode.
- **Counting distinct optima:** each schedule is put into canonical form by relabelling servers in order of first appearance, e.g. `(2,2,5,7,5) → (0,0,1,2,1)`. It is then stored in an exact open-addressing hash set (FNV-1a) or, when there are hundreds of millions of optima, estimated with **HyperLogLog** (~0.8 % error). Canonicalizing after the fact beat a restricted-growth-string encoding, which needed a repair operator that destroyed inherited genes.

### Performance engineering

- **Geometric skipping in mutation:** instead of rolling once per gene, the gap to the next mutated gene is drawn directly as ⌊ln u / ln(1−p)⌋. This makes mutation O(1) expected instead of O(n), and the thesis proves it gives the same distribution.
- **Partial sorting:** selection uses `std::nth_element` instead of a full sort, O(n) instead of O(n log n).
- **xorshift64 PRNG:** a 64-bit state that fits in one register, with no locking, replacing `rand()` and `std::mt19937` on the hot path.
- **Static interface:** the two solution counters share an interface without virtual calls, so the counter is chosen at compile time with no dispatch cost.
- **Sparse convergence curves:** only the generations where the best fitness improved are stored.

### Experiments and results

About **95 CPU-days** of runs went into parameter studies and the search for best schedules.

- **Small set (29 jobs):** the largest job is 1/5.27 of the total workload, so for ≥ 6 servers the longest job is the lower bound. The GA reaches it in generation 0, with ~3×10<sup>8</sup> distinct optima (counted with HyperLogLog). The optimum was reached for 2 servers; for 3 servers the result is within 0.4 % of ⌈total / m⌉. In practice, more than 6 servers bring no benefit for this workload.
- **Large set (1000 jobs):** a flat, symmetric distribution, so real load balancing is needed. After tuning, the bound was reached for m = 2 and 3, and every other m was within 0.0007 %.
- **Budget allocation:** fitness improves with population size up to a saturation point. Harder instances (more servers) need more generations per restart before restarts pay off. Few deep restarts beat many shallow ones for the same budget.
- **Crossover rate:** a high rate (90 %) finds more distinct optima when they are plentiful. A lower rate (80 %) searches deeper and finds rare optima more reliably.
- **Elitism with short restarts** (100 generations) reaches very good schedules far faster than long standard runs. This matters in practice: a 12-hour search is not worth it when LPT alone is already within 0.07 %, but a 1-minute GA run reaching 0.003 % is.

### Conclusion

With careful optimization and parameter tuning, a genetic algorithm is a reliable and efficient tool for makespan scheduling on identical machines. It gets within 0.0008 % of the proven lower bound in reasonable time. Proposed future work is parallelization with SIMD or GPUs.
