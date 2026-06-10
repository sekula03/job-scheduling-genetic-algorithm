# Performance trade-offs: should any of the C++ revert to C?

**Short answer: no.** At `-O2` the C++ encapsulation is zero-cost — it inlines away to
the same machine code a C version would emit. Every real speedup lever found here is
*language-neutral* (algorithm / RNG / compiler flags), so reverting to C buys nothing
and the readability stays free.

## How this was measured

- WSL2 Ubuntu, `g++ 13.3.0`, `-O2 -std=c++17`, single translation unit.
- Deterministic A/B: RNG `state_` pinned to a constant; `jobs1.txt` (n=1000, m=2),
  `pop=10000 gens=100 restarts=1`. Metric = program's own `elapsed_sec` (GA loop only,
  excludes I/O), **min of 7**, `taskset`-pinned to one core.
- Tools: `gprof` (function weights), `rdtsc` instrumentation (intra-loop split),
  `objdump`/`gdb` disassembly (inlining proof), ASan/UBSan (the `localtime` find).

## Verdict — the C++ abstractions are already zero-cost

- **`run_ga` inlines wholesale into `main`.** `RNG::next`, `canonicalize_and_hash`,
  the `Population::individual()` / `fitness()` accessors, and `decimation`'s top frame
  emit **no standalone symbols** — fully inlined. Classes/methods cost nothing here.
- The only real `call`s left in the hot loop are `memcpy` (crossover — optimal for the
  size), `memcmp` (hash-set probe), `steady_clock::now` (1×/gen), and `evaluate`.
- `std::vector<char>` genome/fitness: `.data()` is hoisted to a loop-invariant raw
  pointer; **no per-access overhead** vs a malloc'd array. The one-time zero-init is noise.
- `std::swap(pop, off)` (1×/gen) is move-based pointer-stealing — immeasurable against a
  10 000-offspring inner loop. (The old doc worried about this; confirmed negligible.)
- **No-op changes (verified, all within ±1% run-to-run noise):** VLA `loads[m]` → fixed
  `loads[MAX_SERVERS_CAP]`; `-O3`; `-march=native`. None helped; `-O3` was marginally worse.

## Where the time actually goes (measured)

| Region | Share | Notes |
|---|---|---|
| **Mutation per-gene RNG loop** | **~74%** | draws `pop_size × n` doubles/gen; ~99.9% change nothing |
| `evaluate` | ~22% | gprof 22.6%, 600k calls; the one hot fn left un-inlined |
| crossover `memcpy` | ~4% | bandwidth-bound, already optimal |
| `SolHashSet::offer` (hashing) | **~0%** | the fitness guard skips it for ~all individuals |
| `decimation`, `swap` | ~0% | not even visible in the profile |

## Levers that matter — all language-neutral, all measured

- **Geometric-skip mutation — 4.63s → 1.37s (3.4× faster), identical optimum.** Instead
  of a coin-flip per gene, draw the *gap* to the next mutated gene (`j += 1 + ln(U)/ln(1-p)`),
  ~1 RNG draw/child instead of n. Collapses the 74% region. **Biggest win by far.**
  Caveat: guard `rand_double()==0` so `log(0)` can't produce an out-of-range skip.
- **Integer-threshold RNG — −6%, bit-identical result.** In the hot compares, use
  `next() < thr` (precomputed `thr = rate·2^64`) instead of building a double and comparing.
  Removes the int→double convert + multiply from the hottest loop.
- **Force-inline `evaluate` (`always_inline`) — −3%.** At `-O2` GCC leaves it a real call;
  the same size heuristic would do so in C too. These three stack: combined ≈ <½ baseline.

## Things that are already done well (keep them)

- **Genome = `vector<char>` (1 byte/gene), row-major, contiguous** — 4× denser than `int`,
  cache-friendly; fitness in a separate parallel array (clean SoA).
- **The `if (fitness > best_fitness_) return;` guard in `SolHashSet::offer`** — measured
  ~0% hashing cost despite running every generation. The single best micro-decision here.
- Canonicalization uses a **fixed 16-byte `map[]`** (not a VLA); xorshift + FNV, all inlined.
- `decimation` uses **`nth_element`** (partial, O(pop)) not a full sort, with a reused
  `static` scratch buffer.
- **Sparse convergence curve** (stores only improvement points); **LPT seed built once**
  in the ctor and reused across restarts; `times_` held as `const int*` (no per-pop copy).
- **Move-enabled `Population`** → cheap swap; **`flock`-guarded read-decide-write** in
  `commit_if_best` is correct multi-process merge logic.

## Latent issues found (correctness, not perf)

- **`genalg.cpp:836` — unchecked `std::localtime`.** Its result goes straight into
  `strftime`; `localtime` can return NULL (missing tzdata / out-of-range `time_t`) → NULL
  deref / SEGV. Doesn't trigger with normal tzdata, but a 2-line NULL guard hardens it.
  (UBSan: *"null pointer passed as argument 4, declared never-null"*.)
- **`HyperLogLog` (lines 192–284) is never instantiated — dead code.** Only `SolHashSet`
  is used. Compiles but unused (minor binary bloat, zero runtime). Remove, or wire it up
  behind a flag as the intended large-cardinality counter.
- **VLAs `int loads[m]` / `int loads[m_]`** are a GNU extension (and `= {0}` on a VLA is
  itself non-standard). `m ≤ MAX_SERVERS_CAP`, so a fixed-size array removes the extension
  at zero measured cost — worth it for portability/standards, not speed.
