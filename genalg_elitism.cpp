#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <climits>
#include <algorithm>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#ifdef _WIN32
#include <direct.h>
#define MKDIR(path) _mkdir(path)
#else
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#define MKDIR(path) mkdir(path, 0755)
#endif

constexpr int MAX_SERVERS_CAP = 16;

/* ── runtime configuration ─────────────────────────────────────── */
struct GAParams {
    int    pop_size        = 10000;
    int    mating_pool     = 2000;  // populated from -m %% during arg parsing
    int    num_generations = 5000;
    double crossover_rate  = 0.90;
    int    restarts        = 0;
    double time_limit  = 720;
    int    servers         = 2;
    std::string curve_out_path;     // if non-empty, write the best
                                    // restart's convergence curve here
                                    // (independent of disk record)
};

/* ── PRNG (xorshift64) ────────────────────────────────────────── */
class RNG {
public:
    explicit RNG(uint64_t seed = 1) { this->seed(seed); }

    void seed(uint64_t s)
    {
        state_ = s;
        if (state_ == 0) state_ = 1;
    }

    int rand_int(int max)
    {
        return static_cast<int>(next() % static_cast<uint64_t>(max));
    }

    double rand_double()
    {
        return (next() >> 11) * 0x1.0p-53;
    }

private:
    uint64_t next()
    {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 7;
        state_ ^= state_ << 17;
        return state_;
    }

    uint64_t state_;
};

static RNG rng;

/* ── hash set for unique solutions ─────────────────────────────── */
class SolHashSet {
public:
    int count     = 0;
    int first_gen = -1;

    SolHashSet() = default;

    explicit SolHashSet(int n)
        : n_(n), capacity_(2048),
          keys_(capacity_ * n_, 0),
          gens_(capacity_, 0),
          used_(capacity_, 0),
          canon_buf_(n_) {}

    void clear()
    {
        count = 0;
        first_gen = -1;
        std::fill(used_.begin(), used_.end(), 0);
    }

    void collect_best(const int *genes, long long fitness, int gen,
                      long long &best_fit)
    {
        if (fitness > best_fit) return;
        unsigned h = canonicalize_and_hash(genes, canon_buf_.data());
        if (fitness < best_fit) {
            best_fit = fitness;
            clear();
        }
        insert(canon_buf_.data(), h, gen);
    }

    bool insert(const int *canon, unsigned h, int gen)
    {
        if (count * 4 >= capacity_ * 3)
            resize();

        int idx = static_cast<int>(h % static_cast<unsigned>(capacity_));

        while (used_[idx]) {
            if (std::memcmp(keys_.data() + idx * n_, canon, n_ * sizeof(int)) == 0)
                return false;
            idx = (idx + 1) % capacity_;
        }

        std::memcpy(keys_.data() + idx * n_, canon, n_ * sizeof(int));
        gens_[idx] = gen;
        used_[idx] = 1;
        count++;

        if (first_gen == -1 || gen < first_gen)
            first_gen = gen;
        return true;
    }

    const int *get_first_solution() const
    {
        for (int i = 0; i < capacity_; i++)
            if (used_[i] && gens_[i] == first_gen)
                return keys_.data() + i * n_;
        return nullptr;
    }

private:
    // FNV-1a 32-bit: fold one int's bytes into the running hash.
    static inline unsigned fnv_mix(unsigned h, int v)
    {
        auto p = reinterpret_cast<const unsigned char *>(&v);
        h ^= p[0]; h *= 16777619u;
        h ^= p[1]; h *= 16777619u;
        h ^= p[2]; h *= 16777619u;
        h ^= p[3]; h *= 16777619u;
        return h;
    }

    // Single-pass: relabel servers canonically AND compute FNV-1a hash
    // of the resulting bytes. Equivalent to canonicalize() + hash() but
    // avoids a second walk over the n-element buffer.
    unsigned canonicalize_and_hash(const int *raw, int *canon) const
    {
        int map[MAX_SERVERS_CAP];
        std::fill(map, map + MAX_SERVERS_CAP, -1);
        int next_label = 0;
        unsigned h = 2166136261u;
        for (int i = 0; i < n_; i++) {
            int label = map[raw[i]];
            if (label == -1) {
                label = next_label++;
                map[raw[i]] = label;
            }
            canon[i] = label;
            h = fnv_mix(h, label);
        }
        return h;
    }

    // FNV-1a 32-bit hash (used only by resize() for rehashing existing keys)
    unsigned hash(const int *data) const
    {
        unsigned h = 2166136261u;
        for (int i = 0; i < n_; i++)
            h = fnv_mix(h, data[i]);
        return h;
    }

    void resize()
    {
        int old_cap = capacity_;
        auto old_keys = std::move(keys_);
        auto old_gens = std::move(gens_);
        auto old_used = std::move(used_);

        capacity_ *= 2;
        keys_.assign(capacity_ * n_, 0);
        gens_.assign(capacity_, 0);
        used_.assign(capacity_, 0);
        count = 0;

        for (int i = 0; i < old_cap; i++) {
            if (!old_used[i]) continue;
            unsigned h = hash(old_keys.data() + i * n_);
            int idx = static_cast<int>(h % static_cast<unsigned>(capacity_));
            while (used_[idx])
                idx = (idx + 1) % capacity_;
            std::memcpy(keys_.data() + idx * n_, old_keys.data() + i * n_, n_ * sizeof(int));
            gens_[idx] = old_gens[i];
            used_[idx] = 1;
            count++;
        }
    }

    int n_        = 0;
    int capacity_ = 0;
    std::vector<int>  keys_;
    std::vector<int>  gens_;
    std::vector<char> used_;
    std::vector<int>  canon_buf_;
};

/* ── HyperLogLog cardinality estimator ─────────────────────────── */
class HyperLogLog {
    static constexpr int P = 14;
    static constexpr int M = 1 << P;

public:
    int first_gen = -1;

    HyperLogLog() = default;

    explicit HyperLogLog(int n) : n_(n), canon_buf_(n) {}

    void clear()
    {
        std::fill(regs_, regs_ + M, 0);
        first_gen = -1;
    }

    void collect_best(const int *genes, long long fitness, int gen,
                      long long &best_fit)
    {
        if (fitness > best_fit) return;
        canonicalize(genes, canon_buf_.data());
        if (fitness < best_fit) {
            best_fit = fitness;
            clear();
        }
        add(canon_buf_.data(), gen);
    }

    double estimate() const
    {
        double alpha = 0.7213 / (1.0 + 1.079 / M);
        double sum = 0;
        int zeros = 0;
        for (int i = 0; i < M; i++) {
            sum += 1.0 / (1ULL << regs_[i]);
            if (regs_[i] == 0) zeros++;
        }
        double est = alpha * M * M / sum;
        if (est <= 2.5 * M && zeros > 0)
            est = M * std::log(static_cast<double>(M) / zeros);
        return est;
    }

private:
    void canonicalize(const int *raw, int *canon)
    {
        int map[MAX_SERVERS_CAP];
        std::fill(map, map + MAX_SERVERS_CAP, -1);
        int next_label = 0;
        for (int i = 0; i < n_; i++) {
            if (map[raw[i]] == -1) map[raw[i]] = next_label++;
            canon[i] = map[raw[i]];
        }
    }

    // FNV-1a 64-bit hash
    uint64_t hash(const int *data) const
    {
        uint64_t h = 14695981039346656037ULL;
        auto p = reinterpret_cast<const unsigned char *>(data);
        int bytes = n_ * static_cast<int>(sizeof(int));
        for (int i = 0; i < bytes; i++) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    void add(const int *canon, int gen)
    {
        uint64_t h = hash(canon);
        int bucket = static_cast<int>(h >> (64 - P));
        uint64_t w = h & ((1ULL << (64 - P)) - 1);
        int rho = (w == 0) ? (64 - P + 1) : (__builtin_clzll(w) - P + 1);
        if (rho > regs_[bucket])
            regs_[bucket] = static_cast<unsigned char>(rho);
        if (first_gen == -1 || gen < first_gen)
            first_gen = gen;
    }

    int n_ = 0;
    unsigned char regs_[M] {};
    std::vector<int> canon_buf_;
};

/* ── fitness ───────────────────────────────────────────────────── */
static long long evaluate(const int *genes, const long long *times, int n, int m)
{
    (void)m;
    long long loads[MAX_SERVERS_CAP] = {0};
    long long max_load = 0;
    for (int i = 0; i < n; i++) {
        long long &slot = loads[genes[i]];
        slot += times[i];
        if (slot > max_load) max_load = slot;
    }
    return max_load;
}

/* ── population initialisation ─────────────────────────────────── */
// Variant policy (genalg_elitism): the only "smart" seed is the
// best-so-far solution that the SolHashSet already tracks for us.
// Restart 0 is fully random; from restart 1 onwards individual 0 is
// the carried-over global-best and the remaining pop_size-1 are fresh
// random. No LPT or greedy seeding, no within-restart elitism.
static void init_random(int *genes, int n, int m)
{
    for (int j = 0; j < n; j++) genes[j] = rng.rand_int(m);
}

static void init_population(int *pop, long long *pop_fit,
                            const long long *times, int n, int m,
                            int pop_size, const int *prev_best)
{
    int start = 0;
    if (prev_best) {
        std::memcpy(pop, prev_best, n * sizeof(int));
        pop_fit[0] = evaluate(pop, times, n, m);
        start = 1;
    }
    for (int i = start; i < pop_size; i++) {
        int *g = pop + i * n;
        init_random(g, n, m);
        pop_fit[i] = evaluate(g, times, n, m);
    }
}

/* ── selection ─────────────────────────────────────────────────── */
struct IdxFit { int idx; long long fit; };

static void select_decimation(const std::vector<long long> &pop_fit,
                              std::vector<int> &mpool, int pool_size,
                              std::vector<IdxFit> &ranked)
{
    int pop_size = static_cast<int>(pop_fit.size());
    for (int i = 0; i < pop_size; i++)
        ranked[i] = {i, pop_fit[i]};
    if (pool_size < pop_size)
        std::nth_element(ranked.begin(), ranked.begin() + pool_size,
                         ranked.begin() + pop_size,
                         [](const IdxFit &a, const IdxFit &b) { return a.fit < b.fit; });
    for (int i = 0; i < pool_size; i++)
        mpool[i] = ranked[i].idx;
}

/* ── persistent result data (JSON per m) ──────────────────────── */
// Sparse change-point representation of a monotonically non-increasing
// cumulative-min curve. Each (change_gens[i], change_values[i]) pair
// means "from generation change_gens[i] onwards, cumulative-min became
// change_values[i] and stayed there until the next change". Invariants:
//   change_gens.size() == change_values.size()
//   change_gens strictly increasing
//   change_values strictly decreasing
//   change_gens.back() == converge_gen
//   change_values.back() == best fitness for this curve
struct ConvergenceCurve {
    int converge_gen = 0;
    std::vector<int>       change_gens;
    std::vector<long long> change_values;
};

struct ResultData {
    long long best_fitness = LLONG_MAX;
    int unique_solutions = 0;
    std::vector<int> solution;
    std::vector<ConvergenceCurve> curves;
    bool dirty = false;

    // Add a sparse cumulative-min curve. Gating identical to the
    // original (improvement → clear+push; tie → push if room or replace
    // the slowest-converging existing slot). The curve is moved in by
    // value because the caller has no further use for it.
    void try_add_curve(long long restart_best, ConvergenceCurve cc)
    {
        if (restart_best > best_fitness) return;

        if (restart_best < best_fitness) {
            best_fitness = restart_best;
            curves.clear();
        }

        auto sort_curves = [this]() {
            std::sort(curves.begin(), curves.end(),
                      [](const ConvergenceCurve &a, const ConvergenceCurve &b) {
                          return a.converge_gen < b.converge_gen;
                      });
        };

        int converge_gen = cc.converge_gen;
        if (static_cast<int>(curves.size()) < 5) {
            curves.push_back(std::move(cc));
            sort_curves();
            dirty = true;
        } else if (converge_gen < curves.back().converge_gen) {
            curves.back() = std::move(cc);
            sort_curves();
            dirty = true;
        }
    }

    void read_json(const char *path)
    {
        std::ifstream f(path);
        if (!f) return;

        std::string content((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());

        auto find_int = [&](const char *key) -> long long {
            std::string k = std::string("\"") + key + "\"";
            auto pos = content.find(k);
            if (pos == std::string::npos) return LLONG_MAX;
            pos = content.find(':', pos);
            if (pos == std::string::npos) return LLONG_MAX;
            return std::atoll(content.c_str() + pos + 1);
        };

        best_fitness = find_int("best_fitness");
        unique_solutions = static_cast<int>(find_int("unique_solutions"));
        if (unique_solutions < 0) unique_solutions = 0;

        auto find_array = [&](const char *key, size_t after = 0) -> std::pair<size_t, size_t> {
            std::string k = std::string("\"") + key + "\"";
            auto pos = content.find(k, after);
            if (pos == std::string::npos) return {std::string::npos, std::string::npos};
            auto bstart = content.find('[', pos);
            if (bstart == std::string::npos) return {std::string::npos, std::string::npos};
            auto bend = content.find(']', bstart);
            return {bstart + 1, bend};
        };

        auto [ss, se] = find_array("solution");
        if (ss != std::string::npos) {
            std::string slice = content.substr(ss, se - ss);
            std::istringstream iss(slice);
            char c; int v;
            while (iss >> v) { solution.push_back(v); iss >> c; }
        }

        auto ca_pos = content.find("\"curves\"");
        if (ca_pos != std::string::npos) {
            auto outer_start = content.find('[', ca_pos);
            if (outer_start != std::string::npos) {
                size_t pos = outer_start + 1;
                while (pos < content.size()) {
                    auto obj_start = content.find('{', pos);
                    if (obj_start == std::string::npos) break;
                    auto obj_end = content.find('}', obj_start);
                    if (obj_end == std::string::npos) break;

                    std::string obj = content.substr(obj_start, obj_end - obj_start + 1);
                    ConvergenceCurve cc;

                    auto cg_key = obj.find("\"converge_gen\"");
                    if (cg_key != std::string::npos) {
                        auto colon = obj.find(':', cg_key);
                        cc.converge_gen = std::atoi(obj.c_str() + colon + 1);
                    }

                    // Try the new sparse schema first.
                    auto cg_arr = obj.find("\"change_gens\"");
                    auto cv_arr = obj.find("\"change_values\"");
                    if (cg_arr != std::string::npos &&
                        cv_arr != std::string::npos) {
                        auto gstart = obj.find('[', cg_arr) + 1;
                        auto gend = obj.find(']', gstart);
                        std::istringstream giss(obj.substr(gstart, gend - gstart));
                        char c; int gv;
                        while (giss >> gv) { cc.change_gens.push_back(gv); giss >> c; }

                        auto vstart = obj.find('[', cv_arr) + 1;
                        auto vend = obj.find(']', vstart);
                        std::istringstream viss(obj.substr(vstart, vend - vstart));
                        long long vv;
                        while (viss >> vv) { cc.change_values.push_back(vv); viss >> c; }
                    } else {
                        // Legacy dense schema: "values": [v0, v1, ...].
                        // Convert to sparse change-points on the fly so
                        // every in-memory curve is uniformly sparse.
                        auto val_key = obj.find("\"values\"");
                        if (val_key != std::string::npos) {
                            auto vstart = obj.find('[', val_key) + 1;
                            auto vend = obj.find(']', vstart);
                            std::istringstream viss(obj.substr(vstart, vend - vstart));
                            char c; long long v;
                            int g = 0;
                            long long prev = LLONG_MAX;
                            while (viss >> v) {
                                if (v < prev) {
                                    cc.change_gens.push_back(g);
                                    cc.change_values.push_back(v);
                                    prev = v;
                                }
                                g++;
                                viss >> c;
                            }
                        }
                    }

                    curves.push_back(std::move(cc));
                    pos = obj_end + 1;
                }
            }
        }
    }

    void write_json(const char *path) const
    {
        std::FILE *f = std::fopen(path, "w");
        if (!f) {
            std::fprintf(stderr, "Warning: could not write %s\n", path);
            return;
        }

        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"best_fitness\": %lld,\n", best_fitness);
        std::fprintf(f, "  \"unique_solutions\": %d,\n", unique_solutions);

        std::fprintf(f, "  \"solution\": [");
        for (size_t i = 0; i < solution.size(); i++)
            std::fprintf(f, "%s%d", i ? ", " : "", solution[i]);
        std::fprintf(f, "],\n");

        std::fprintf(f, "  \"curves\": [");
        for (size_t i = 0; i < curves.size(); i++) {
            if (i) std::fprintf(f, ", ");
            std::fprintf(f, "\n    {\"converge_gen\": %d, \"change_gens\": [",
                         curves[i].converge_gen);
            for (size_t j = 0; j < curves[i].change_gens.size(); j++)
                std::fprintf(f, "%s%d", j ? ", " : "", curves[i].change_gens[j]);
            std::fprintf(f, "], \"change_values\": [");
            for (size_t j = 0; j < curves[i].change_values.size(); j++)
                std::fprintf(f, "%s%lld", j ? ", " : "",
                             curves[i].change_values[j]);
            std::fprintf(f, "]}");
        }
        std::fprintf(f, "\n  ]\n");
        std::fprintf(f, "}\n");
        std::fclose(f);
    }
};

/* ── run GA ────────────────────────────────────────────────────── */
static int run_ga(const std::vector<long long> &times, int n, int m,
                  const GAParams &p,
                  SolHashSet &shs,
                  long long &best_fit_out,
                  ResultData &result,
                  double &elapsed_sec_out,
                  // Global cumulative-minimum curve across the WHOLE
                  // run (every generation across every restart). Each
                  // entry is the running-min of best_fit after that
                  // generation's full pop scan; therefore monotonically
                  // non-increasing. After run completion, truncated to
                  // (first_global_best_gen + 1) — matching the existing
                  // mN.json curve schema ("converge_gen" / "values").
                  ConvergenceCurve &cumul_curve_out)
{
    using clock = std::chrono::steady_clock;
    const auto start_time = clock::now();
    const auto deadline = start_time +
        std::chrono::duration_cast<clock::duration>(
            std::chrono::duration<double>(p.time_limit * 60.0));

    const double mutation_rate = 1.0 / n;

    std::vector<int>       pop(p.pop_size * n);
    std::vector<long long> pop_fit(p.pop_size);
    std::vector<int>       off(p.pop_size * n);
    std::vector<long long> off_fit(p.pop_size);
    std::vector<int>       mpool(p.mating_pool);
    std::vector<IdxFit>    ranked(p.pop_size);

    // Buffer for the seed individual carried into a new restart. Filled
    // at the start of each restart from shs.get_first_solution() (the
    // global-best solution the SolHashSet already keeps for us). We copy
    // into our own buffer because shs's storage may be rewritten during
    // the run by collect_best() (clear-on-improvement).
    std::vector<int> prev_best(n);
    bool has_prev_best = false;

    long long best_fit = LLONG_MAX;
    shs.clear();
    int g_idx = 0;
    int restarts_done = 0;

    // Global sparse cumulative-min curve. We only push a (gen, value)
    // change point when best_fit strictly decreases — for monotonically
    // non-increasing data this is lossless and orders of magnitude more
    // compact than a dense per-gen array. converge_gen is the gen at
    // which the run's final best_fit was first reached (== change_gens
    // back-element after the run ends).
    cumul_curve_out.change_gens.clear();
    cumul_curve_out.change_values.clear();
    cumul_curve_out.converge_gen = 0;
    long long prev_global_best = LLONG_MAX;

    for (int r = 0; ; r++) {
        if (p.restarts > 0 && r >= p.restarts) break;
        if (clock::now() >= deadline) break;

        long long restart_best = LLONG_MAX;
        int last_improve_gen = 0;
        int gens_this_restart = 0;

        // Refresh the seed from the global-best stored by shs. It may
        // have been updated mid-restart in any prior iteration; using
        // the current value gives the next restart the best evidence
        // accumulated so far.
        const int *seed_src = shs.get_first_solution();
        if (seed_src) {
            std::memcpy(prev_best.data(), seed_src, n * sizeof(int));
            has_prev_best = true;
        }

        init_population(pop.data(), pop_fit.data(), times.data(),
                        n, m, p.pop_size,
                        has_prev_best ? prev_best.data() : nullptr);

        for (int i = 0; i < p.pop_size; i++) {
            if (pop_fit[i] < restart_best) {
                restart_best = pop_fit[i];
                last_improve_gen = 0;
            }
            shs.collect_best(pop.data() + i * n, pop_fit[i], g_idx, best_fit);
        }
        if (best_fit < prev_global_best) {
            cumul_curve_out.change_gens.push_back(g_idx);
            cumul_curve_out.change_values.push_back(best_fit);
            prev_global_best = best_fit;
        }
        g_idx++;
        gens_this_restart = 1;

        bool time_expired = false;
        for (int gen = 0; gen < p.num_generations - 1; gen++) {

            if (clock::now() >= deadline) {
                time_expired = true;
                break;
            }

            select_decimation(pop_fit, mpool, p.mating_pool, ranked);

            int oc = 0;
            while (oc < p.pop_size) {
                int pi1 = mpool[rng.rand_int(p.mating_pool)];
                int pi2 = mpool[rng.rand_int(p.mating_pool)];
                while (pi2 == pi1) pi2 = mpool[rng.rand_int(p.mating_pool)];

                int *p1 = pop.data() + pi1 * n;
                int *p2 = pop.data() + pi2 * n;
                int *c1 = off.data() + oc * n;
                int *c2 = off.data() + (oc + 1) * n;

                if (rng.rand_double() < p.crossover_rate) {
                    int pt = 1 + rng.rand_int(n - 1);
                    std::memcpy(c1,      p1,      pt       * sizeof(int));
                    std::memcpy(c1 + pt, p2 + pt, (n - pt) * sizeof(int));
                    std::memcpy(c2,      p2,      pt       * sizeof(int));
                    std::memcpy(c2 + pt, p1 + pt, (n - pt) * sizeof(int));
                } else {
                    std::memcpy(c1, p1, n * sizeof(int));
                    std::memcpy(c2, p2, n * sizeof(int));
                }

                for (int j = 0; j < n; j++) {
                    if (rng.rand_double() < mutation_rate) c1[j] = rng.rand_int(m);
                    if (rng.rand_double() < mutation_rate) c2[j] = rng.rand_int(m);
                }

                off_fit[oc]     = evaluate(c1, times.data(), n, m);
                off_fit[oc + 1] = evaluate(c2, times.data(), n, m);
                oc += 2;
            }

            std::swap(pop, off);
            std::swap(pop_fit, off_fit);

            for (int i = 0; i < p.pop_size; i++) {
                if (pop_fit[i] < restart_best) {
                    restart_best = pop_fit[i];
                    last_improve_gen = gen + 1;
                }
                shs.collect_best(pop.data() + i * n, pop_fit[i], g_idx, best_fit);
            }
            if (best_fit < prev_global_best) {
                cumul_curve_out.change_gens.push_back(g_idx);
                cumul_curve_out.change_values.push_back(best_fit);
                prev_global_best = best_fit;
            }
            g_idx++;
            gens_this_restart++;
        }

        restarts_done++;

        std::fprintf(stderr, "  r=%d  local_best=%lld  converged_at_gen=%d/%d%s\n",
                     r, restart_best, last_improve_gen,
                     gens_this_restart,
                     time_expired ? "  (time expired)" : "");

        if (time_expired) break;
    }

    auto end_time = clock::now();
    elapsed_sec_out = std::chrono::duration<double>(end_time - start_time).count();
    best_fit_out = best_fit;

    // converge_gen is the gen at which the run's final best_fit was
    // first attained — that's the last change point's gen by construction.
    if (!cumul_curve_out.change_gens.empty())
        cumul_curve_out.converge_gen = cumul_curve_out.change_gens.back();

    // Feed the cumulative curve to result so it lands in mN.json. The
    // mini-GA has no useful per-restart curve (the carry-best blurs
    // restart boundaries), so each RUN contributes one sparse
    // cumulative-min curve. try_add_curve gates on best_fit < disk-best
    // (replace) or == disk-best (merge into top-5 by lowest converge_gen).
    if (!cumul_curve_out.change_gens.empty()) {
        result.try_add_curve(best_fit, cumul_curve_out);
    }

    return restarts_done;
}

/* ── read input file (whitespace-separated values) ────────────── */
static int read_jobs(const char *filename, std::vector<long long> &out,
                     int &num_rows, int &num_cols)
{
    std::ifstream f(filename);
    if (!f) { std::perror(filename); return -1; }

    int max_cols = 0, rows = 0;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        long long val;
        int line_cnt = 0;
        while (iss >> val) {
            out.push_back(val);
            line_cnt++;
        }
        if (line_cnt == 0) continue;
        if (line_cnt > max_cols) max_cols = line_cnt;
        rows++;
    }

    if (out.empty()) {
        std::fprintf(stderr, "%s: no job times found\n", filename);
        return -1;
    }

    num_rows = rows;
    num_cols = max_cols;
    return 0;
}

/* ── CLI ───────────────────────────────────────────────────────── */
static void print_usage(const char *prog)
{
    std::fprintf(stderr,
        "Usage: %s [OPTIONS]   (elitism variant: prev-restart best is carried)\n"
        "  -f  FILE  Input file                  (default: jobs1.txt)\n"
        "  -s  N     Number of servers (2-16)    (default: 2)\n"
        "  -p  N     Population size             (default: 10000)\n"
        "  -m  N     Mating pool %% of pop        (default: 20)\n"
        "  -g  N     Generations per restart      (default: 5000)\n"
        "  -c  N     Crossover rate %           (default: 90)\n"
        "  -r  N     Max restarts (0=unlimited)  (default: 0)\n"
        "  -t  N     Time limit in minutes (>=1) (default: 720)\n"
        "  -C  PATH  Write cumulative-min curve (across the whole run,\n"
        "            truncated at the gen where the best was first found)\n"
        "            to PATH as JSON. Always emitted; independent of\n"
        "            whether the run beat the disk record\n",
        prog);
}

static int parse_args(int argc, char **argv, GAParams &p, std::string &input_file)
{
    int mating_pool_pct = 20;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-f") == 0 && i + 1 < argc)
            input_file = argv[++i];
        else if (std::strcmp(argv[i], "-p") == 0 && i + 1 < argc)
            p.pop_size = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc)
            mating_pool_pct = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-g") == 0 && i + 1 < argc)
            p.num_generations = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-c") == 0 && i + 1 < argc)
            p.crossover_rate = std::atoi(argv[++i]) / 100.0;
        else if (std::strcmp(argv[i], "-r") == 0 && i + 1 < argc)
            p.restarts = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-s") == 0 && i + 1 < argc)
            p.servers = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc)
            p.time_limit = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "-C") == 0 && i + 1 < argc)
            p.curve_out_path = argv[++i];
        else { print_usage(argv[0]); return -1; }
    }

    if (p.pop_size < 2 || p.pop_size % 2 != 0) {
        std::fprintf(stderr, "Error: pop_size (%d) must be even and >= 2\n", p.pop_size);
        return -1;
    }
    if (mating_pool_pct < 1 || mating_pool_pct > 100) {
        std::fprintf(stderr, "Error: mating_pool %% (-m) must be 1-100\n");
        return -1;
    }
    if (p.num_generations < 1) {
        std::fprintf(stderr, "Error: generations (%d) must be >= 1\n", p.num_generations);
        return -1;
    }
    if (p.time_limit < 1) {
        std::fprintf(stderr, "Error: time limit (-t) must be >= 1 minute\n");
        return -1;
    }

    p.mating_pool = std::max(2, p.pop_size * mating_pool_pct / 100);
    return 0;
}

/* ── derive output directory from input filename ─────────────── */
static std::string make_results_dir(const std::string &input_file)
{
    std::string base = input_file;
    auto slash = base.find_last_of("/\\");
    if (slash != std::string::npos) base = base.substr(slash + 1);
    auto dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    return "results_" + base;
}

/* ── per-file advisory lock (POSIX flock; no-op on Windows) ───── */
// Used to serialize the "re-read JSON, decide, maybe write" critical
// section across concurrent genalg processes. Without this, two procs
// running in parallel can both cache an old disk_best at startup and
// then later overwrite each other's good results with worse ones (a
// classic TOCTOU race).
static int lock_acquire(const char *path)
{
#ifdef _WIN32
    (void)path;
    return -1;  // no locking; rely on re-read alone
#else
    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd != -1) flock(fd, LOCK_EX);
    return fd;
#endif
}

static void lock_release(int fd)
{
#ifdef _WIN32
    (void)fd;
#else
    if (fd != -1) {
        flock(fd, LOCK_UN);
        close(fd);
    }
#endif
}

/* ── main ─────────────────────────────────────────────────────── */
int main(int argc, char **argv)
{
    rng.seed(static_cast<uint64_t>(std::time(nullptr)));

    GAParams params;
    std::string input_file = "jobs1.txt";
    if (parse_args(argc, argv, params, input_file) != 0) return 1;

    int m = params.servers;
    if (m < 2 || m > MAX_SERVERS_CAP) {
        std::fprintf(stderr, "Error: servers must be between 2 and %d\n", MAX_SERVERS_CAP);
        return 1;
    }

    std::vector<long long> times;
    int num_rows, num_cols;
    if (read_jobs(input_file.c_str(), times, num_rows, num_cols) != 0) {
        std::fprintf(stderr, "Error: could not read %s\n", input_file.c_str());
        return 1;
    }
    int n = static_cast<int>(times.size());

    std::string results_dir = make_results_dir(input_file);

    std::fprintf(stderr, "Loaded %d tasks (%d lines, max %d per line) from %s\n",
                 n, num_rows, num_cols, input_file.c_str());
    char restarts_str[32];
    if (params.restarts > 0)
        std::snprintf(restarts_str, sizeof(restarts_str), "%d", params.restarts);
    else
        std::snprintf(restarts_str, sizeof(restarts_str), "unlimited");

    std::fprintf(stderr, "Config: POP=%d POOL=%d GEN=%d"
                 " RESTARTS=%s CROSS=%.0f%% MUT=1/%d SERVERS=%d"
                 " TIME=%.4gmin\n",
                 params.pop_size, params.mating_pool, params.num_generations,
                 restarts_str,
                 params.crossover_rate * 100.0, n, m,
                 params.time_limit);

    long long best_fit;
    double elapsed_sec = 0;
    SolHashSet shs(n);

    char json_path[512];
    MKDIR(results_dir.c_str());
    std::snprintf(json_path, sizeof(json_path), "%s/m%d.json",
                  results_dir.c_str(), m);

    ResultData result;
    result.read_json(json_path);

    std::fprintf(stderr, "Running GA for %d servers...\n", m);
    ConvergenceCurve cumul_curve;
    int restarts_done = run_ga(times, n, m, params, shs, best_fit, result,
                               elapsed_sec, cumul_curve);
    std::fprintf(stderr, "  Best fitness: %lld  (%d unique optimal solutions)\n",
                 best_fit, shs.count);
    std::fprintf(stderr, "  Elapsed: %.1fs  Restarts completed: %d\n",
                 elapsed_sec, restarts_done);

    // Write global cumulative-min curve if requested (-C PATH).
    // Always emitted, independent of whether the run beat the disk
    // record. Sparse change-point format: each (gen, value) pair marks
    // a strict improvement of the global best_fit, with the final pair
    // sitting at converge_gen.
    if (!params.curve_out_path.empty() && !cumul_curve.change_gens.empty()) {
        std::FILE *cf = std::fopen(params.curve_out_path.c_str(), "w");
        if (!cf) {
            std::fprintf(stderr, "Warning: could not write curve to %s\n",
                         params.curve_out_path.c_str());
        } else {
            std::fprintf(cf, "{\n");
            std::fprintf(cf, "  \"best_fitness\": %lld,\n", best_fit);
            std::fprintf(cf, "  \"curves\": [\n    {\"converge_gen\": %d, \"change_gens\": [",
                         cumul_curve.converge_gen);
            for (size_t j = 0; j < cumul_curve.change_gens.size(); j++)
                std::fprintf(cf, "%s%d", j ? ", " : "",
                             cumul_curve.change_gens[j]);
            std::fprintf(cf, "], \"change_values\": [");
            for (size_t j = 0; j < cumul_curve.change_values.size(); j++)
                std::fprintf(cf, "%s%lld", j ? ", " : "",
                             cumul_curve.change_values[j]);
            std::fprintf(cf, "]}\n  ]\n}\n");
            std::fclose(cf);
            std::fprintf(stderr, "  Curve written: %s (%zu change points)\n",
                         params.curve_out_path.c_str(),
                         cumul_curve.change_gens.size());
        }
    }

    const int *sol = shs.get_first_solution();

    // Lock + re-read + decide + write. Without this, concurrent procs
    // racing on the same JSON can clobber a better value with a worse
    // one (each proc caches disk_best at startup and never re-checks).
    int lock_fd = lock_acquire(json_path);

    ResultData fresh;
    fresh.read_json(json_path);

    bool changed = false;

    if (best_fit < fresh.best_fitness && sol) {
        fresh.best_fitness = best_fit;
        fresh.unique_solutions = shs.count;
        fresh.solution.assign(sol, sol + n);
        // result.curves are guaranteed to be at this best_fit because
        // try_add_curve cleared on improvement during the run.
        fresh.curves = result.curves;
        changed = true;
    } else if (best_fit == fresh.best_fitness) {
        if (fresh.solution.empty() && sol) {
            fresh.solution.assign(sol, sol + n);
            changed = true;
        }
        if (shs.count > fresh.unique_solutions) {
            fresh.unique_solutions = shs.count;
            changed = true;
        }
        // Merge our run's curves into fresh's curve list. result.curves
        // is at our best_fit only when our run updated result during the
        // run (i.e. result.best_fitness == best_fit); otherwise skip.
        if (result.best_fitness == best_fit) {
            for (const auto &cc : result.curves) {
                if (fresh.curves.size() < 5) {
                    fresh.curves.push_back(cc);
                    changed = true;
                } else if (cc.converge_gen < fresh.curves.back().converge_gen) {
                    fresh.curves.back() = cc;
                    changed = true;
                }
                std::sort(fresh.curves.begin(), fresh.curves.end(),
                          [](const ConvergenceCurve &a, const ConvergenceCurve &b) {
                              return a.converge_gen < b.converge_gen;
                          });
            }
        }
    }
    // best_fit > fresh.best_fitness: fresh disk has a better value than
    // our run; do not write anything.

    if (changed) {
        fresh.write_json(json_path);
        std::fprintf(stderr, "  Result updated: %s\n", json_path);
    }

    lock_release(lock_fd);

    std::printf("best_fitness=%lld\n", best_fit);
    std::printf("unique_solutions=%d\n", shs.count);
    std::printf("first_found_gen=%d\n", shs.first_gen);
    std::printf("elapsed_sec=%.1f\n", elapsed_sec);
    std::printf("restarts_completed=%d\n", restarts_done);

    return 0;
}
