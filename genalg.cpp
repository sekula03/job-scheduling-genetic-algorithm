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
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>

constexpr int MAX_SERVERS_CAP = 16;

struct GAParams {
    int    pop_size        = 10000;
    int    mating_pool     = 2000;  // populated from -m %% during arg parsing
    int    num_generations = 5000;
    double crossover_rate  = 0.90;
    int    restarts        = 0;
    int    time_limit      = 720;
    int    servers         = 2;
    int    seed_count      = 0;     // populated from -k %% during arg parsing
};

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
        return static_cast<int>(next() % max);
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

        int idx = static_cast<int>(h % capacity_);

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
    // of the resulting bytes.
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
            int idx = static_cast<int>(h % capacity_);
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

static long long evaluate(const int *genes, const long long *times, int n, int m)
{
    long long loads[m] = {0};
    long long max_load = 0;
    for (int i = 0; i < n; i++) {
        loads[genes[i]] += times[i];
        if (loads[genes[i]] > max_load) max_load = loads[genes[i]];
    }
    return max_load;
}

static void init_random(int *genes, int n, int m)
{
    for (int j = 0; j < n; j++) genes[j] = rng.rand_int(m);
}

static void init_lpt(int *genes, const long long *times, int n, int m)
{
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return times[a] > times[b]; });

    long long loads[m] = {0};
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int s = 1; s < m; s++)
            if (loads[s] < loads[best]) best = s;
        genes[idx[i]] = best;
        loads[best] += times[idx[i]];
    }
}

static void init_rand_perm_greedy(int *genes, const long long *times, int n, int m,
                                  int *perm)
{
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--)
        std::swap(perm[i], perm[rng.rand_int(i + 1)]);

    long long loads[m] = {0};
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int s = 1; s < m; s++)
            if (loads[s] < loads[best]) best = s;
        genes[perm[i]] = best;
        loads[best] += times[perm[i]];
    }
}

static void init_population(int *pop, long long *pop_fit,
                            const long long *times, int n, int m,
                            int pop_size, int seed_count,
                            const int *lpt_seed, int *perm_buf)
{
    int seeded = std::min(seed_count, pop_size);
    if (seeded > 0) {
        std::memcpy(pop, lpt_seed, n * sizeof(int));
        pop_fit[0] = evaluate(pop, times, n, m);
        for (int i = 1; i < seeded; i++) {
            int *g = pop + i * n;
            init_rand_perm_greedy(g, times, n, m, perm_buf);
            pop_fit[i] = evaluate(g, times, n, m);
        }
    }
    for (int i = seeded; i < pop_size; i++) {
        int *g = pop + i * n;
        init_random(g, n, m);
        pop_fit[i] = evaluate(g, times, n, m);
    }
}

/* ── selection ─────────────────────────────────────────────────── */
struct IdxFit { int idx; long long fit; };

static void select_decimation(const std::vector<long long> &pop_fit,
                              std::vector<int> &mpool, int pool_size)
{
    int pop_size = static_cast<int>(pop_fit.size());
    static std::vector<IdxFit> ranked;
    ranked.resize(pop_size);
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
// Sparse convergence curve: only the generations at which the running best
// changed are stored (change_gens[i] -> change_values[i]). The dense
// cumulative-min curve is a step function, so these transition points
// reconstruct it exactly. converge_gen is the generation the best was reached.
struct ConvergenceCurve {
    int                    converge_gen = 0;
    std::vector<int>       change_gens;
    std::vector<long long> change_values;
};

// On-disk best-result record for one (instance, server-count) pair; mirrors
// the m<N>.json sidecar.
struct Record {
    long long        best_fitness     = LLONG_MAX;
    int              unique_solutions = 0;
    std::vector<int> solution;
    ConvergenceCurve curve;
};

static void read_json(Record &rec, const char *path)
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

    rec.best_fitness = find_int("best_fitness");
    rec.unique_solutions = static_cast<int>(find_int("unique_solutions"));
    if (rec.unique_solutions < 0) rec.unique_solutions = 0;

    long long cg = find_int("converge_gen");
    rec.curve.converge_gen = (cg == LLONG_MAX) ? 0 : static_cast<int>(cg);

    auto find_array = [&](const char *key) -> std::pair<size_t, size_t> {
        std::string k = std::string("\"") + key + "\"";
        auto pos = content.find(k);
        if (pos == std::string::npos) return {std::string::npos, std::string::npos};
        auto bstart = content.find('[', pos);
        if (bstart == std::string::npos) return {std::string::npos, std::string::npos};
        auto bend = content.find(']', bstart);
        return {bstart + 1, bend};
    };

    auto [ss, se] = find_array("solution");
    if (ss != std::string::npos) {
        std::istringstream iss(content.substr(ss, se - ss));
        char c; int v;
        while (iss >> v) { rec.solution.push_back(v); iss >> c; }
    }

    auto [gs, ge] = find_array("change_gens");
    if (gs != std::string::npos) {
        std::istringstream iss(content.substr(gs, ge - gs));
        char c; int v;
        while (iss >> v) { rec.curve.change_gens.push_back(v); iss >> c; }
    }

    auto [vs, ve] = find_array("change_values");
    if (vs != std::string::npos) {
        std::istringstream iss(content.substr(vs, ve - vs));
        char c; long long v;
        while (iss >> v) { rec.curve.change_values.push_back(v); iss >> c; }
    }
}

static void write_json(const Record &rec, const char *path)
{
    std::FILE *f = std::fopen(path, "w");
    if (!f) {
        std::fprintf(stderr, "Warning: could not write %s\n", path);
        return;
    }

    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"best_fitness\": %lld,\n", rec.best_fitness);
    std::fprintf(f, "  \"unique_solutions\": %d,\n", rec.unique_solutions);

    std::fprintf(f, "  \"solution\": [");
    for (size_t i = 0; i < rec.solution.size(); i++)
        std::fprintf(f, "%s%d", i ? ", " : "", rec.solution[i]);
    std::fprintf(f, "],\n");

    std::fprintf(f, "  \"converge_gen\": %d,\n", rec.curve.converge_gen);
    std::fprintf(f, "  \"change_gens\": [");
    for (size_t i = 0; i < rec.curve.change_gens.size(); i++)
        std::fprintf(f, "%s%d", i ? ", " : "", rec.curve.change_gens[i]);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"change_values\": [");
    for (size_t i = 0; i < rec.curve.change_values.size(); i++)
        std::fprintf(f, "%s%lld", i ? ", " : "", rec.curve.change_values[i]);
    std::fprintf(f, "]\n");

    std::fprintf(f, "}\n");
    std::fclose(f);
}

static int lock_acquire(const char *path)
{
    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd != -1) flock(fd, LOCK_EX);
    return fd;
}

static void lock_release(int fd)
{
    if (fd != -1) {
        flock(fd, LOCK_UN);
        close(fd);
    }
}

// Lock, re-read disk, keep-best merge, write; the lock spans read+decide+write
// so concurrent processes can't clobber a better value. Returns true if written.
static bool commit_if_best(const Record &mine, const char *path)
{
    int lock_fd = lock_acquire(path);

    Record disk;
    read_json(disk, path);

    bool changed = false;
    if (mine.best_fitness < disk.best_fitness && !mine.solution.empty()) {
        disk = mine;
        changed = true;
    } else if (mine.best_fitness == disk.best_fitness) {
        if (disk.solution.empty() && !mine.solution.empty()) {
            disk.solution = mine.solution;
            changed = true;
        }
        if (mine.unique_solutions > disk.unique_solutions) {
            disk.unique_solutions = mine.unique_solutions;
            changed = true;
        }
        // Adopt our curve only if it converged faster than the disk one.
        if (!mine.curve.change_gens.empty() &&
            (disk.curve.change_gens.empty() ||
             mine.curve.converge_gen < disk.curve.converge_gen)) {
            disk.curve = mine.curve;
            changed = true;
        }
    }

    if (changed) write_json(disk, path);
    lock_release(lock_fd);
    return changed;
}

/* ── run GA ────────────────────────────────────────────────────── */
// All outputs of a run. `record` is the persistable subset (best_fitness,
// unique_solutions, solution, curve); the rest are ephemeral run metrics.
struct GAResult {
    Record record;
    double elapsed_sec   = 0.0;
    int    restarts_done = 0;
    int    first_gen     = -1;
};

static GAResult run_ga(const std::vector<long long> &times, const GAParams &p)
{
    GAResult out;
    SolHashSet shs(n);
    using clock = std::chrono::steady_clock;
    const auto start_time = clock::now();
    const auto deadline = start_time +
        std::chrono::duration<double>(p.time_limit * 60.0);

    int n = static_cast<int>(times.size());
    int m = p.servers;
    const double mutation_rate = 1.0 / n;

    std::vector<int>       pop(p.pop_size * n);
    std::vector<long long> pop_fit(p.pop_size);
    std::vector<int>       off(p.pop_size * n);
    std::vector<long long> off_fit(p.pop_size);
    std::vector<int>       mpool(p.mating_pool);

    // Per-restart convergence curve, built sparsely: a transition point is
    // appended only when the running best improves.
    ConvergenceCurve restart_curve;

    std::vector<int> lpt_seed;
    std::vector<int> perm_buf;
    if (p.seed_count > 0) {
        lpt_seed.resize(n);
        perm_buf.resize(n);
        init_lpt(lpt_seed.data(), times.data(), n, m);
    }

    long long best_fit = LLONG_MAX;
    shs.clear();
    int g_idx = 0;
    int restarts_done = 0;

    // Run-local tracker for the output record's curve: keep the per-restart
    // curve of the lowest restart_best seen this run; on a tie, prefer the
    // restart that converged faster (smaller converge_gen).
    long long local_best_fit = LLONG_MAX;
    int       local_best_cg  = INT_MAX;

    // Append a transition point (generation, new running best) to the curve.
    auto record_change = [&](int gen, long long value) {
        restart_curve.change_gens.push_back(gen);
        restart_curve.change_values.push_back(value);
        restart_curve.converge_gen = gen;
    };

    for (int r = 0; ; r++) {
        if (p.restarts > 0 && r >= p.restarts) break;
        if (clock::now() >= deadline) break;

        long long restart_best = LLONG_MAX;
        int gens_run = 1;
        restart_curve = ConvergenceCurve{};

        init_population(pop.data(), pop_fit.data(), times.data(),
                        n, m, p.pop_size, p.seed_count,
                        lpt_seed.data(), perm_buf.data());

        for (int i = 0; i < p.pop_size; i++) {
            if (pop_fit[i] < restart_best) restart_best = pop_fit[i];
            shs.collect_best(pop.data() + i * n, pop_fit[i], g_idx, best_fit);
        }
        record_change(0, restart_best);
        g_idx++;

        bool time_expired = false;
        for (int gen = 0; gen < p.num_generations - 1; gen++) {

            if (clock::now() >= deadline) {
                time_expired = true;
                break;
            }

            select_decimation(pop_fit, mpool, p.mating_pool);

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

            long long prev_best = restart_best;
            for (int i = 0; i < p.pop_size; i++) {
                if (pop_fit[i] < restart_best) restart_best = pop_fit[i];
                shs.collect_best(pop.data() + i * n, pop_fit[i], g_idx, best_fit);
            }
            if (restart_best < prev_best) record_change(gen + 1, restart_best);
            gens_run++;
            g_idx++;
        }

        restarts_done++;

        // Track the run's best curve: lowest restart_best, ties broken by
        // faster convergence. This is what gets merged to disk.
        if (restart_best < local_best_fit ||
            (restart_best == local_best_fit &&
             restart_curve.converge_gen < local_best_cg)) {
            local_best_fit = restart_best;
            local_best_cg = restart_curve.converge_gen;
            out.record.curve = restart_curve;
        }

        std::fprintf(stderr, "  r=%d  local_best=%lld  converged_at_gen=%d/%d%s\n",
                     r, restart_best, restart_curve.converge_gen, gens_run,
                     time_expired ? "  (time expired)" : "");

        if (time_expired) break;
    }

    auto end_time = clock::now();
    out.elapsed_sec             = std::chrono::duration<double>(end_time - start_time).count();
    out.restarts_done           = restarts_done;
    out.record.best_fitness     = best_fit;
    out.record.unique_solutions = shs.count;
    out.first_gen               = shs.first_gen;
    const int *sol = shs.get_first_solution();
    if (sol) out.record.solution.assign(sol, sol + n);
    return out;
}

// read input file (whitespace-separated values)
static int read_jobs(const char *filename, std::vector<long long> &out)
{
    std::ifstream f(filename);
    if (!f) { std::perror(filename); return -1; }

    std::string line;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        long long val;
        while (iss >> val) {
            out.push_back(val);
        }
    }

    if (out.empty()) {
        std::fprintf(stderr, "%s: no job times found\n", filename);
        return -1;
    }

    return 0;
}

static int parse_args(int argc, char **argv, GAParams &p, std::string &input_file)
{
    int mating_pool_pct = 20;
    int seed_pct = 0;
    input_file = "jobs1.txt";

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
            p.time_limit = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-k") == 0 && i + 1 < argc)
            seed_pct = std::atoi(argv[++i]);
    }

    if (p.servers < 2 || p.servers > MAX_SERVERS_CAP) {
        std::fprintf(stderr, "Error: parameter 'servers' must be between 2 and %d\n", MAX_SERVERS_CAP);
        return -1;
    }
    if (p.pop_size < 2) {
        std::fprintf(stderr, "Error: parameter 'population size' must be >= 2\n");
        return -1;
    }
    if (mating_pool_pct < 1 || mating_pool_pct > 100) {
        std::fprintf(stderr, "Error: parameter 'mating pool' must be between 1 and 100\n");
        return -1;
    }
    if (p.num_generations < 1) {
        std::fprintf(stderr, "Error: parameter 'generations'  must be >= 1\n");
        return -1;
    }
    if (p.time_limit < 1) {
        std::fprintf(stderr, "Error: parameter 'time limit' must be >= 1\n");
        return -1;
    }
    if (seed_pct < 0 || seed_pct > 100) {
        std::fprintf(stderr, "Error: parameter 'seeds' must be between 0 and 100\n");
        return -1;
    }

    p.mating_pool = std::max(2, p.pop_size * mating_pool_pct / 100);
    p.seed_count  = (seed_pct > 0)
        ? std::max(1, p.mating_pool * seed_pct / 100)
        : 0;
    return 0;
}

// strip directory and extension from input path -> bare instance label
static std::string input_basename(const std::string &input_file)
{
    std::string base = input_file;
    auto slash = base.find_last_of("/\\");
    if (slash != std::string::npos) base = base.substr(slash + 1);
    auto dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    return base;
}

/* ── main ─────────────────────────────────────────────────────── */
/*
    Usage: %s [OPTIONS]\n
      -f  FILE  Input file                  (default: jobs1.txt)
      -s  N     Number of servers (2-16)    (default: 2)
      -p  N     Population size             (default: 10000)
      -m  N     Mating pool %% of pop        (default: 20)
      -g  N     Generations per restart      (default: 5000)
      -c  N     Crossover rate %           (default: 90)
      -r  N     Max restarts (0=unlimited)  (default: 0)
      -t  N     Time limit in minutes (>=1) (default: 720)
*/
int main(int argc, char **argv)
{
    rng.seed(static_cast<uint64_t>(std::time(nullptr)));

    GAParams params;
    std::string input_file;
    if (parse_args(argc, argv, params, input_file) != 0) return 1;

    std::vector<long long> times;
    if (read_jobs(input_file.c_str(), times) != 0) {
        std::fprintf(stderr, "Error: could not read %s\n", input_file.c_str());
        return 1;
    }
    int m = params.servers;

    std::string results_dir = "results_" + input_basename(input_file);

    std::string restarts_str = (params.restarts > 0)
        ? std::to_string(params.restarts)
        : "unlimited";

    std::fprintf(stderr, "Config: POP=%d POOL=%d GEN=%d"
                 " RESTARTS=%s CROSS=%.0f%% MUT=1/%d SERVERS=%d"
                 " TIME=%dmin\n",
                 params.pop_size, params.mating_pool, params.num_generations,
                 restarts_str.c_str(),
                 params.crossover_rate * 100.0,
                 static_cast<int>(times.size()),
                 m, params.time_limit);

    char json_path[512];
    mkdir(results_dir.c_str(), 0755);
    std::snprintf(json_path, sizeof(json_path), "%s/m%d.json",
                  results_dir.c_str(), m);

    std::fprintf(stderr, "Running GA for %d servers...\n", m);
    GAResult run = run_ga(times, params);
    const Record &rec = run.record;
    std::fprintf(stderr, "  Best fitness: %lld  (%d unique optimal solutions)\n",
                 rec.best_fitness, rec.unique_solutions);
    std::fprintf(stderr, "  Elapsed: %.1fs  Restarts completed: %d\n",
                 run.elapsed_sec, run.restarts_done);

    // Per-run full-record dump: every run writes its own JSON (same schema as
    // the best-solution file) to an auto-named path under runs_<input>/.
    std::string runs_dir = "runs_" + input_basename(input_file);
    mkdir(runs_dir.c_str(), 0755);
    char ts[32];
    std::time_t now = std::time(nullptr);
    std::strftime(ts, sizeof(ts), "%Y%m%d_%H%M%S", std::localtime(&now));
    char output_path[512];
    std::snprintf(output_path, sizeof(output_path), "%s/output_m%d_%s_%d.json",
                  runs_dir.c_str(), m, ts, static_cast<int>(getpid()));
    write_json(rec, output_path);
    std::fprintf(stderr, "  Output written: %s\n", output_path);

    if (commit_if_best(rec, json_path))
        std::fprintf(stderr, "  Result updated: %s\n", json_path);

    std::printf("best_fitness=%lld\n", rec.best_fitness);
    std::printf("unique_solutions=%d\n", rec.unique_solutions);
    std::printf("first_found_gen=%d\n", run.first_gen);
    std::printf("elapsed_sec=%.1f\n", run.elapsed_sec);
    std::printf("restarts_completed=%d\n", run.restarts_done);

    return 0;
}
