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
    int    mating_pool     = 2000;
    int    num_generations = 5000;
    double crossover_rate  = 0.90;
    int    restarts        = 0;
    int    time_limit      = 720;
    int    servers         = 2;
    int    seed_count      = 0;
};

class RNG {
public:
    static int rand_int(int max)
    {
        return next() % max;
    }

    static double rand_double()
    {
        return (next() >> 11) * 0x1.0p-53;
    }

private:
    static uint64_t next()
    {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 7;
        state_ ^= state_ << 17;
        return state_;
    }

    inline static uint64_t state_ = std::time(nullptr);
};

class SolHashSet {
public:
    int count     = 0;
    int first_gen = -1;
    int best_fit  = INT_MAX;

    SolHashSet() = default;

    explicit SolHashSet(int n)
        : n_(n), capacity_(256), mask_(capacity_ - 1),
          keys_(capacity_ * n_, 0),
          used_(capacity_, 0),
          canon_buf_(n_) {}

    void clear()
    {
        count = 0;
        first_gen = -1;
        first_slot_ = -1;
        std::fill(used_.begin(), used_.end(), 0);
    }

    void offer(const char *genes, int fitness, int gen)
    {
        if (fitness > best_fit) return;
        unsigned h = canonicalize_and_hash(genes);
        if (fitness < best_fit) {
            best_fit = fitness;
            clear();
        }
        insert(h, gen);
    }

    const char *get_first_solution() const
    {
        if (first_slot_ == -1) return nullptr;
        return keys_.data() + first_slot_ * n_;
    }

private:
    // FNV-1a 32-bit: fold one byte into the running hash.
    static inline unsigned fnv_mix(unsigned h, char v)
    {
        h ^= static_cast<unsigned char>(v);
        h *= 16777619u;
        return h;
    }

    // Single-pass: relabel servers canonically AND compute FNV-1a hash
    // of the resulting bytes.
    unsigned canonicalize_and_hash(const char *raw)
    {
        char map[MAX_SERVERS_CAP];
        std::fill(map, map + MAX_SERVERS_CAP, (char)0xff);

        char next_label = 0;
        unsigned h = 2166136261u;
        for (int i = 0; i < n_; i++) {
            int ri = raw[i];
            char label = map[ri];
            if (label == (char)0xff) {
                label = next_label++;
                map[ri] = label;
            }
            canon_buf_[i] = label;
            h = fnv_mix(h, canon_buf_[i]);
        }
        return h;
    }

    // FNV-1a 32-bit hash (used only by resize() for rehashing existing keys)
    unsigned hash(const char *data) const
    {
        unsigned h = 2166136261u;
        for (int i = 0; i < n_; i++)
            h = fnv_mix(h, data[i]);
        return h;
    }

    bool insert(unsigned h, int gen)
    {
        if (count * 4 >= capacity_ * 3)
            resize();

        int idx = h & mask_;
        while (used_[idx]) {
            if (std::memcmp(keys_.data() + idx * n_, canon_buf_.data(), n_) == 0)
                return false;
            idx = (idx + 1) & mask_;
        }

        std::memcpy(keys_.data() + idx * n_, canon_buf_.data(), n_);
        used_[idx] = 1;
        count++;
        if (first_slot_ == -1) {
            first_slot_ = idx;
            first_gen = gen;
        }
        return true;
    }

    void resize()
    {
        int old_cap   = capacity_;
        int old_first = first_slot_;
        auto old_keys = std::move(keys_);
        auto old_used = std::move(used_);

        capacity_ *= 2;
        mask_ = capacity_ - 1;
        keys_.assign(capacity_ * n_, 0);
        used_.assign(capacity_, 0);
        first_slot_ = -1;
        count = 0;

        for (int i = 0; i < old_cap; i++) {
            if (!old_used[i]) continue;
            const char *k = old_keys.data() + i * n_;
            unsigned h = hash(k);
            int idx = h & mask_;
            while (used_[idx])
                idx = (idx + 1) & mask_;
            std::memcpy(keys_.data() + idx * n_, k, n_);
            used_[idx] = 1;
            count++;
            if (i == old_first) first_slot_ = idx;
        }
    }

    int n_          = 0;
    int capacity_   = 0;
    int mask_       = 0;
    int first_slot_ = -1;
    std::vector<char> keys_;
    std::vector<char> used_;
    std::vector<char> canon_buf_;
};

class HyperLogLog {
    static constexpr int      P            = 14;
    static constexpr int      M            = 1 << P;
    static constexpr int      BUCKET_SHIFT = 64 - P;
    static constexpr uint64_t W_MASK       = (1ULL << BUCKET_SHIFT) - 1;

public:
    int first_gen = -1;
    int best_fit  = INT_MAX;

    HyperLogLog() = default;

    explicit HyperLogLog(int n) : n_(n), canon_buf_(n) {}

    void clear()
    {
        std::fill(regs_, regs_ + M, 0);
        first_gen = -1;
    }

    void offer(const char *genes, int fitness, int gen)
    {
        if (fitness > best_fit) return;
        canonicalize(genes);
        if (fitness < best_fit) {
            best_fit = fitness;
            clear();
        }
        add(gen);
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
    void canonicalize(const char *raw)
    {
        char map[MAX_SERVERS_CAP];
        std::fill(map, map + MAX_SERVERS_CAP, (char)0xff);
        char next_label = 0;
        for (int i = 0; i < n_; i++) {
            int ri = raw[i];
            if (map[ri] == (char)0xff) map[ri] = next_label++;
            canon_buf_[i] = map[ri];
        }
    }

    // FNV-1a 64-bit hash
    uint64_t hash(const char *data) const
    {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < n_; i++) {
            h ^= static_cast<unsigned char>(data[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    void add(int gen)
    {
        uint64_t h = hash(canon_buf_.data());
        int bucket = static_cast<int>(h >> BUCKET_SHIFT);
        uint64_t w = h & W_MASK;
        int rho = (w == 0) ? (BUCKET_SHIFT + 1) : (__builtin_clzll(w) - P + 1);
        if (rho > regs_[bucket])
            regs_[bucket] = static_cast<unsigned char>(rho);
        if (first_gen == -1 || gen < first_gen)
            first_gen = gen;
    }

    int n_ = 0;
    unsigned char regs_[M] {};
    std::vector<char> canon_buf_;
};

static int evaluate(const char *genes, const int *times, int n, int m)
{
    int loads[m] = {0};
    int max_load = 0;
    for (int i = 0; i < n; i++) {
        int s = genes[i];
        loads[s] += times[i];
        if (loads[s] > max_load) max_load = loads[s];
    }
    return max_load;
}

static void init_random(char *genes, int n, int m)
{
    for (int j = 0; j < n; j++) genes[j] = RNG::rand_int(m);
}

static int init_lpt(char *genes, const int *times, int n, int m)
{
    static std::vector<char> seed;
    static std::vector<int> idx;
    static int fitness = -1;
    if (!seed.empty()) {
        std::memcpy(genes, seed.data(), n);
        return fitness;
    }
    seed.resize(n);
    idx.resize(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return times[a] > times[b]; });
    int loads[m] = {0};
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int s = 1; s < m; s++)
            if (loads[s] < loads[best]) best = s;
        seed[idx[i]] = static_cast<char>(best);
        loads[best] += times[idx[i]];
    }
    std::memcpy(genes, seed.data(), n);
    fitness = evaluate(genes, times, n, m);
    return fitness;
}

static void init_rand_perm(char *genes, const int *times, int n, int m)
{
    static std::vector<int> perm;
    if (perm.empty()) perm.resize(n);
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--)
        std::swap(perm[i], perm[RNG::rand_int(i + 1)]);
    int loads[m] = {0};
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int s = 1; s < m; s++)
            if (loads[s] < loads[best]) best = s;
        genes[perm[i]] = static_cast<char>(best);
        loads[best] += times[perm[i]];
    }
}

static void init_population(char *pop, int *pop_fit,
                            const int *times, int n, int m,
                            int pop_size, int seed_count)
{
    if (seed_count > 0) {
        pop_fit[0] = init_lpt(pop, times, n, m);
        for (int i = 1; i < seed_count; i++) {
            char *g = pop + i * n;
            init_rand_perm(g, times, n, m);
            pop_fit[i] = evaluate(g, times, n, m);
        }
    }
    for (int i = seed_count; i < pop_size; i++) {
        char *g = pop + i * n;
        init_random(g, n, m);
        pop_fit[i] = evaluate(g, times, n, m);
    }
}

/* ── selection ─────────────────────────────────────────────────── */
struct IdxFit { int idx; int fit; };

static void decimation(const std::vector<int> &pop_fit, std::vector<int> &mating_pool)
{
    int pop_size = pop_fit.size();
    int pool_size = mating_pool.size();
    static std::vector<IdxFit> ranked;
    if (ranked.empty()) ranked.resize(pop_size);
    for (int i = 0; i < pop_size; i++)
        ranked[i] = {i, pop_fit[i]};
    if (pool_size < pop_size)
        std::nth_element(ranked.begin(), ranked.begin() + pool_size,
                         ranked.begin() + pop_size,
                         [](const IdxFit &a, const IdxFit &b) { return a.fit < b.fit; });
    for (int i = 0; i < pool_size; i++)
        mating_pool[i] = ranked[i].idx;
}

/* ── persistent result data (JSON per m) ──────────────────────── */
// Sparse convergence curve: only the generations at which the running best
// changed are stored (change_gens[i] -> change_values[i]). The dense
// cumulative-min curve is a step function, so these transition points
// reconstruct it exactly. converge_gen is the generation the best was reached.
struct ConvergenceCurve {
    int converge_gen = 0;
    std::vector<int> change_gens;
    std::vector<int> change_values;
};

// On-disk best-result record for one (instance, server-count) pair; mirrors
// the m<N>.json sidecar.
struct Record {
    int best_fitness = INT_MAX;
    int unique_solutions = 0;
    std::vector<char> solution;
    ConvergenceCurve curve;
};

static void read_json(Record &rec, const char *path)
{
    std::ifstream f(path);
    if (!f) return;

    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());

    auto find_int = [&](const char *key) -> int {
        std::string k = std::string("\"") + key + "\"";
        auto pos = content.find(k);
        if (pos == std::string::npos) return INT_MAX;
        pos = content.find(':', pos);
        if (pos == std::string::npos) return INT_MAX;
        return static_cast<int>(std::atoll(content.c_str() + pos + 1));
    };

    rec.best_fitness = find_int("best_fitness");
    rec.unique_solutions = find_int("unique_solutions");
    if (rec.unique_solutions < 0) rec.unique_solutions = 0;

    int cg = find_int("converge_gen");
    rec.curve.converge_gen = (cg == INT_MAX) ? 0 : cg;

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
        while (iss >> v) { rec.solution.push_back(static_cast<char>(v)); iss >> c; }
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
        char c; int v;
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
    std::fprintf(f, "  \"best_fitness\": %d,\n", rec.best_fitness);
    std::fprintf(f, "  \"unique_solutions\": %d,\n", rec.unique_solutions);

    std::fprintf(f, "  \"solution\": [");
    for (size_t i = 0; i < rec.solution.size(); i++)
        std::fprintf(f, "%s%d", i ? ", " : "", (int)(unsigned char)rec.solution[i]);
    std::fprintf(f, "],\n");

    std::fprintf(f, "  \"converge_gen\": %d,\n", rec.curve.converge_gen);
    std::fprintf(f, "  \"change_gens\": [");
    for (size_t i = 0; i < rec.curve.change_gens.size(); i++)
        std::fprintf(f, "%s%d", i ? ", " : "", rec.curve.change_gens[i]);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"change_values\": [");
    for (size_t i = 0; i < rec.curve.change_values.size(); i++)
        std::fprintf(f, "%s%d", i ? ", " : "", rec.curve.change_values[i]);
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

static GAResult run_ga(const std::vector<int> &times, const GAParams &p)
{
    int n = times.size();
    int m = p.servers;

    GAResult out;
    SolHashSet shs(n);
    using clock = std::chrono::steady_clock;
    const auto start_time = clock::now();
    const auto deadline = start_time +
        std::chrono::duration<double>(p.time_limit * 60.0);

    const double mutation_rate = 1.0 / n;

    std::vector<char> pop(p.pop_size * n);
    std::vector<int> pop_fit(p.pop_size);
    std::vector<char> off(p.pop_size * n);
    std::vector<int> off_fit(p.pop_size);
    std::vector<int> mpool(p.mating_pool);

    // Per-restart convergence curve, built sparsely: a transition point is
    // appended only when the running best improves.
    ConvergenceCurve restart_curve;

    int best_fit = INT_MAX;
    int g_idx = 0;
    int restarts_done = 0;

    // Run-local tracker for the output record's curve: keep the per-restart
    // curve of the lowest restart_best seen this run; on a tie, prefer the
    // restart that converged faster (smaller converge_gen).
    int local_best_fit = INT_MAX;
    int local_best_cg  = INT_MAX;

    // Append a transition point (generation, new running best) to the curve.
    auto record_change = [&](int gen, int value) {
        restart_curve.change_gens.push_back(gen);
        restart_curve.change_values.push_back(value);
        restart_curve.converge_gen = gen;
    };

    for (int r = 0; ; r++) {
        if (p.restarts > 0 && r >= p.restarts) break;
        if (clock::now() >= deadline) break;

        int restart_best = INT_MAX;
        int gens_run = 1;
        restart_curve = ConvergenceCurve{};

        init_population(pop.data(), pop_fit.data(), times.data(),
                        n, m, p.pop_size, p.seed_count);

        for (int i = 0; i < p.pop_size; i++) {
            if (pop_fit[i] < restart_best) restart_best = pop_fit[i];
            shs.offer(pop.data() + i * n, pop_fit[i], g_idx);
        }
        record_change(0, restart_best);
        g_idx++;

        bool time_expired = false;
        for (int gen = 0; gen < p.num_generations - 1; gen++) {

            if (clock::now() >= deadline) {
                time_expired = true;
                break;
            }

            decimation(pop_fit, mpool);

            int oc = 0;
            while (oc < p.pop_size) {
                int pi1 = mpool[RNG::rand_int(p.mating_pool)];
                int pi2 = mpool[RNG::rand_int(p.mating_pool)];
                while (pi2 == pi1) pi2 = mpool[RNG::rand_int(p.mating_pool)];

                char *p1 = pop.data() + pi1 * n;
                char *p2 = pop.data() + pi2 * n;
                char *c1 = off.data() + oc * n;
                char *c2 = off.data() + (oc + 1) * n;

                if (RNG::rand_double() < p.crossover_rate) {
                    int pt = 1 + RNG::rand_int(n - 1);
                    std::memcpy(c1,      p1,      pt       * sizeof(char));
                    std::memcpy(c1 + pt, p2 + pt, (n - pt) * sizeof(char));
                    std::memcpy(c2,      p2,      pt       * sizeof(char));
                    std::memcpy(c2 + pt, p1 + pt, (n - pt) * sizeof(char));
                } else {
                    std::memcpy(c1, p1, n * sizeof(char));
                    std::memcpy(c2, p2, n * sizeof(char));
                }

                for (int j = 0; j < n; j++) {
                    if (RNG::rand_double() < mutation_rate) c1[j] = static_cast<char>(RNG::rand_int(m));
                    if (RNG::rand_double() < mutation_rate) c2[j] = static_cast<char>(RNG::rand_int(m));
                }

                off_fit[oc]     = evaluate(c1, times.data(), n, m);
                off_fit[oc + 1] = evaluate(c2, times.data(), n, m);
                oc += 2;
            }

            std::swap(pop, off);
            std::swap(pop_fit, off_fit);

            int prev_best = restart_best;
            for (int i = 0; i < p.pop_size; i++) {
                if (pop_fit[i] < restart_best) restart_best = pop_fit[i];
                shs.offer(pop.data() + i * n, pop_fit[i], g_idx);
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

        std::fprintf(stderr, "  r=%d  local_best=%d  converged_at_gen=%d/%d%s\n",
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
    const char *sol = shs.get_first_solution();
    if (sol) out.record.solution.assign(sol, sol + n);
    return out;
}

// read input file (whitespace-separated values)
static int read_jobs(const char *filename, std::vector<int> &out)
{
    std::ifstream f(filename);
    if (!f) { std::perror(filename); return -1; }

    std::string line;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        int val;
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
    p.seed_count = std::min(p.seed_count, p.pop_size);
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
    GAParams params;
    std::string input_file;
    if (parse_args(argc, argv, params, input_file) != 0) return 1;

    std::vector<int> times;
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
    std::fprintf(stderr, "  Best fitness: %d  (%d unique optimal solutions)\n",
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
                  runs_dir.c_str(), m, ts, getpid());
    write_json(rec, output_path);
    std::fprintf(stderr, "  Output written: %s\n", output_path);

    if (commit_if_best(rec, json_path))
        std::fprintf(stderr, "  Result updated: %s\n", json_path);

    std::printf("best_fitness=%d\n", rec.best_fitness);
    std::printf("unique_solutions=%d\n", rec.unique_solutions);
    std::printf("first_found_gen=%d\n", run.first_gen);
    std::printf("elapsed_sec=%.1f\n", run.elapsed_sec);
    std::printf("restarts_completed=%d\n", run.restarts_done);

    return 0;
}
