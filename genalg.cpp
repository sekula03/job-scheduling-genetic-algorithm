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
#include <chrono>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#include "json.hpp"

constexpr int MAX_SERVERS_CAP = 16;

struct GAParams {
    int    pop_size   = 10000;
    int    pool_size  = 2000;
    int    gens       = 5000;
    double c_rate     = 0.90;
    int    restarts   = 0;
    int    time_limit = 720;
    int    servers    = 2;
    int    seeds      = 0;
    bool   elitism    = false;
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
    explicit SolHashSet(int n)
        : n_(n), capacity_(256), mask_(capacity_ - 1),
          keys_(capacity_ * n_, 0),
          used_(capacity_, false),
          hashes_(capacity_, 0),
          canon_buf_(n_) {}

    void offer(const uint8_t *genes, int fitness)
    {
        if (fitness > best_fitness_) return;
        if (fitness < best_fitness_) {
            best_fitness_ = fitness;
            clear();
        }
        insert(genes);
    }

    const uint8_t *solution() const
    {
        if (sol_slot_ == -1) return nullptr;
        return keys_.data() + sol_slot_ * n_;
    }

    int count() const { return count_; }

    int best_fitness() const { return best_fitness_; }

private:
    void clear()
    {
        count_ = 0;
        sol_slot_ = -1;
        capacity_ = 256;
        mask_ = capacity_ - 1;
        keys_.assign(capacity_ * n_, 0);
        used_.assign(capacity_, false);
        hashes_.assign(capacity_, 0);
    }

    void insert(const uint8_t *genes)
    {
        if (count_ * 4 >= capacity_ * 3)
            resize();

        unsigned h = canonicalize_and_hash(genes);
        int idx = h & mask_;
        while (used_[idx]) {
            if (std::memcmp(keys_.data() + idx * n_, canon_buf_.data(), n_) == 0)
                return;
            idx = (idx + 1) & mask_;
        }

        std::memcpy(keys_.data() + idx * n_, canon_buf_.data(), n_);
        hashes_[idx] = h;
        used_[idx] = true;
        count_++;
        sol_slot_ = idx;
    }

    void resize()
    {
        int old_cap     = capacity_;
        auto old_keys   = std::move(keys_);
        auto old_used   = std::move(used_);
        auto old_hashes = std::move(hashes_);

        capacity_ *= 2;
        mask_ = capacity_ - 1;
        keys_.assign(capacity_ * n_, 0);
        used_.assign(capacity_, false);
        hashes_.assign(capacity_, 0);
        count_ = 0;

        for (int i = 0; i < old_cap; i++) {
            if (!old_used[i]) continue;
            const uint8_t *k = old_keys.data() + i * n_;
            unsigned h = old_hashes[i];
            int idx = h & mask_;
            while (used_[idx])
                idx = (idx + 1) & mask_;
            std::memcpy(keys_.data() + idx * n_, k, n_);
            hashes_[idx] = h;
            used_[idx] = true;
            count_++;
            sol_slot_ = idx;
        }
    }

    static inline unsigned fnv_mix(unsigned h, uint8_t v)
    {
        h ^= v;
        h *= 16777619u;
        return h;
    }

    unsigned canonicalize_and_hash(const uint8_t *raw)
    {
        uint8_t map[MAX_SERVERS_CAP];
        std::fill(map, map + MAX_SERVERS_CAP, uint8_t(0xff));
        uint8_t next_label = 0;
        unsigned h = 2166136261u;
        for (int i = 0; i < n_; i++) {
            int ri = raw[i];
            if (map[ri] == 0xff) map[ri] = next_label++;
            canon_buf_[i] = map[ri];
            h = fnv_mix(h, canon_buf_[i]);
        }
        return h;
    }

    int best_fitness_ = INT_MAX;
    int count_ = 0;
    int n_ = 0;
    int capacity_ = 0;
    int mask_ = 0;
    int sol_slot_ = -1;
    std::vector<uint8_t> keys_;
    std::vector<bool> used_;
    std::vector<unsigned> hashes_;
    std::vector<uint8_t> canon_buf_;
};

class HyperLogLog {
    static constexpr int      P            = 14;
    static constexpr int      M            = 1 << P;
    static constexpr int      BUCKET_SHIFT = 64 - P;
    static constexpr uint64_t W_MASK       = (1ULL << BUCKET_SHIFT) - 1;

public:
    explicit HyperLogLog(int n) : n_(n), canon_buf_(n) {}

    void offer(const uint8_t *genes, int fitness)
    {
        if (fitness > best_fitness_) return;
        if (fitness < best_fitness_) {
            best_fitness_ = fitness;
            clear();
        }
        insert(genes);
    }

    const uint8_t *solution() const
    {
        return has_solution_ ? sol_buf_.data() : nullptr;
    }

    int count() const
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

    int best_fitness() const { return best_fitness_; }

private:
    void clear()
    {
        std::fill(regs_, regs_ + M, 0);
        has_solution_ = false;
    }

    void insert(const uint8_t *genes)
    {
        uint64_t h = canonicalize_and_hash(genes);
        if (!has_solution_) {
            sol_buf_.assign(canon_buf_.begin(), canon_buf_.end());
            has_solution_ = true;
        }
        int bucket = h >> BUCKET_SHIFT;
        uint64_t w = h & W_MASK;
        int rho = (w == 0) ? (BUCKET_SHIFT + 1) : (__builtin_clzll(w) - P + 1);
        if (rho > regs_[bucket])
            regs_[bucket] = rho;
    }

    static inline uint64_t fnv64_mix(uint64_t h, uint8_t v)
    {
        h ^= v;
        h *= 1099511628211ULL;
        return h;
    }

    uint64_t canonicalize_and_hash(const uint8_t *raw)
    {
        uint8_t map[MAX_SERVERS_CAP];
        std::fill(map, map + MAX_SERVERS_CAP, uint8_t(0xff));
        uint8_t next_label = 0;
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < n_; i++) {
            int ri = raw[i];
            if (map[ri] == 0xff) map[ri] = next_label++;
            canon_buf_[i] = map[ri];
            h = fnv64_mix(h, canon_buf_[i]);
        }
        return h;
    }

    bool has_solution_ = false;
    int best_fitness_  = INT_MAX;
    int n_ = 0;
    uint8_t regs_[M] {};
    std::vector<uint8_t> canon_buf_;
    std::vector<uint8_t> sol_buf_;
};

static int evaluate(const uint8_t *genes, const int *times, int n)
{
    int loads[MAX_SERVERS_CAP] = {0};
    int max_load = 0;
    for (int i = 0; i < n; i++) {
        uint8_t s = genes[i];
        loads[s] += times[i];
        if (loads[s] > max_load) max_load = loads[s];
    }
    return max_load;
}

class Population {
public:
    Population(int size, int n, const int *times, uint8_t m, int seed_count)
        : genes_(size * n),
          fitness_(size), n_(n), times_(times),
          m_(m), seed_count_(seed_count), scratch_(n), lpt_data_(n)
    {
        build_lpt();
    }

    int size() const { return fitness_.size(); }

    uint8_t       *individual(int i)       { return genes_.data() + i * n_; }
    const uint8_t *individual(int i) const { return genes_.data() + i * n_; }

    int  fitness(int i) const { return fitness_[i]; }
    int &fitness(int i)       { return fitness_[i]; }

    // Seat the elitist in the last slot
    void inject(const uint8_t *genome, int fit)
    {
        int slot = size() - 1;
        std::memcpy(individual(slot), genome, n_);
        fitness_[slot] = fit;
        injected_ = true;
    }

    // Fill every slot not taken by inject(): the cached LPT seed, then
    // random-permutation greedy seeds, then uniform-random genomes.
    void initialize()
    {
        int count = injected_ ? size() - 1 : size();
        injected_ = false;
        int seeds = std::min(seed_count_, count);
        if (seeds > 0) {
            std::memcpy(individual(0), lpt_data_.data(), n_);
            fitness_[0] = lpt_fitness_;
            for (int i = 1; i < seeds; i++)
                init_random_permutation(i);
        }
        for (int i = seeds; i < count; i++)
            init_random(i);
    }

private:
    void init_random(int i)
    {
        uint8_t *g = individual(i);
        for (int j = 0; j < n_; j++) g[j] = RNG::rand_int(m_);
        fitness_[i] = evaluate(g, times_, n_);
    }

    void init_random_permutation(int i)
    {
        for (int k = 0; k < n_; k++) scratch_[k] = k;
        for (int k = n_ - 1; k > 0; k--)
            std::swap(scratch_[k], scratch_[RNG::rand_int(k + 1)]);
        uint8_t *g = individual(i);
        greedy_assign(g);
        fitness_[i] = evaluate(g, times_, n_);
    }

    // LPT (longest-processing-time greedy): sort jobs descending, list-schedule.
    void build_lpt()
    {
        for (int k = 0; k < n_; k++) scratch_[k] = k;
        std::sort(scratch_.begin(), scratch_.end(),
                  [&](int a, int b) { return times_[a] > times_[b]; });
        greedy_assign(lpt_data_.data());
        lpt_fitness_ = evaluate(lpt_data_.data(), times_, n_);
    }

    // Assign jobs in scratch_ order to the least-loaded server (list scheduling).
    void greedy_assign(uint8_t *genes)
    {
        int loads[MAX_SERVERS_CAP] = {0};
        for (int k = 0; k < n_; k++) {
            uint8_t best = 0;
            for (uint8_t s = 1; s < m_; s++)
                if (loads[s] < loads[best]) best = s;
            genes[scratch_[k]] = best;
            loads[best] += times_[scratch_[k]];
        }
    }

    std::vector<uint8_t> genes_;
    std::vector<int> fitness_;
    int n_;
    const int *times_;
    uint8_t m_;
    int seed_count_;
    std::vector<int> scratch_;
    std::vector<uint8_t> lpt_data_;
    int lpt_fitness_ = -1;
    bool injected_ = false;
};

static void select(const Population &pop, std::vector<int> &mating_pool)
{
    struct IdxFit { int idx; int fit; };

    int pop_size = pop.size();
    int pool_size = mating_pool.size();
    static std::vector<IdxFit> ranked;
    if (ranked.empty()) ranked.resize(pop_size);
    for (int i = 0; i < pop_size; i++)
        ranked[i] = {i, pop.fitness(i)};
    if (pool_size < pop_size)
        std::nth_element(ranked.begin(), ranked.begin() + pool_size,  ranked.begin() + pop_size,
                         [](const IdxFit &a, const IdxFit &b) { return a.fit < b.fit; });
    for (int i = 0; i < pool_size; i++)
        mating_pool[i] = ranked[i].idx;
}

static void crossover(uint8_t *c1, uint8_t *c2, const uint8_t *p1, const uint8_t *p2,
                      int n, double c_rate)
{
    if (RNG::rand_double() < c_rate) {
        int pt = 1 + RNG::rand_int(n - 1);
        std::memcpy(c1,      p1,      pt       * sizeof(uint8_t));
        std::memcpy(c1 + pt, p2 + pt, (n - pt) * sizeof(uint8_t));
        std::memcpy(c2,      p2,      pt       * sizeof(uint8_t));
        std::memcpy(c2 + pt, p1 + pt, (n - pt) * sizeof(uint8_t));
    } else {
        std::memcpy(c1, p1, n * sizeof(uint8_t));
        std::memcpy(c2, p2, n * sizeof(uint8_t));
    }
}

// Geometric-skip mutation
static void mutate(uint8_t *c, int n, uint8_t m, double inv_log_keep)
{
    for (int j = -1;;) {
        double u = RNG::rand_double();
        if (u <= 0.0) return;
        j += 1 + static_cast<int>(std::log(u) * inv_log_keep);
        if (j >= n) return;
        c[j] = static_cast<uint8_t>(RNG::rand_int(m));
    }
}

// Sparse convergence curve: only the generations at which the running best
// changed are stored (gens[i] -> values[i]).
struct ConvergenceCurve {
    std::vector<int> gens;
    std::vector<int> values;

    void record_change(int gen, int value)
    {
        if (!values.empty() && value >= values.back()) return;
        gens.push_back(gen);
        values.push_back(value);
    }
};

struct Record {
    int best_fitness = INT_MAX;
    int unique_solutions = 0;
    std::vector<uint8_t> solution;
    ConvergenceCurve curve;

    void from_json(const char *path)
    {
        std::ifstream f(path);
        if (!f) return;
        auto j = nlohmann::json::parse(f, nullptr, false);
        if (j.is_discarded()) return;

        best_fitness     = j.value("best_fitness", INT_MAX);
        unique_solutions = std::max(0, j.value("unique_solutions", 0));
        if (j.contains("solution"))
            for (int v : j["solution"]) solution.push_back(static_cast<uint8_t>(v));
        if (j.contains("change_gens"))
            curve.gens = j["change_gens"].get<std::vector<int>>();
        if (j.contains("change_values"))
            curve.values = j["change_values"].get<std::vector<int>>();
    }

    void to_json(const char *path) const
    {
        std::ofstream f(path);
        if (!f) { std::fprintf(stderr, "Error: could not write %s\n", path); return; }
        nlohmann::json j = {
            {"best_fitness",    best_fitness},
            {"unique_solutions",unique_solutions},
            {"solution",        std::vector<int>(solution.begin(), solution.end())},
            {"change_gens",     curve.gens},
            {"change_values",   curve.values},
        };
        f << j.dump(2) << '\n';
    }
};

// Lock, read disk, keep best, merge, write; the lock spans read+decide+write
// so concurrent processes can't clobber a better value. Returns true if written.
static bool commit_if_best(const Record &mine, const char *path)
{
    int lock_fd = open(path, O_RDWR | O_CREAT, 0644);
    if (lock_fd == -1) return false;
    if (flock(lock_fd, LOCK_EX) != 0) {
        close(lock_fd);
        return false;
    }

    Record disk;
    disk.from_json(path);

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
        if (!mine.curve.gens.empty() &&
            (disk.curve.gens.empty() ||
             mine.curve.gens.back() < disk.curve.gens.back())) {
            disk.curve = mine.curve;
            changed = true;
        }
    }

    if (changed) disk.to_json(path);
    
    flock(lock_fd, LOCK_UN);
    close(lock_fd);
    return changed;
}

struct GAResult {
    Record record;
    double elapsed_sec = 0.0;
    int restarts_done = 0;
};

static GAResult run_ga(const std::vector<int> &times, const GAParams &p)
{
    int n = times.size();
    uint8_t m = p.servers;

    GAResult out;
    SolHashSet sol_counter(n);
    using clock = std::chrono::steady_clock;
    const auto start_time = clock::now();
    const auto deadline = start_time +
        std::chrono::duration<double>(p.time_limit * 60.0);

    const double mutation_rate = 1.0 / n;
    const double inv_log_keep = 1.0 / std::log(1.0 - mutation_rate);

    Population pop(p.pop_size, n, times.data(), m, p.seeds);
    Population off(p.pop_size, n, times.data(), m, p.seeds);
    std::vector<int> pool(p.pool_size);

    int g_idx = 0;
    int restarts_done = 0;

    for (int r = 0; ; r++) {
        if (p.restarts > 0 && r >= p.restarts) break;
        if (clock::now() >= deadline) break;

        if (p.elitism) {
            const uint8_t *best = sol_counter.solution();
            if (best) pop.inject(best, sol_counter.best_fitness());
        }
        pop.initialize();

        for (int i = 0, sz = pop.size(); i < sz; i++)
            sol_counter.offer(pop.individual(i), pop.fitness(i));
        out.record.curve.record_change(g_idx, sol_counter.best_fitness());
        g_idx++;

        bool time_expired = false;
        for (int gen = 0; gen < p.gens - 1; gen++) {

            if (clock::now() >= deadline) {
                time_expired = true;
                break;
            }

            select(pop, pool);

            int oc = 0;
            while (oc < p.pop_size) {
                int pi1 = pool[RNG::rand_int(p.pool_size)];
                int pi2 = pool[RNG::rand_int(p.pool_size)];
                while (pi2 == pi1) pi2 = pool[RNG::rand_int(p.pool_size)];

                uint8_t *p1 = pop.individual(pi1);
                uint8_t *p2 = pop.individual(pi2);
                uint8_t *c1 = off.individual(oc);
                uint8_t *c2 = off.individual(oc + 1);

                crossover(c1, c2, p1, p2, n, p.c_rate);

                mutate(c1, n, m, inv_log_keep);
                mutate(c2, n, m, inv_log_keep);

                int f1 = evaluate(c1, times.data(), n);
                int f2 = evaluate(c2, times.data(), n);
                off.fitness(oc) = f1;
                off.fitness(oc + 1) = f2;
                sol_counter.offer(c1, f1);
                sol_counter.offer(c2, f2);
                oc += 2;
            }

            std::swap(pop, off);

            out.record.curve.record_change(g_idx, sol_counter.best_fitness());
            g_idx++;
        }

        restarts_done++;
        if (time_expired) break;
    }

    auto end_time = clock::now();
    out.elapsed_sec = std::chrono::duration<double>(end_time - start_time).count();
    out.restarts_done = restarts_done;
    out.record.best_fitness = sol_counter.best_fitness();
    out.record.unique_solutions = sol_counter.count();
    const uint8_t *sol = sol_counter.solution();
    if (sol) out.record.solution.assign(sol, sol + n);
    return out;
}

// read input file: whitespace-separated positive integers. Rejects the entire
// file and returns no values if any token is not a valid positive integer.
static int read_jobs(const char *filename, std::vector<int> &out)
{
    std::ifstream f(filename);
    if (!f) { std::fprintf(stderr, "error: could not open %s\n", filename); return -1; }

    int val;
    while (f >> val) {
        if (val <= 0) {
            std::fprintf(stderr, "error: %s: job times must be positive integers (got '%d')\n", filename, val);
            out.clear();
            return -1;
        }
        out.push_back(val);
    }

    // A failed extraction that did not reach EOF means a malformed (non-integer) token;
    // recover it from the stream so it can be named in the error.
    if (!f.eof()) {
        f.clear();
        std::string bad;
        f >> bad;
        std::fprintf(stderr, "error: %s: invalid (non-integer) value '%s'\n", filename, bad.c_str());
        out.clear();
        return -1;
    }

    if (out.empty()) {
        std::fprintf(stderr, "error: %s: no job times found\n", filename);
        return -1;
    }

    return 0;
}

static int parse_args(int argc, char **argv, GAParams &p, std::string &input_file)
{
    int mating_pool_pct = 20;
    int cross_pct = 90;
    int seed_pct = 0;
    input_file = "jobs0.txt";

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-f") == 0 && i + 1 < argc)
            input_file = argv[++i];
        else if (std::strcmp(argv[i], "-p") == 0 && i + 1 < argc)
            p.pop_size = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc)
            mating_pool_pct = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-g") == 0 && i + 1 < argc)
            p.gens = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-c") == 0 && i + 1 < argc)
            cross_pct = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-r") == 0 && i + 1 < argc)
            p.restarts = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-s") == 0 && i + 1 < argc)
            p.servers = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc)
            p.time_limit = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-k") == 0 && i + 1 < argc)
            seed_pct = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-e") == 0)
            p.elitism = true;
    }

    if (p.servers < 2 || p.servers > MAX_SERVERS_CAP) {
        std::fprintf(stderr, "Error: parameter 'number of servers' must be between 2 and %d\n", MAX_SERVERS_CAP);
        return -1;
    }
    if (p.pop_size < 2) {
        std::fprintf(stderr, "Error: parameter 'population size' must be >= 2\n");
        return -1;
    }
    if (p.pop_size % 2 != 0) {
        std::fprintf(stderr, "Error: parameter 'population size' must be even\n");
        return -1;
    }
    if (mating_pool_pct < 1 || mating_pool_pct > 100) {
        std::fprintf(stderr, "Error: parameter 'mating pool percentage' must be between 1 and 100\n");
        return -1;
    }
    if (p.gens < 1) {
        std::fprintf(stderr, "Error: parameter 'number of generations'  must be >= 1\n");
        return -1;
    }
    if (cross_pct < 0 || cross_pct > 100) {
        std::fprintf(stderr, "Error: parameter 'crossover percentage' must be between 0 and 100\n");
        return -1;
    }
    if (p.restarts < 0) {
        std::fprintf(stderr, "Error: parameter 'number of restarts' must be >= 0\n");
        return -1;
    }
    if (p.time_limit < 1) {
        std::fprintf(stderr, "Error: parameter 'time limit' must be >= 1\n");
        return -1;
    }
    if (seed_pct < 0 || seed_pct > 100) {
        std::fprintf(stderr, "Error: parameter 'seed percentage' must be between 0 and 100\n");
        return -1;
    }

    p.c_rate    = cross_pct / 100.0;
    p.pool_size = std::max(2, p.pop_size * mating_pool_pct / 100);
    p.seeds  = (seed_pct > 0) ? std::max(1, p.pop_size * seed_pct / 100) : 0;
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

/*
    flag  name                         type  min  max  default
    ----  --------------------------   ----  ---  ---  ---------
    -f    Input file                   path    -    -  jobs0.txt
    -s    Number of servers            int     2   16  2
    -p    Population size (even)       int     2    -  10000
    -m    Mating pool % of population  int     1  100  20
    -g    Generations per restart      int     1    -  5000
    -c    Crossover rate %             int     0  100  90
    -r    Max restarts (0=unlimited)   int     0    -  0
    -t    Time limit (minutes)         int     1    -  720
    -k    Seed pool % of population    int     0  100  0
    -e    Elitism                      -       -    -  off
*/
int main(int argc, char **argv)
{
    GAParams params;
    std::string input_file;
    if (parse_args(argc, argv, params, input_file) != 0) return 1;

    std::vector<int> times;
    if (read_jobs(input_file.c_str(), times) != 0) return 1;
    uint8_t m = params.servers;

    std::string results_dir = "results_" + input_basename(input_file);
    std::string runs_dir    = "runs_"    + input_basename(input_file);

    std::string restarts_str = (params.restarts > 0)
        ? std::to_string(params.restarts)
        : "unlimited";

    char json_path[512];
    mkdir(results_dir.c_str(), 0755);
    std::snprintf(json_path, sizeof(json_path), "%s/m%d.json",
                  results_dir.c_str(), m);

    mkdir(runs_dir.c_str(), 0755);
    char ts[32];
    std::time_t now = std::time(nullptr);
    std::snprintf(ts, sizeof(ts), "%lld", static_cast<long long>(now));
    char log_path[512];
    char output_path[512];
    std::snprintf(log_path,    sizeof(log_path),    "%s/m%d_%s_%d.log",
                  runs_dir.c_str(), m, ts, getpid());
    std::snprintf(output_path, sizeof(output_path), "%s/m%d_%s_%d.json",
                  runs_dir.c_str(), m, ts, getpid());

    std::printf("%s\n", log_path);

    std::FILE *log_f = std::fopen(log_path, "w");
    if (!log_f) {
        std::fprintf(stderr, "Error: could not open log file %s\n", log_path);
        return 1;
    }

    std::fprintf(log_f, "Config: FILE=%s POP=%d POOL=%d GEN=%d"
                 " RESTARTS=%s CROSS=%.0f%% SEEDS=%d SERVERS=%d"
                 " TIME=%dmin MODE=%s\n",
                 input_file.c_str(),
                 params.pop_size, params.pool_size, params.gens,
                 restarts_str.c_str(),
                 params.c_rate * 100.0,
                 params.seeds,
                 m, params.time_limit,
                 params.elitism ? "elitism" : "standard");

    GAResult run = run_ga(times, params);
    const Record &rec = run.record;
    rec.to_json(output_path);
    bool is_best = commit_if_best(rec, json_path);

    std::fprintf(log_f, "Elapsed: %.1fs  Restarts completed: %d\n",
                 run.elapsed_sec, run.restarts_done);
    std::fprintf(log_f, "Output written: %s\n", output_path);
    if (is_best) std::fprintf(log_f, "NEW BEST\n");
    std::fclose(log_f);

    return 0;
}
