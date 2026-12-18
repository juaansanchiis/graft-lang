// Harness de benchmarks Fase 2: Graft (generado por graftc) vs C++17 (serie y OpenMP)
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../runtime/graft_rt.hpp"
#include "graph_gen.hpp"
#include "ref_cpp.hpp"

// Headers generados por `graftc emit-cpp`
#include "bfs_gen.hpp"
#include "pagerank_gen.hpp"

using Clock = std::chrono::steady_clock;

template <typename Fn>
static double bench_median_us(Fn&& fn, int warmup, int runs) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        samples.push_back(us);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct CaseSpec {
    const char* name;
    uint32_t n;
    uint32_t avg_deg;
    bool small_world;
    uint64_t seed;
    int runs_bfs;
    int runs_pr;
};

int main() {
    std::printf("=== Fase 2 Benchmark: Graft vs C++17 (OpenMP threads=%d) ===\n", graft::max_threads());

    const CaseSpec cases[] = {
        {"Rand-100",      100,   16, false, 101, 500, 200},
        {"Rand-1K",      1000,   16, false, 202, 200, 100},
        {"Rand-10K",    10000,   16, false, 303,  80,  40},
        {"SW-1K",        1000,   16, true,  404, 200, 100},
        {"SW-10K",      10000,   16, true,  505,  80,  40},
    };

    std::printf("\n[BFS] (mediana en microsegundos, menor es mejor)\n");
    std::printf("%-10s %8s %8s %16s | %10s %10s %10s | %9s %9s\n",
                "Grafo", "|V|", "|E_dir|", "TopoHash",
                "Graft(us)", "C++Ser(us)", "C++OMP(us)",
                "vs C++Ser", "vs C++OMP");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    for (const auto& c : cases) {
        auto edges = c.small_world
            ? bench::gen_small_world_edges(c.n, c.avg_deg, false, c.seed)
            : bench::gen_random_edges(c.n, c.avg_deg, false, c.seed);
        uint64_t thash = bench::edges_checksum(edges);

        graft::OwnedGraph og;
        graft::OwnedGraph::build(og, c.n, edges.data(), edges.size(), false);
        graft::Graph g = og.view();

        // Buffers pre-reservados
        graft::Arena arena(BFS_arena_bytes(c.n));
        std::vector<int32_t> dist_graft(c.n);
        std::vector<int32_t> dist_cpp_ser(c.n);
        std::vector<int32_t> dist_cpp_omp(c.n);
        std::vector<uint32_t> q; q.reserve(c.n);
        std::vector<uint32_t> f1; f1.reserve(c.n);
        std::vector<uint32_t> f2; f2.reserve(c.n);

        // Verificación exacta de resultados
        BFS_into(g, 0, dist_graft.data(), arena);
        ref_cpp::bfs_serial(g, 0, dist_cpp_ser, q);
        ref_cpp::bfs_omp_topdown(g, 0, dist_cpp_omp, f1, f2);

        int64_t sum_d = 0;
        for (uint32_t v = 0; v < c.n; ++v) {
            if (dist_graft[v] != dist_cpp_ser[v] || dist_cpp_omp[v] != dist_cpp_ser[v]) {
                std::fprintf(stderr, "ERROR BFS en %s vértice %u: graft=%d ser=%d omp=%d\n",
                             c.name, v, dist_graft[v], dist_cpp_ser[v], dist_cpp_omp[v]);
                return 1;
            }
            if (dist_graft[v] >= 0) sum_d += dist_graft[v];
        }

        double t_ser   = bench_median_us([&]() { ref_cpp::bfs_serial(g, 0, dist_cpp_ser, q); }, 10, c.runs_bfs);
        double t_graft = bench_median_us([&]() { BFS_into(g, 0, dist_graft.data(), arena); }, 10, c.runs_bfs);
        double t_omp   = bench_median_us([&]() { ref_cpp::bfs_omp_topdown(g, 0, dist_cpp_omp, f1, f2); }, 10, c.runs_bfs);

        std::printf("%-10s %8u %8u %016llx | %10.2f %10.2f %10.2f | %8.2fx %8.2fx  (sum_d=%lld)\n",
                    c.name, g.num_vertices, g.num_edges, static_cast<unsigned long long>(thash),
                    t_graft, t_ser, t_omp, t_ser / t_graft, t_omp / t_graft,
                    static_cast<long long>(sum_d));
    }

    std::printf("\n[PageRank: 25 iters, d=0.85, eps=1e-6] (mediana en microsegundos, menor es mejor)\n");
    std::printf("%-10s %8s %8s %16s | %10s %10s %10s | %9s %9s\n",
                "Grafo", "|V|", "|E_dir|", "TopoHash",
                "Graft(us)", "C++Ser(us)", "C++OMP(us)",
                "vs C++Ser", "vs C++OMP");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    for (const auto& c : cases) {
        auto edges = c.small_world
            ? bench::gen_small_world_edges(c.n, c.avg_deg, true, c.seed + 1000)
            : bench::gen_random_edges(c.n, c.avg_deg, true, c.seed + 1000);
        uint64_t thash = bench::edges_checksum(edges);

        graft::OwnedGraph og;
        graft::OwnedGraph::build(og, c.n, edges.data(), edges.size(), true);
        graft::Graph g = og.view();

        graft::Arena arena(PageRank_arena_bytes(c.n));
        std::vector<float> pr_graft(c.n);
        std::vector<float> pr_ser(c.n), next_v(c.n), contrib_v(c.n), inv_v(c.n);
        std::vector<float> pr_omp(c.n);

        const float damping = 0.85f;
        const int32_t max_iters = 25;
        const float eps = 1e-6f;

        PageRank_into(g, damping, max_iters, eps, pr_graft.data(), arena);
        ref_cpp::pagerank_serial(g, damping, max_iters, eps, pr_ser, next_v, contrib_v, inv_v);
        ref_cpp::pagerank_omp(g, damping, max_iters, eps, pr_omp, next_v, contrib_v, inv_v);

        double max_err_ser = 0.0, max_err_omp = 0.0, sum_r = 0.0;
        for (uint32_t v = 0; v < c.n; ++v) {
            max_err_ser = std::max(max_err_ser, std::fabs(static_cast<double>(pr_graft[v]) - static_cast<double>(pr_ser[v])));
            max_err_omp = std::max(max_err_omp, std::fabs(static_cast<double>(pr_omp[v]) - static_cast<double>(pr_ser[v])));
            sum_r += pr_graft[v];
        }
        if (max_err_ser > 1e-4 || max_err_omp > 1e-4) {
            std::fprintf(stderr, "ERROR PageRank en %s: max_err_ser=%g max_err_omp=%g\n",
                         c.name, max_err_ser, max_err_omp);
            return 1;
        }

        double t_ser = bench_median_us([&]() {
            ref_cpp::pagerank_serial(g, damping, max_iters, eps, pr_ser, next_v, contrib_v, inv_v);
        }, 5, c.runs_pr);
        double t_graft = bench_median_us([&]() {
            PageRank_into(g, damping, max_iters, eps, pr_graft.data(), arena);
        }, 5, c.runs_pr);
        double t_omp = bench_median_us([&]() {
            ref_cpp::pagerank_omp(g, damping, max_iters, eps, pr_omp, next_v, contrib_v, inv_v);
        }, 5, c.runs_pr);

        std::printf("%-10s %8u %8u %016llx | %10.2f %10.2f %10.2f | %8.2fx %8.2fx  (sum_r=%.5f)\n",
                    c.name, g.num_vertices, g.num_edges, static_cast<unsigned long long>(thash),
                    t_graft, t_ser, t_omp, t_ser / t_graft, t_omp / t_graft, sum_r);
    }

    return 0;
}
