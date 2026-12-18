// ============================================================================
// Fase 3 Benchmark Suite: Graft (AutoLayout + Fusion + L2 Tiling + AVX2)
// vs C++17 escrito a mano (Serie y OpenMP 8 hilos)
// Grafos realistas: Malla 2D, Aleatorio Disperso, Small-World (3 tamaños c/u)
// + Bonus Densos para validar auto-selección BitMatrix + AVX2.
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../runtime/graft_rt.hpp"
#include "graph_gen.hpp"
#include "ref_cpp.hpp"

// Kernels generados por graftc 0.3
#include "bfs_p3_gen.hpp"
#include "pr_fused_gen.hpp"
#include "pr_tiled_gen.hpp"

using Clock = std::chrono::steady_clock;

template <typename Fn>
static double bench_median_ms(Fn&& fn, int warmup, int runs) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

enum class TopoKind { Grid2D, Random, SmallWorld, Dense };

struct BenchCase {
    const char* name;
    TopoKind kind;
    uint32_t param;     // side para Grid2D, N para resto
    uint32_t avg_deg;   // o density_pct para Dense
    uint64_t seed;
    int runs_bfs;
    int runs_pr;
};

static std::vector<graft::Edge> make_edges(const BenchCase& c, bool directed, uint32_t& out_n) {
    switch (c.kind) {
        case TopoKind::Grid2D:
            out_n = c.param * c.param;
            return bench::gen_grid2d_edges(c.param, directed);
        case TopoKind::Random:
            out_n = c.param;
            return bench::gen_random_edges(c.param, c.avg_deg, directed, c.seed + (directed ? 1000 : 0));
        case TopoKind::SmallWorld:
            out_n = c.param;
            return bench::gen_small_world_edges(c.param, c.avg_deg, directed, c.seed + (directed ? 1000 : 0));
        case TopoKind::Dense:
            out_n = c.param;
            return bench::gen_dense_edges(c.param, c.avg_deg, directed, c.seed + (directed ? 1000 : 0));
    }
    out_n = 0;
    return {};
}

int main() {
    std::printf("=== Fase 3 Benchmark: Graft vs C++17 (OpenMP threads=%d, AVX2=", graft::max_threads());
#if defined(__AVX2__)
    std::printf("ON)\n");
#else
    std::printf("OFF)\n");
#endif

    const BenchCase cases[] = {
        // Malla 2D (3 tamaños)
        {"Grid-128",   TopoKind::Grid2D,     128,    4, 11, 40, 20},
        {"Grid-320",   TopoKind::Grid2D,     320,    4, 12, 15, 10},
        {"Grid-700",   TopoKind::Grid2D,     700,    4, 13,  7,  5},
        // Aleatorio disperso (3 tamaños)
        {"Rand-20K",   TopoKind::Random,   20000,   16, 21, 30, 15},
        {"Rand-100K",  TopoKind::Random,  100000,   16, 22, 15,  9},
        {"Rand-500K",  TopoKind::Random,  500000,   16, 23,  7,  5},
        // Small-World con hubs (3 tamaños)
        {"SW-20K",     TopoKind::SmallWorld, 20000, 16, 31, 30, 15},
        {"SW-100K",    TopoKind::SmallWorld,100000, 16, 32, 15,  9},
        {"SW-500K",    TopoKind::SmallWorld,500000, 16, 33,  7,  5},
        // Grafos densos (auto-selección BitMatrix + AVX2)
        {"Dense-1K",   TopoKind::Dense,     1024,   25, 41, 40, 15},
        {"Dense-2K",   TopoKind::Dense,     2048,   25, 42, 20,  9},
    };

    std::printf("\n[BFS Fase 3] (mediana en milisegundos, menor es mejor)\n");
    std::printf("%-10s %8s %9s %-9s %16s | %9s %9s %9s | %9s | %10s\n",
                "Grafo", "|V|", "|E_dir|", "Layout", "TopoHash",
                "Graft(ms)", "C++Ser", "C++OMP", "vs BestC++", "sum_d");
    std::printf("----------------------------------------------------------------------------------------------------------------\n");

    for (const auto& c : cases) {
        uint32_t n = 0;
        auto edges = make_edges(c, false, n);
        uint64_t thash = bench::edges_checksum(edges);

        graft::OwnedGraph og;
        graft::OwnedGraph::build(og, n, edges.data(), edges.size(), false, true);
        graft::Graph g = og.view();
        const char* lay = (g.layout_kind == graft::LayoutKind::DenseBitMatrix) ? "BitMatrix" : "CSR/CSC";

        graft::Arena arena(BFS_arena_bytes(n));
        std::vector<int32_t> dist_g(n), dist_s(n), dist_o(n);
        std::vector<uint32_t> q; q.reserve(n);
        std::vector<uint32_t> f1; f1.reserve(n);
        std::vector<uint32_t> f2; f2.reserve(n);

        // Verificación exacta
        BFS_into(g, 0, dist_g.data(), arena);
        ref_cpp::bfs_serial(g, 0, dist_s, q);
        ref_cpp::bfs_omp_topdown(g, 0, dist_o, f1, f2);

        int64_t sum_d = 0;
        for (uint32_t v = 0; v < n; ++v) {
            if (dist_g[v] != dist_s[v] || dist_o[v] != dist_s[v]) {
                std::fprintf(stderr, "ERROR BFS en %s v=%u: graft=%d ser=%d omp=%d\n",
                             c.name, v, dist_g[v], dist_s[v], dist_o[v]);
                return 1;
            }
            if (dist_g[v] >= 0) sum_d += dist_g[v];
        }

        double t_ser   = bench_median_ms([&]() { ref_cpp::bfs_serial(g, 0, dist_s, q); }, 2, c.runs_bfs);
        double t_graft = bench_median_ms([&]() { BFS_into(g, 0, dist_g.data(), arena); }, 2, c.runs_bfs);
        double t_omp   = bench_median_ms([&]() { ref_cpp::bfs_omp_topdown(g, 0, dist_o, f1, f2); }, 2, c.runs_bfs);
        double best_cpp = std::min(t_ser, t_omp);

        std::printf("%-10s %8u %9u %-9s %016llx | %9.3f %9.3f %9.3f | %8.2fx | %10lld\n",
                    c.name, n, g.num_edges, lay, static_cast<unsigned long long>(thash),
                    t_graft, t_ser, t_omp, best_cpp / t_graft, static_cast<long long>(sum_d));
    }

    std::printf("\n[PageRank Fase 3: 25 iters, d=0.85, eps=1e-6] (mediana en milisegundos, menor es mejor)\n");
    std::printf("%-10s %8s %9s %16s | %9s %9s %9s %9s | %9s %8s\n",
                "Grafo", "|V|", "|E_dir|", "TopoHash",
                "GraftFus", "GraftTile", "C++Ser", "C++OMP",
                "Fus/BestC", "TileBld");
    std::printf("----------------------------------------------------------------------------------------------------------------\n");

    for (const auto& c : cases) {
        if (c.kind == TopoKind::Dense) continue; // PageRank sobre las 9 topologías realistas (3x3)

        uint32_t n = 0;
        auto edges = make_edges(c, true, n);
        uint64_t thash = bench::edges_checksum(edges);

        graft::OwnedGraph og;
        graft::OwnedGraph::build(og, n, edges.data(), edges.size(), true, false);

        auto tb0 = Clock::now();
        og.build_segmented_csc(256);
        auto tb1 = Clock::now();
        double tile_build_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

        graft::Graph g = og.view();

        graft::Arena arena_fus(PageRank_arena_bytes(n));
        graft::Arena arena_til(tiled::PageRank_arena_bytes(n));
        std::vector<float> pr_fus(n), pr_til(n), pr_ser(n), pr_omp(n);
        std::vector<float> next_v(n), contrib_v(n), inv_v(n);

        const float damping = 0.85f;
        const int32_t max_iters = 25;
        const float eps = 1e-6f;

        PageRank_into(g, damping, max_iters, eps, pr_fus.data(), arena_fus);
        tiled::PageRank_into(g, damping, max_iters, eps, pr_til.data(), arena_til);
        ref_cpp::pagerank_serial(g, damping, max_iters, eps, pr_ser, next_v, contrib_v, inv_v);
        ref_cpp::pagerank_omp(g, damping, max_iters, eps, pr_omp, next_v, contrib_v, inv_v);

        double max_err_f = 0.0, max_err_t = 0.0, sum_r = 0.0;
        for (uint32_t v = 0; v < n; ++v) {
            max_err_f = std::max(max_err_f, std::fabs(double(pr_fus[v]) - double(pr_ser[v])));
            max_err_t = std::max(max_err_t, std::fabs(double(pr_til[v]) - double(pr_ser[v])));
            sum_r += pr_fus[v];
        }
        if (max_err_f > 1e-4 || max_err_t > 1e-4) {
            std::fprintf(stderr, "ERROR PageRank en %s: err_fus=%g err_til=%g\n",
                         c.name, max_err_f, max_err_t);
            return 1;
        }

        double t_ser = bench_median_ms([&]() {
            ref_cpp::pagerank_serial(g, damping, max_iters, eps, pr_ser, next_v, contrib_v, inv_v);
        }, 1, c.runs_pr);
        double t_fus = bench_median_ms([&]() {
            PageRank_into(g, damping, max_iters, eps, pr_fus.data(), arena_fus);
        }, 2, c.runs_pr);
        double t_til = bench_median_ms([&]() {
            tiled::PageRank_into(g, damping, max_iters, eps, pr_til.data(), arena_til);
        }, 2, c.runs_pr);
        double t_omp = bench_median_ms([&]() {
            ref_cpp::pagerank_omp(g, damping, max_iters, eps, pr_omp, next_v, contrib_v, inv_v);
        }, 2, c.runs_pr);

        double best_cpp = std::min(t_ser, t_omp);
        double best_graft = std::min(t_fus, t_til);
        (void)best_graft;

        std::printf("%-10s %8u %9u %016llx | %9.3f %9.3f %9.3f %9.3f | %8.2fx %7.2fms (sum=%.4f)\n",
                    c.name, n, g.num_edges, static_cast<unsigned long long>(thash),
                    t_fus, t_til, t_ser, t_omp, best_cpp / t_fus, tile_build_ms, sum_r);
    }

    return 0;
}
