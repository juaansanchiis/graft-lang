#pragma once
// Generadores deterministas de grafos (SplitMix64) idénticos en C++17 y Rust 2021.
// Garantiza exactamente la misma topología bit a bit en todos los benchmarks.

#include <cstdint>
#include <vector>
#include "../runtime/graft_rt.hpp"

namespace bench {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    inline uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    inline uint32_t next_u32(uint32_t bound) {
        return static_cast<uint32_t>(next() % bound);
    }
};

// Grafo aleatorio disperso (Erdos-Renyi-like) con grado medio `avg_deg`
inline std::vector<graft::Edge> gen_random_edges(uint32_t n, uint32_t avg_deg, bool directed, uint64_t seed) {
    SplitMix64 rng(seed);
    const size_t target_m = directed ? (static_cast<size_t>(n) * avg_deg)
                                     : (static_cast<size_t>(n) * avg_deg) / 2;
    std::vector<graft::Edge> edges;
    edges.reserve(target_m);
    // Anillo base para garantizar conectividad principal desde vértice 0
    for (uint32_t i = 0; i < n; ++i) {
        edges.push_back({i, (i + 1) % n});
    }
    while (edges.size() < target_m) {
        uint32_t u = rng.next_u32(n);
        uint32_t v = rng.next_u32(n);
        if (u != v) {
            edges.push_back({u, v});
        }
    }
    return edges;
}

// Grafo Small-World con hubs (anillo local + atajos con sesgo cuadrático hacia hubs)
inline std::vector<graft::Edge> gen_small_world_edges(uint32_t n, uint32_t avg_deg, bool directed, uint64_t seed) {
    SplitMix64 rng(seed);
    const size_t target_m = directed ? (static_cast<size_t>(n) * avg_deg)
                                     : (static_cast<size_t>(n) * avg_deg) / 2;
    std::vector<graft::Edge> edges;
    edges.reserve(target_m);
    // Anillo local k=2
    for (uint32_t i = 0; i < n; ++i) {
        edges.push_back({i, (i + 1) % n});
        if (n > 2) edges.push_back({i, (i + 2) % n});
    }
    // Atajos con distribución sesgada tipo power-law (min de dos uniformes -> concentra hubs en índices bajos)
    while (edges.size() < target_m) {
        uint32_t u = rng.next_u32(n);
        uint32_t a = rng.next_u32(n);
        uint32_t b = rng.next_u32(n);
        uint32_t v = (a < b) ? a : b;
        if ((rng.next() & 3ull) == 0) {
            uint32_t c = rng.next_u32(n);
            if (c < v) v = c;
        }
        if (u != v) {
            edges.push_back({u, v});
        }
    }
    return edges;
}

// Malla 2D (side x side, 4-conectada). Para grafos dirigidos emite ambos sentidos (u->v y v->u).
inline std::vector<graft::Edge> gen_grid2d_edges(uint32_t side, bool directed) {
    std::vector<graft::Edge> edges;
    const size_t approx = static_cast<size_t>(side) * side * (directed ? 4 : 2);
    edges.reserve(approx);
    for (uint32_t r = 0; r < side; ++r) {
        for (uint32_t c = 0; c < side; ++c) {
            uint32_t u = r * side + c;
            if (c + 1 < side) {
                uint32_t v = u + 1;
                edges.push_back({u, v});
                if (directed) edges.push_back({v, u});
            }
            if (r + 1 < side) {
                uint32_t v = u + side;
                edges.push_back({u, v});
                if (directed) edges.push_back({v, u});
            }
        }
    }
    return edges;
}

// Grafo denso aleatorio con probabilidad ~density_pct% (para validar auto-selección BitMatrix+AVX2)
inline std::vector<graft::Edge> gen_dense_edges(uint32_t n, uint32_t density_pct, bool directed, uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<graft::Edge> edges;
    edges.reserve((static_cast<size_t>(n) * n * density_pct) / (directed ? 100 : 200) + n);
    for (uint32_t i = 0; i < n; ++i) {
        edges.push_back({i, (i + 1) % n});
    }
    for (uint32_t u = 0; u < n; ++u) {
        uint32_t v_start = directed ? 0 : (u + 1);
        for (uint32_t v = v_start; v < n; ++v) {
            if (u == v || v == (u + 1) % n) continue;
            if ((rng.next() % 100ull) < density_pct) {
                edges.push_back({u, v});
            }
        }
    }
    return edges;
}

inline uint64_t edges_checksum(const std::vector<graft::Edge>& edges) {
    uint64_t h = 0;
    for (const auto& e : edges) {
        h ^= (static_cast<uint64_t>(e.u) * 0x9e3779b185ebca87ull) ^
             (static_cast<uint64_t>(e.v) * 0xc2b2ae3d27d4eb4full);
        h = (h << 13) | (h >> 51);
    }
    return h;
}

} // namespace bench
