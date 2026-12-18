#pragma once
// ============================================================================
// Implementaciones de referencia escritas a mano en C++17 (-O3 -march=native)
// Idiomáticas, limpias, sin allocaciones innecesarias (buffers pre-reservados).
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../runtime/graft_rt.hpp"

namespace ref_cpp {

// 1A. BFS de referencia C++17 (serie, cola plana pre-reservada sobre CSR)
inline void bfs_serial(
    const graft::Graph& g,
    uint32_t src,
    std::vector<int32_t>& dist,
    std::vector<uint32_t>& queue
) {
    const uint32_t n = g.num_vertices;
    dist.assign(n, -1);
    queue.clear();

    dist[src] = 0;
    queue.push_back(src);

    size_t head = 0;
    while (head < queue.size()) {
        const uint32_t u = queue[head++];
        const int32_t next_d = dist[u] + 1;
        const uint32_t start = g.out_row_ptr[u];
        const uint32_t end = g.out_row_ptr[u + 1];
        for (uint32_t e = start; e < end; ++e) {
            const uint32_t v = g.out_col_idx[e];
            if (dist[v] == -1) {
                dist[v] = next_d;
                queue.push_back(v);
            }
        }
    }
}

// 1B. BFS de referencia C++17 (OpenMP paralelo top-down clásico sobre CSR)
inline void bfs_omp_topdown(
    const graft::Graph& g,
    uint32_t src,
    std::vector<int32_t>& dist,
    std::vector<uint32_t>& frontier,
    std::vector<uint32_t>& next
) {
    const uint32_t n = g.num_vertices;
    dist.assign(n, -1);
    frontier.clear();
    next.clear();

    dist[src] = 0;
    frontier.push_back(src);
    int32_t level = 0;

    while (!frontier.empty()) {
        next.clear();
        const int64_t fsz = static_cast<int64_t>(frontier.size());
        if (fsz < 512) {
            for (int64_t i = 0; i < fsz; ++i) {
                uint32_t u = frontier[static_cast<size_t>(i)];
                for (uint32_t e = g.out_row_ptr[u]; e < g.out_row_ptr[u + 1]; ++e) {
                    uint32_t v = g.out_col_idx[e];
                    if (dist[v] == -1) {
                        dist[v] = level + 1;
                        next.push_back(v);
                    }
                }
            }
        } else {
            #pragma omp parallel
            {
                std::vector<uint32_t> local_next;
                local_next.reserve(256);
                #pragma omp for schedule(dynamic, 128) nowait
                for (int64_t i = 0; i < fsz; ++i) {
                    uint32_t u = frontier[static_cast<size_t>(i)];
                    for (uint32_t e = g.out_row_ptr[u]; e < g.out_row_ptr[u + 1]; ++e) {
                        uint32_t v = g.out_col_idx[e];
                        if (dist[v] == -1 && graft::cas_i32(&dist[v], -1, level + 1)) {
                            local_next.push_back(v);
                        }
                    }
                }
                #pragma omp critical
                {
                    next.insert(next.end(), local_next.begin(), local_next.end());
                }
            }
        }
        frontier.swap(next);
        level++;
    }
}

// 2A. PageRank de referencia C++17 (serie, pull sobre CSC)
inline void pagerank_serial(
    const graft::Graph& g,
    float damping,
    int32_t max_iters,
    float eps,
    std::vector<float>& rank,
    std::vector<float>& next,
    std::vector<float>& contrib,
    std::vector<float>& inv_deg
) {
    const uint32_t n = g.num_vertices;
    const float nf = static_cast<float>(n);
    rank.assign(n, 1.0f / nf);
    next.assign(n, 0.0f);
    contrib.assign(n, 0.0f);
    inv_deg.assign(n, 0.0f);

    for (uint32_t v = 0; v < n; ++v) {
        uint32_t d = g.out_degree(v);
        if (d > 0) inv_deg[v] = 1.0f / static_cast<float>(d);
    }

    const float base = (1.0f - damping) / nf;
    float diff = eps + 1.0f;

    for (int32_t iter = 0; iter < max_iters && diff > eps; ++iter) {
        float dangling = 0.0f;
        for (uint32_t v = 0; v < n; ++v) {
            contrib[v] = rank[v] * inv_deg[v];
            if (inv_deg[v] == 0.0f) dangling += rank[v];
        }

        for (uint32_t v = 0; v < n; ++v) {
            float acc = 0.0f;
            for (uint32_t e = g.in_row_ptr[v]; e < g.in_row_ptr[v + 1]; ++e) {
                acc += contrib[g.in_col_idx[e]];
            }
            next[v] = acc;
        }

        const float dangle_term = base + damping * (dangling / nf);
        diff = 0.0f;
        for (uint32_t v = 0; v < n; ++v) {
            float new_r = dangle_term + damping * next[v];
            diff += std::fabs(new_r - rank[v]);
            rank[v] = new_r;
        }
    }
}

// 2B. PageRank de referencia C++17 (OpenMP paralelo idiomático sobre CSC)
inline void pagerank_omp(
    const graft::Graph& g,
    float damping,
    int32_t max_iters,
    float eps,
    std::vector<float>& rank,
    std::vector<float>& next,
    std::vector<float>& contrib,
    std::vector<float>& inv_deg
) {
    const int64_t n = static_cast<int64_t>(g.num_vertices);
    const float nf = static_cast<float>(n);
    rank.assign(static_cast<size_t>(n), 1.0f / nf);
    next.assign(static_cast<size_t>(n), 0.0f);
    contrib.assign(static_cast<size_t>(n), 0.0f);
    inv_deg.assign(static_cast<size_t>(n), 0.0f);

    #pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < n; ++v) {
        uint32_t d = g.out_degree(static_cast<uint32_t>(v));
        if (d > 0) inv_deg[static_cast<size_t>(v)] = 1.0f / static_cast<float>(d);
    }

    const float base = (1.0f - damping) / nf;
    float diff = eps + 1.0f;

    for (int32_t iter = 0; iter < max_iters && diff > eps; ++iter) {
        float dangling = 0.0f;
        #pragma omp parallel for schedule(static) reduction(+:dangling)
        for (int64_t v = 0; v < n; ++v) {
            size_t idx = static_cast<size_t>(v);
            contrib[idx] = rank[idx] * inv_deg[idx];
            if (inv_deg[idx] == 0.0f) dangling += rank[idx];
        }

        #pragma omp parallel for schedule(dynamic, 256)
        for (int64_t v = 0; v < n; ++v) {
            float acc = 0.0f;
            const uint32_t es = g.in_row_ptr[v];
            const uint32_t ee = g.in_row_ptr[v + 1];
            for (uint32_t e = es; e < ee; ++e) {
                acc += contrib[g.in_col_idx[e]];
            }
            next[static_cast<size_t>(v)] = acc;
        }

        const float dangle_term = base + damping * (dangling / nf);
        diff = 0.0f;
        #pragma omp parallel for schedule(static) reduction(+:diff)
        for (int64_t v = 0; v < n; ++v) {
            size_t idx = static_cast<size_t>(v);
            float new_r = dangle_term + damping * next[idx];
            diff += std::fabs(new_r - rank[idx]);
            rank[idx] = new_r;
        }
    }
}

} // namespace ref_cpp
