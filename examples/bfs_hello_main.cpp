#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "bfs_hello.hpp"

int main() {
    // Grafo no dirigido pequeño de 8 vértices (incluye nodo desconectado 7):
    //   0 -- 1 -- 3 -- 5
    //   |    |         |
    //   2 -- 4 ------- 6     (7 aislado)
    // Distancias esperadas desde 0:
    //   0:0, 1:1, 2:1, 3:2, 4:2, 5:3, 6:3, 7:-1
    const std::vector<std::pair<uint32_t, uint32_t>> undirected_edges = {
        {0, 1}, {0, 2},
        {1, 3}, {1, 4},
        {2, 4},
        {3, 5},
        {4, 6},
        {5, 6},
    };

    const uint32_t n = 8;
    std::vector<uint32_t> deg(n, 0);
    for (auto [u, v] : undirected_edges) {
        deg[u]++;
        deg[v]++;
    }

    std::vector<uint32_t> row_ptr(n + 1, 0);
    for (uint32_t i = 0; i < n; ++i) {
        row_ptr[i + 1] = row_ptr[i] + deg[i];
    }

    std::vector<uint32_t> col_idx(row_ptr[n]);
    std::vector<uint32_t> cursor = row_ptr;
    for (auto [u, v] : undirected_edges) {
        col_idx[cursor[u]++] = v;
        col_idx[cursor[v]++] = u;
    }

    graft::CSRGraph g;
    g.num_vertices = n;
    g.num_edges = row_ptr[n];
    g.row_ptr = row_ptr.data();
    g.col_idx = col_idx.data();

    std::vector<int32_t> dist = BFS(g, 0);
    const std::vector<int32_t> expected = {0, 1, 1, 2, 2, 3, 3, -1};

    std::printf("Graft BFS Hello World (|V|=%u, |E_dir|=%u, src=0):\n", g.num_vertices, g.num_edges);
    for (uint32_t v = 0; v < n; ++v) {
        std::printf("  dist[%u] = %d (esperado %d)\n", v, dist[v], expected[v]);
        assert(dist[v] == expected[v]);
    }
    std::printf("VERIFICACION OK: todas las distancias coinciden exactamente.\n");
    return 0;
}
