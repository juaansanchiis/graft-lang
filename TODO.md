# Graft — Roadmap / Pendientes (v0.4-wip → v0.5+)

Lista de mejoras pendientes (el compilador ya es funcional y utilizable en v0.4-wip, pero sigue en desarrollo activo).

## Prioridad alta (próxima iteración)
- [ ] **Validación nativa en Linux x86-64:** ejecutar `scripts/bench_phase3.sh` con `g++`/`clang++ -O3 -march=native -fopenmp` y perfilar contadores hardware (`perf stat`: IPC, L3 miss rate, dTLB misses, GB/s).
- [ ] **Región paralela persistente alrededor de `while`:** eliminar el coste de entrada/salida repetida de `libomp` en grafos pequeños/medianos (`Grid-128`, `SW-20K`).
- [ ] **Fusión inter-iteración en PageRank (`double buffering`):** calcular `contrib_next` y `dangling_next` al final de `@spmv + @apply_diff` (1 pasada DRAM por iteración).
- [ ] **Primitivas combinatorias adicionales:** `struct` plano (POD sin métodos/herencia) y `heap` de capacidad fija en `Arena` para algoritmos con colas de prioridad (Dijkstra, Branch-and-Bound).

## Prioridad media (extensión del lenguaje y optimizador)
- [ ] **Grafos ponderados en el backend (`Graph<T>` / `DiGraph<T>`):** bajar `reduce(u, v, w)` y `min=` atómico para SSSP / Delta-Stepping y Prim sobre grafos dispersos.
- [ ] **Intersecciones AVX2 (`intersect_count`):** bajar intersección de vecindarios para Triangle Counting y búsqueda de cliques.
- [ ] **Auto-tuner guiado por caché L2/L3 reales:** leer tamaños de caché del host (`cpuid` / `sysfs`) y activar `SegmentedCSC` solo cuando `|V| * 4B > 0.75 * L3`, con lista dispersa de destinos por segmento.
- [ ] **Balanceo por aristas (*Merge-Path*):** sustituir `schedule(dynamic)` por particionado equilibrado por número de aristas en grafos *power-law*.
- [ ] **Soporte de *Huge Pages* (`MADV_HUGEPAGE`, 2 MB)** en `graft::Arena` y `OwnedGraph` bajo Linux.
- [ ] **Typechecker completo de expresiones** dentro de `graftc` (hoy parte de la validación de tipos escalares se delega al compilador C++17 destino).
- [ ] **Documentación de usuario y referencia de v0.4** (actualizar `docs/GRAMMAR.ebnf` con `arr<T>`, `mat<T>`, `simd_for`, `argmin`, `relax_min`, `u8`, `mut`).
