# Graft — Roadmap / Pendientes (v0.5-wip → v0.6+)

Lista de mejoras completadas y pendientes (compilador funcional y validado en Windows x86-64; los puntos exclusivos de Linux están marcados explícitamente).

## Completado en `v0.5-wip`
- [x] **Subcomandos `graftc run` y `graftc build`:** compilación y ejecución directa de `.grf` con detección automática de toolchain C++17/OpenMP/AVX2 y diagnóstico de salidas anormales.
- [x] **Arena por bloques encadenados (64B):** crecimiento automático sin invalidar punteros, reutilización en `reset()` y mensajes explícitos de OOM/overflow.
- [x] **Primitivas combinatorias (`struct` POD y `heap`/`max_heap` en `Arena`):** structs planos sin métodos/herencia, literales con ordenación C++17, acceso a campos (`s.f`), `arr<Struct>` y `graft::FixedHeap<K, V, IsMax>` SoA (`push`, `pop`, `top_key`, `top_val`, `empty`, `size`, `clear`).
- [x] **Typechecker completo de expresiones (`src/typecheck.rs`):** valida tipos escalares, `struct`, `heap`, aridad, campos, índices 1D/2D y control de flujo antes de emitir C++.
- [x] **Grafos ponderados (`Graph<T>` / `DiGraph<T>`):** `OwnedWeightedGraph<W>`, bajada de `reduce(u, v, w)` y `min=` atómico (`graft::atomic_min`) en push paralelo.
- [x] **Intersecciones AVX2 (`intersect_count`):** `graft::intersect_count(G, u, v)` con intersección 8-wide AVX2 sobre CSR ordenado y `popcnt64` sobre `BitMatrix`.
- [x] **Documentación y gramática formal actualizadas:** `docs/GRAMMAR.ebnf` y `README.md` sincronizados con v0.5 (`struct`, `heap`, `max_heap`, `arr<T>`, `mat<T>`, `simd_for`, `argmin`, `relax_min`, `u8`, `mut`, `intersect_count`).
- [x] **Hooks de *Huge Pages* (`MADV_HUGEPAGE`, 2 MiB) y detección de L3 (`sysfs` / `cpuid`):** implementados bajo guardas `#if defined(__linux__)` y `__cpuidex` en `runtime/graft_rt.hpp` (**⚠️ la rama Linux `madvise`/`sysfs` no ha sido probada en Linux todavía**).

## Pendiente (próxima iteración)
- [ ] **Validación nativa en Linux x86-64:** ejecutar `scripts/bench_phase3.sh` con `g++`/`clang++ -O3 -march=native -fopenmp`, probar `MADV_HUGEPAGE` / `sysfs` en Linux real y perfilar contadores hardware (`perf stat`: IPC, L3 miss rate, dTLB misses, GB/s).
- [ ] **Región paralela persistente alrededor de `while`:** eliminar el coste de entrada/salida repetida de `libomp` en grafos pequeños/medianos (`Grid-128`, `SW-20K`).
- [ ] **Fusión inter-iteración en PageRank (`double buffering`):** calcular `contrib_next` y `dangling_next` al final de `@spmv + @apply_diff` (1 pasada DRAM por iteración).
- [ ] **Balanceo por aristas (*Merge-Path*):** sustituir `schedule(dynamic)` por particionado equilibrado por número de aristas en grafos *power-law*.
