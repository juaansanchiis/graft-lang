# Graft (`graftc`) — Algorithmic & Graph DSL

> **🚧 Estado: En desarrollo activo (`v0.4-wip`)**
> El compilador ya compila, verifica y ejecuta algoritmos reales (grafos y kernels algorítmicos generales) generando código C++17 + OpenMP + AVX2 competitivo, pero varias optimizaciones y extensiones del lenguaje siguen en proceso. Consulta [TODO.md](TODO.md) y [docs/HONESTIDAD_Y_LIMITES.md](docs/HONESTIDAD_Y_LIMITES.md).

**Graft** es un lenguaje específico de dominio (DSL) diseñado exclusivamente para **algoritmos intensivos en cómputo** (grafos y problemas algorítmicos/combinatorios), separando la especificación matemática del algoritmo (`algo`) de su estrategia de ejecución física (`schedule`).

- **No es propósito general:** sin GC, sin excepciones ocultas, sin allocaciones invisibles en bucles, sin sistema de paquetes ni I/O.
- **Compilación AOT:** `Graft (.grf)` → `Graft-IR + Safety Checker` → `C++17 + OpenMP + intrínsecos AVX2` → binario nativo x86-64.
- **Compilador autocontenido en Rust 2021** con **cero dependencias externas** (`std` puro).

---

## Qué soporta actualmente (`v0.4-wip`)

- **Grafos:** `vertex_map`, `edge_map` (`cond`, `update`, `reduce`), cambio dinámico *push↔pull* (Beamer), `VSet` dual (*lista compacta ↔ bitset*), auto-selección `CSR/CSC` vs `BitMatrix + AVX2` por densidad, fusión de etapas (`fuse(@spmv, @apply_diff)` eliminando arrays intermedios de DRAM) y *cache blocking* L2 (`SegmentedCSC`).
- **Algorítmica general:** `arr<T>`, `mat<T>` con indexación `M[i, j]`, `Arena` alineada a 64B, funciones `fn` con parámetros `mut`, `simd_for`, `argmin` y `relax_min` vectorizados a AVX2.
- **Safety Checker:** rechaza *schedules* ilegales en tiempo de compilación (p. ej. `pull` en `DiGraph` con layout `csr`, reordenación flotante sin `assoc_fp = true`, o `fuse` incompatible con `tile = src_range`).

---

## Inicio rápido

Requisitos: `cargo`/`rustc` (edición 2021) y compilador C++17 con OpenMP y AVX2 (`g++`/`clang++` en Linux, o MSVC `cl.exe` en Windows).

```bash
# 1. Ejecutar suite de tests del compilador (18 tests)
cargo test

# 2. Compilar graftc en release
cargo build --release

# 3. Verificar y emitir C++17 + OpenMP + AVX2 desde un archivo .grf
./target/release/graftc check examples/pagerank.grf
./target/release/graftc emit-cpp examples/pagerank.grf --schedule FusedPullPR -o build/pagerank.hpp
```

### Ejecutar benchmarks reproducibles (Graft vs C++17 vs Rust 2021)

```bash
# Linux x86-64 (g++ -O3 -march=native -fopenmp + rustc -C opt-level=3 -C target-cpu=native)
./scripts/bench_phase3.sh

# Windows x86-64 (MSVC /O2 /Ob3 /arch:AVX2 /openmp:llvm + rustc)
powershell -ExecutionPolicy Bypass -File scripts/bench_phase3.ps1
```

---

## Resultados verificados (Fase 3 — 18 grafos realistas + 2 densos)

Mediana sobre 3 topologías realistas (Malla 2D, Aleatorio Disperso y Small-World en 3 tamaños, hasta 500K nodos / 8M aristas) frente a implementaciones manuales propias en C++17 y Rust 2021 (con ThreadPool persistente de 8 hilos):

| Batería | Media geométrica vs `Best(C++Ser, C++OMP)` | Media geométrica vs `Best(RustSer, RustPar)` |
|---|---:|---:|
| **BFS** (9 grafos realistas) | **1.90×** | **2.50×** |
| **PageRank** (`FusedPullPR`, 9 grafos realistas) | **1.53×** | **1.16×** |
| **Global (18 casos realistas)** | **1.71×** | **1.71×** |
| **BFS Densos (auto-layout `BitMatrix` + AVX2)** | **11.2× – 27.1×** | **8.8× – 42.0×** |

> Los casos donde Graft pierde (p. ej. grafos pequeños como `Grid-128` frente a Rust o `CacheTiledPR` cuando el grafo cabe en L3) están documentados explícitamente en [docs/HONESTIDAD_Y_LIMITES.md](docs/HONESTIDAD_Y_LIMITES.md).

---

## Estructura del repositorio

- `src/` — Compilador `graftc` en Rust (lexer, parser, AST, Graft-IR, Safety Checker, backend C++17/OpenMP/AVX2).
- `runtime/graft_rt.hpp` — Runtime mínimo header-only (Arena 64B, CSR/CSC, BitMatrix, SegmentedCSC, VSet, kernels AVX2).
- `examples/` — Ejemplos `.grf` (`bfs_hello.grf`, `pagerank.grf`).
- `bench/` — Generadores deterministas (`SplitMix64`), referencias C++17 y Rust 2021, y harnesses de benchmark.
- `tests/` — Tests unitarios del parser, Safety Checker y backend.
- `DESIGN.md`, `docs/GRAMMAR.ebnf`, `docs/HONESTIDAD_Y_LIMITES.md`, `TODO.md` — Diseño, gramática formal, límites honestos y roadmap.
