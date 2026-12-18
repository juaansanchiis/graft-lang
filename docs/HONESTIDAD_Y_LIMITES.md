# Graft — Fase 4: Honestidad y Límites

> Este documento cierra el proyecto evaluando sin maquillaje qué **no** hace Graft, dónde no puede vencer a C++/Rust escrito a mano, qué falta para acercarse al techo físico del hardware (Roofline), el coste estimado en tokens del desarrollo y una recomendación franca sobre si conviene continuar.

---

## 1. Lo que Graft NO hace y por qué

### 1.1 Restricciones deliberadas de diseño (no son bugs, son fronteras del dominio)
1. **No es un lenguaje de propósito general:** carece intencionadamente de sistema de paquetes, librería estándar de I/O/red/GUI, cadenas de texto, clases, excepciones, GC y contenedores dinámicos ilimitados. Cualquier algoritmo es un kernel computacional puro invocable desde un *harness* mínimo.
2. **No soporta grafos mutables durante la ejecución:** la inmutabilidad topológica es la premisa que permite probar ausencia de *aliasing*, compartir `CSR == CSC` en grafos no dirigidos, construir `BitMatrix`/`SegmentedCSC` y predimensionar el `Arena` estáticamente.
3. **No cambia clases de complejidad ni delega a *solvers*:** los problemas NP-duros siguen siendo exponenciales. No existe ningún puente oculto a SAT/ILP/CP-SAT.
4. **Solo apunta a CPU x86-64 con AVX2:** no hay backend GPU (CUDA/ROCm/Vulkan) ni ARM NEON/SVE.

### 1.2 Limitaciones reales de la implementación actual (v0.3)
1. **Backend incompleto para el resto de la gramática:** aunque el lexer y el parser soportan `Graph<T>`/`DiGraph<T>` ponderados, `reduce(u, v, w)` con `min=`/`max=`, `buf<T>` y `for v in neighbors(G, u)`, el generador de código actual (`codegen_cpp.rs`) solo baja de forma completa y optimizada los patrones de **BFS** y **PageRank** (grafos sin peso). Algoritmos como SSSP (Delta-Stepping), Triangle Counting (`intersect_count`), Connected Components o búsqueda combinatoria paralela con *work-stealing* aún no tienen bajada optimizada.
2. **Typechecker de expresiones parcial:** `ir.rs` verifica contratos de grafos, propiedades, reducciones y legalidad del `schedule`, pero delega la comprobación exhaustiva de tipos en subexpresiones escalares al compilador C++17 destino.
3. **Sin auto-tuner ni modelo de cachés del host:** `layout = auto` decide `BitMatrix` vs `CSR/CSC` por densidad, pero elegir entre `FusedPullPR` y `CacheTiledPR` o calibrar `min_grain`, `chunk` y `block_kb` sigue siendo manual. Como quedó demostrado empíricamente en Fase 3, aplicar `tile = src_range(block_kb = 256)` cuando `contrib[]` cabe en L3 degrada PageRank **3.5×–5.9×**.
4. **Verificación empírica en Windows host, no en Linux nativo:** aunque el código emitido y los scripts ([build_and_bench.sh](file:///c:/Users/juanr/OneDrive%20-%20UPV/jiju_lenguaje/scripts/build_and_bench.sh), [bench_phase3.sh](file:///c:/Users/juanr/OneDrive%20-%20UPV/jiju_lenguaje/scripts/bench_phase3.sh)) están preparados para Linux x86-64 (`g++`/`clang++ -O3 -march=native -fopenmp`), todas las mediciones de Fases 2 y 3 se ejecutaron en el host disponible (Windows x86-64, Intel i7-14700HX, MSVC 14.29 + LLVM `libomp` vs `rustc 1.99.1` con LLVM 23).

---

## 2. Dónde el compilador NO puede ganar a C++ escrito a mano (y por qué)

### 2.1 Límite fundamental: paridad de techo frente a C++ experto artesanal
Dado que `graftc` compila a C++17 + OpenMP + intrínsecos AVX2, **no existe ninguna instrucción de máquina a la que Graft acceda y un programador experto en C++ no pueda acceder**. Un especialista que escriba a mano un kernel específico por topología (al estilo de **GAPBS** o **Ligra**) puede igualar o superar ligeramente a Graft en cualquier caso individual. El valor real de Graft frente a C++ manual es **producir rendimiento de nivel experto desde ~30 líneas declarativas**, cambiando el `schedule` en lugar de reescribir cientos de líneas propensas a *data races*.

### 2.2 Casos concretos donde incluso referencias limpias ganan a Graft hoy
1. **Grafos pequeños residentes en L1/L2 con fronteras estrechas (`Grid-128` BFS: `0.58×` vs RustSer; `Rand-100` BFS: `0.45×` vs RustSer):**
   - Cuando la ejecución total dura 3–190 µs, cualquier rama de control adicional (chequeo de dirección híbrida, abstracción `VSet` dual) y diferencias menores entre backends (LLVM 23 de `rustc` vs MSVC 14.29) pesan más que las optimizaciones de dominio.
2. **Iteraciones muy cortas dominadas por latencia de barrera (`Grid-128` PR: `0.78×` vs RustPar; `SW-20K` PR: `0.82×` vs RustPar):**
   - Nuestra referencia `RustPar` usa un `SpinPool` persistente con barrera atómica activa; cuando una iteración de PageRank tarda solo 50–80 µs, entrar y salir dos veces de `#pragma omp parallel` (`libomp`) + el reparto dinámico cuesta más que el cálculo real. Un C++ manual con pool persistente de hilos sobre el bucle externo gana a OpenMP por-bucle.
3. **Algoritmos irregulares fuera del modelo *bulk-synchronous*:**
   - Dijkstra con colas de prioridad especializadas (*radix heap*), Delta-Stepping con cubetas dinámicas o *Branch-and-Bound* con poda asimétrica y *work-stealing* de grano fino no encajan limpiamente en `vertex_map`/`edge_map` sincronizados por barrera.
4. **Optimizaciones que alteran el grafo fuera del kernel (reordenamiento offline / compresión):**
   - Reordenar vértices para localidad extrema (RCM, Gorder, Rabbit Order) o comprimir listas de adyacencia con *delta/varint encoding* (Ligra+) aporta mejoras que dependen del ciclo de vida completo de los datos y no pueden justificarse automáticamente en una sola invocación del kernel.
5. **Dependencia del compilador C++ backend:**
   - Mientras Graft dependa de MSVC/GCC/Clang para bajar bucles no vectorizados a mano, hereda sus decisiones de *register allocation* e *instruction scheduling*.

---

## 3. Qué haría falta para acercarse más al techo físico del hardware

En algoritmos sobre grafos grandes, el techo real (*Roofline*) rara vez es FLOP/s: es el **ancho de banda DRAM efectivo (GB/s)**, la **latencia de fallos L3/DRAM** (paralelismo a nivel de memoria, MLP) y los **fallos de TLB**. Para acercarse al 75–85% de ese techo faltarían 6 mejoras concretas:

1. **Región paralela persistente alrededor del bucle `while`:** abrir `#pragma omp parallel` (o un pool propio con barrera *sense-reversing* en `graft_rt.hpp`) **una sola vez** fuera del bucle iterativo de BFS y PageRank. Eliminaría la pérdida en `Grid-128` y `SW-20K` frente a `RustPar`.
2. **Fusión inter-iteración en PageRank (1 sola pasada por iteración):** calcular `contrib_next[v] = new_r * inv_deg[v]` y acumular `dangling_next` directamente al final del bucle fusionado `@spmv + @apply_diff` mediante *double buffering*. Eliminaría por completo la pasada `@prep_contrib` (~15–25% menos tráfico DRAM).
3. **Particionamiento balanceado por aristas (*Merge-Path* / búsqueda binaria sobre `row_ptr`):** sustituir `schedule(dynamic, chunk)` sobre vértices por particiones con igual número de aristas por hilo, evitando *stragglers* en grafos *power-law* extremos (web/redes sociales) y eliminando la contención atómica del reparto dinámico en mallas uniformes.
4. **Cache Blocking adaptativo y disperso:** detectar L2/L3 reales del hardware (`cpuid` / `/sys/devices/system/cpu/cpu0/cache`), activar `SegmentedCSC` **únicamente** cuando `|V| * 4B > 0.75 * L3` (grafos de > 8M vértices en desktop moderno), y almacenar solo vértices con grado > 0 por segmento para evitar recorrer filas vacías.
5. **Soporte de *Huge Pages* (2 MB) y compresión de índices:** usar `madvise(MADV_HUGEPAGE)` en Linux dentro de `graft::Arena` y `OwnedGraph` para reducir fallos de dTLB en accesos aleatorios sobre millones de vértices, más índices de 16 bits locales dentro de segmentos L2.
6. **Perfilado hardware en Linux x86-64 nativo (`perf stat`) y ampliación de dominio:** medir IPC, L3 miss rate, dTLB misses y GB/s efectivos con `g++`/`clang++ -O3 -march=native -fopenmp`, e implementar bajada completa para `Graph<T>` (SSSP), `intersect_count` AVX2 (Triangle Counting / Cliques) y *work-stealing* (Chase-Lev deque) para búsqueda combinatoria.

---

## 4. Coste estimado en tokens y recomendación final

### 4.1 Coste estimado de desarrollo (Fases 0 – 4)
La base de código producida suma ~10.5K líneas totales (~6.6K compilador Rust sin dependencias, ~620 runtime C++17/AVX2, ~490 tests, ~1.9K benchmarks y referencias C++17/Rust 2021, ~850 documentación/ejemplos/scripts). Estimación transparente de consumo acumulado de tokens (incluyendo contexto de entrada por turno, razonamiento y salida generada):

| Fase | Entregables principales | Tokens estimados (entrada + razonamiento + salida) |
|---|---|---:|
| **Fase 0** | Diseño completo de Graft (`DESIGN.md`) | ~5K – 8K |
| **Fase 1** | EBNF formal, lexer/parser Rust, 11 tests, BFS hello world | ~25K – 35K |
| **Fase 2** | Graft-IR, Safety Checker, backend OpenMP, runtime CSR/CSC, refs C++/Rust, calibración `min_grain` | ~55K – 75K |
| **Fase 3** | `BitMatrix`+AVX2 auto-layout, fusión sin `next[]`, `SegmentedCSC`, vectorizador AVX2 AST, `SpinPool` Rust, 20 benchmarks | ~65K – 85K |
| **Fase 4** | Auditoría de honestidad, límites, techo hardware y recomendación | ~10K – 15K |
| **Total** | **Prototipo completo funcional y verificado (Fases 0–4)** | **~160K – 220K tokens** |

### 4.2 Recomendación honesta: ¿merece la pena seguir?

**Sí merece la pena continuar si tu objetivo es alguno de estos:**
- **Profundizar en ingeniería de compiladores / HPC:** la base ya está demostrada (17/17 tests en verde, **1.71×** de media geométrica frente a `BestC++` y `BestRust` en 18 benchmarks realistas, y **11×–42×** en densos con auto-layout `BitMatrix`+AVX2). El mayor retorno por hora de ingeniería ahora está en **3 pasos acotados**: (1) validar en Linux x86-64 nativo con `g++`/`clang++` + `perf stat`, (2) añadir región paralela persistente + fusión inter-iteración, y (3) añadir 2 algoritmos nuevos (SSSP ponderado y Triangle Counting con `intersect_count` AVX2) para validar la generalidad del IR.
- **Explorar auto-tuning automático de schedules:** usar el compilador actual para buscar automáticamente el mejor `schedule` por topología/CPU sin tocar el algoritmo.

**NO merece la pena continuar si tu objetivo es:**
- **Sustituir herramientas de producción en grafos o combinatoria:** para producción sobre grafos ya existen GraphIt, GAPBS y GBBS con años de optimización NUMA/GPU; y para combinatoria NP-dura real, solvers dedicados (CP-SAT, HiGHS, CaDiCaL) siguen siendo órdenes de magnitud superiores a cualquier búsqueda genérica.
- **Reemplazar el backend C++17 por LLVM IR o ensamblador propio:** multiplicaría por 5–10× la complejidad de mantenimiento a cambio de una ganancia marginal (< 5%) en cargas dominadas por memoria DRAM.
