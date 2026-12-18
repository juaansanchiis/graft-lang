# Graft — Documento de Diseño (Fase 0)

> **Estado:** Fase 0 (Solo diseño — sin código de implementación aún).
> **Target inicial:** Linux x86-64 con CPU de escritorio estándar (AVX2 disponible).
> **Principio rector:** Dominio específico puro para algoritmos sobre grafos y combinatorios; cero propósito general, cero magia de complejidad, cero *solvers* externos.

---

## 1. Nombre del lenguaje y justificación

**Nombre:** **Graft** (extensión `.grf`, compilador `graftc`).

**Justificación:**
1. **Semántica del nombre:** Combina *Graph* (el dominio primario), *Craft* (control artesanal de rendimiento cercano al metal) y la metáfora del *injerto* (*graft*): un programa se construye **injertando** una estrategia de ejecución (`schedule`) sobre una especificación matemática pura (`algo`) sin modificar el algoritmo.
2. **Identidad acotada:** Es corto, técnico y no sugiere un lenguaje de propósito general. `graftc` compila kernels computacionales a código nativo invocable desde un *harness* mínimo, nunca aplicaciones, servicios web ni ecosistemas de paquetes.
3. **Claridad arquitectónica:** Refuerza la premisa central heredada de GraphIt/Halide: cambiar la estructura de datos (CSR, CSC, matriz de bits), la dirección del recorrido (*push*/*pull*), el particionamiento de caché o la vectorización AVX2 es cambiar el injerto (`schedule`), no reescribir el algoritmo.

---

## 2. Alcance y restricciones duras

Para evitar derivas de diseño, Graft asume de forma innegociable:
- **No es propósito general:** sin gestor de paquetes, sin librería estándar de I/O/red/GUI, sin cadenas de texto, sin clases/herencia, sin *garbage collector*, sin excepciones ocultas ni allocaciones dinámicas invisibles.
- **No altera clases de complejidad:** los problemas NP-duros siguen siendo exponenciales en el peor caso. Toda ganancia proviene de información semántica de dominio, reducción de tráfico DRAM, localidad de caché, paralelismo explícito con control de granularidad y SIMD (AVX2).
- **Sin delegación a *solvers* externos:** nada de SAT, ILP o CP-SAT bajo el capó; todo se compila AOT a código máquina x86-64.
- **Validación empírica estricta:** todo resultado se contrasta contra implementaciones propias idiomáticas en **C++17** y **Rust 2021** compiladas con `-O3 -march=native` sobre Linux x86-64 (AVX2).

---

## 3. Gramática informal de la sintaxis

Un archivo `.grf` contiene uno o más bloques de algoritmo (`algo`), funciones auxiliares puras opcionales (`fn`) y uno o más bloques de planificación (`schedule`) asociados a un algoritmo.

### Estructura general (informal)

```text
programa       := (funcion_pura | algoritmo | schedule)+

funcion_pura   := "fn" ID "(" params? ")" "->" tipo bloque

algoritmo      := "algo" ID "(" params ")" "->" tipo_retorno bloque

declaracion    := "var" ID ":" tipo_escalar "=" expr ";"
                | "prop" "<" tipo_escalar ">" ID "(" ID_grafo ")" "=" expr ";"
                | "vset" ID "(" ID_grafo ")" "=" init_vset ";"
                | "buf" "<" tipo_escalar ">" ID "(" expr_capacidad ")" ";"

sentencia      := declaracion
                | lvalue "=" expr ";"
                | lvalue op_reduccion expr ";"           // +=, min=, max=, |=, &=
                | "if" expr bloque ("else" bloque)?
                | "while" expr bloque
                | "for" ID "in" rango_o_vecinos bloque   // para kernels combinatorios/búsqueda
                | etiqueta? op_dominio
                | llamada_primitiva ";"                  // emit, swap, clear, push, pop
                | "break" ";"
                | "return" expr ";"

etiqueta       := "@" ID ":"

op_dominio     := "vertex_map" "(" ID_grafo ("," "on" ":" ID_vset)? ")" "(" ID ")" bloque
                | "edge_map" "(" ID_grafo ("," "src" ":" ID_vset)? ("," "dst" ":" ID_vset)? ")"
                      ("cond" "(" ID ")" "{" expr "}")?
                      ("update" | "reduce") "(" ID "," ID ("," ID)? ")" bloque

schedule       := "schedule" ID "for" ID "{" directiva* "}"

directiva      := "layout" ID_grafo "=" valor_layout ";"
                | "frontier_rep" ID_vset "=" valor_frontera ";"
                | "on" "@" ID "{" opcion_etapa* "}"
                | "fuse" "(" "@" ID "," "@" ID ")" ";"
```

### Ejemplo 1: BFS (Breadth-First Search)

```graft
algo BFS(G: Graph, src: Vertex) -> prop<i32>(G) {
    prop<i32> dist(G) = -1;
    vset frontier(G) = { src };
    vset next(G) = {};

    dist[src] = 0;
    var level: i32 = 0;

    while !empty(frontier) {
        @expand:
        edge_map(G, src: frontier, dst: next)
            cond(v) { dist[v] == -1 }
            update(u, v) {
                dist[v] = level + 1;
                emit(v);
            }

        swap(frontier, next);
        clear(next);
        level = level + 1;
    }

    return dist;
}

schedule HybridBFS for BFS {
    layout G = auto;   // CSR si disperso; bitmatrix si denso; CSR==CSC al ser no dirigido
    frontier_rep frontier = adaptive(dense_ratio = 0.05);
    frontier_rep next     = adaptive(dense_ratio = 0.05);

    on @expand {
        direction = hybrid(push_to_pull = 15, pull_to_push = 24);
        dedup     = bitmap;
        parallel  = omp_dynamic(chunk = 256, min_grain = 1024);
        order     = unordered;
    }
}
```

**Qué información de dominio extrae el compilador de este BFS:**
- `cond(v) { dist[v] == -1 }` depende únicamente del vértice destino `v` y `update(u, v)` invalida `cond(v)` tras ejecutarse una vez (`dist[v] = level + 1`).
- En modo **push paralelo**, el compilador sintetiza automáticamente `CAS(&dist[v], -1, level + 1)` con buffers locales por hilo.
- En modo **pull paralelo**, cada hilo posee `v` en exclusiva: **cero atómicos** y **corte temprano (`break`)** al encontrar el primer vecino `u` en el bitset `frontier`.
- En modo **bitmatrix** (grafos densos), la búsqueda de un vecino en `frontier` se compila a `AND` vectorial AVX2 (`_mm256_testz_si256`) sobre 256 vértices por instrucción.
- Si `|frontier| < min_grain`, la iteración corre en serie sin pagar barreras OpenMP (crucial en grafos pequeños y mallas 2D de alto diámetro).

---

### Ejemplo 2: PageRank (con dos schedules alternativos sobre el mismo algoritmo)

```graft
algo PageRank(G: DiGraph, damping: f32, max_iters: i32, eps: f32) -> prop<f32>(G) {
    var n: f32 = f32(num_vertices(G));
    prop<f32> rank(G)    = 1.0 / n;
    prop<f32> next(G)    = 0.0;
    prop<f32> contrib(G) = 0.0;
    prop<f32> inv_deg(G) = 0.0;

    @init_deg:
    vertex_map(G) (v) {
        var d: u32 = out_degree(G, v);
        if d > 0 {
            inv_deg[v] = 1.0 / f32(d);
        }
    }

    var base: f32 = (1.0 - damping) / n;
    var iter: i32 = 0;
    var diff: f32 = eps + 1.0;

    while iter < max_iters && diff > eps {
        var dangling: f32 = 0.0;

        @prep_contrib:
        vertex_map(G) (v) {
            contrib[v] = rank[v] * inv_deg[v];
            if inv_deg[v] == 0.0 {
                dangling += rank[v];
            }
            next[v] = 0.0;
        }

        @spmv:
        edge_map(G)
            reduce(u, v) {
                next[v] += contrib[u];
            }

        var dangle_term: f32 = base + damping * (dangling / n);
        diff = 0.0;

        @apply_diff:
        vertex_map(G) (v) {
            var new_r: f32 = dangle_term + damping * next[v];
            diff += abs(new_r - rank[v]);
            rank[v] = new_r;
        }

        iter = iter + 1;
    }

    return rank;
}

// Schedule A: grafos donde contrib[] cabe en L3 -> fusiona SpMV + update y elimina next[] de DRAM
schedule FusedPullPR for PageRank {
    layout G = csc;

    on @init_deg {
        parallel  = omp_static;
        vectorize = avx2;
    }

    on @prep_contrib {
        parallel  = omp_static;
        vectorize = avx2;
        assoc_fp  = true;
    }

    on @spmv {
        direction = pull;
        parallel  = omp_dynamic(chunk = 512, min_grain = 1024);
        prefetch  = source(dist = 16);
        unroll    = 4;
        assoc_fp  = true;
    }

    on @apply_diff {
        parallel  = omp_static;
        vectorize = avx2;
        assoc_fp  = true;
    }

    fuse(@spmv, @apply_diff);
}

// Schedule B: grafos grandes donde contrib[] excede L3 -> cache blocking por rangos de origen
schedule CacheTiledPR for PageRank {
    layout G = csc;

    on @init_deg     { parallel = omp_static; vectorize = avx2; }
    on @prep_contrib { parallel = omp_static; vectorize = avx2; assoc_fp = true; }

    on @spmv {
        direction = pull;
        tile      = src_range(block_kb = 256);   // particiona CSC para que contrib[u] quepa en L2
        parallel  = omp_dynamic(chunk = 256, min_grain = 1024);
        unroll    = 4;
        assoc_fp  = true;
    }

    on @apply_diff   { parallel = omp_static; vectorize = avx2; assoc_fp = true; }
}
```

---

## 4. Modelo de ejecución: Algoritmo, Schedule y Combinación

### 4.1 Qué es un algoritmo (`algo`)
Es la **especificación determinista de estado y transformaciones** sobre una topología de grafo inmutable durante la ejecución:
- Declara el estado de memoria acotado (`prop`, `vset`, `buf`, escalares). No hay allocaciones implícitas dentro de bucles.
- Expresa el cómputo mediante operadores de dominio (`vertex_map`, `edge_map`, `reduce`) y bucles explícitos acotados para búsqueda combinatoria.
- Expone invariantes semánticos al compilador: ausencia de aliasing entre la topología y las propiedades, idempotencia de `cond`/`update`, y asociatividad/conmutatividad de `reduce`.

### 4.2 Qué es un schedule (`schedule`)
Es una **política declarativa de mapeo al hardware** (CPU Linux x86-64 con AVX2 y memoria compartida):
- Elige la representación física del grafo (`csr`, `csc`, `csr_csc`, `bitmatrix`, `edgelist` o `auto` por densidad/grado).
- Elige la representación física de los conjuntos de vértices (`sparse`, `bitset`, `adaptive`).
- Define estrategia de recorrido (`push`, `pull`, `hybrid`), particionamiento para caché (`tile`), fusión de etapas (`fuse`), paralelismo con corte de granularidad (`min_grain`), *prefetch*, desenrollado y permiso explícito de reordenación flotante (`assoc_fp`).

### 4.3 Cómo se combinan (pipeline de compilación y verificación)

```text
  [algo .grf] + [schedule .grf]
               │
               ▼
   1. Frontend (Lexer + Parser + Typechecker)
               │
               ▼
   2. Graft-IR (IR de dominio: VertexMap, EdgeMap, Reduce, grafos de dependencia)
               │
               ▼
   3. Verificador de Legalidad del Schedule (Safety Checker)
      • Comprueba compatibilidad dirección ↔ layout (ej. pull exige CSC o Graph no dirigido).
      • Prueba legalidad de fuse(@A, @B): sin dependencias cruzadas entre vértices (v solo lee v).
      • Exige assoc_fp = true antes de vectorizar o reordenar reducciones f32/f64.
      • Detecta conflictos (ej. tile=src_range impide eliminar next[] con fuse total).
               │
               ▼
   4. Optimizaciones de Dominio + Planificador de Arena
      • Elimina propiedades muertas tras fusión (ej. next[] en FusedPullPR).
      • Calcula tamaño exacto del Arena en función de |V| y |E| (alineado a 64B).
      • Inserta código de conmutación dinámica push↔pull y sparse↔bitset.
               │
               ▼
   5. Backend C++17 especializado + OpenMP + AVX2 (<immintrin.h>)
               │
               ▼
   6. Compilación AOT (g++/clang++ -O3 -march=native -fopenmp -fno-exceptions -fno-rtti)
```

### 4.4 Modelo de memoria (explícito y determinista)
- **Cero GC, cero excepciones, cero allocaciones en el *hot path*.**
- Toda propiedad `prop<T>(G)`, conjunto `vset(G)` y buffer `buf<T>(cap)` tiene cota superior estática expresada en términos de `|V|`, `|E|` y el número de hilos `T`.
- El compilador sintetiza un único bloque **Arena** pre-reservado con alineación a línea de caché (64 bytes, evitando *false sharing* entre hilos y garantizando cargas AVX2 alineadas de 32 bytes).

---

## 5. Lista de primitivas del lenguaje (solo las imprescindibles)

### 5.1 Tipos
| Categoría | Primitivas | Propósito |
|---|---|---|
| Escalares | `i32`, `i64`, `u32`, `u64`, `f32`, `f64`, `bool` | Aritmética nativa sin boxing; conversiones explícitas (`f32(x)`, `i32(x)`). |
| Dominio grafo | `Graph`, `DiGraph`, `Graph<T>`, `DiGraph<T>`, `Vertex` (`u32`) | Topología inmutable; índices de 32 bits para compacidad y `gather` AVX2. |
| Memoria explícita | `prop<T>(G)`, `vset(G)`, `buf<T>(cap)` | Vectores de propiedades, fronteras/conjuntos de vértices y buffers acotados (pilas/colas combinatorias). |

### 5.2 Operadores y funciones de dominio
| Categoría | Primitivas | Semántica |
|---|---|---|
| Recorrido masivo | `vertex_map`, `edge_map` (`cond`, `update`, `reduce`) | Núcleo paralelizable, fusionable e invertible (push/pull). |
| Reducción explícita | `+=`, `min=`, `max=`, `|=`, `&=` | Asociatividad/conmutatividad conocida por el compilador. |
| Consultas de grafo | `num_vertices(G)`, `num_edges(G)`, `degree(G,v)`, `out_degree(G,v)`, `in_degree(G,v)`, `neighbors(G,v)`, `intersect_count(G,u,v)` | Acceso abstracto independiente de CSR/CSC/bitmatrix; `intersect_count` acelera conteo de triángulos y cliques. |
| Conjuntos (`vset`) | `empty(S)`, `size(S)`, `contains(S,v)`, `emit(v)`, `clear(S)`, `swap(S1,S2)`, `intersect(A,B)`, `diff(A,B)` | Abstracción que baja a lista compacta o bitset 64-bit/AVX2. |
| Buffers (`buf`) | `push(B,x)`, `pop(B)`, `len(B)`, `B[i]` | Soporte a búsqueda combinatoria (backtracking/branch-and-bound) sin heap dinámico. |
| Aritmética pura | `+ - * / %`, comparadores, lógicos, `abs(x)`, `min(a,b)`, `max(a,b)` | Mapeo directo a instrucciones escalares/AVX2. |
| Control de flujo | `if / else`, `while`, `for ... in ...`, `break`, `return`, `fn` pura | Expresividad completa para algoritmos iterativos y combinatorios sin características OOP/dinámicas. |

### 5.3 Directivas de Schedule
- **Datos:** `layout` (`auto | csr | csc | csr_csc | bitmatrix | edgelist`), `frontier_rep` (`sparse | bitset | adaptive(dense_ratio)`).
- **Ejecución:** `direction` (`push | pull | hybrid(push_to_pull, pull_to_push)`), `dedup` (`none | atomic_cas | bitmap`), `order` (`ordered | unordered`).
- **Paralelismo y caché:** `parallel` (`serial | omp_static | omp_dynamic(chunk, min_grain)`), `tile` (`none | src_range(block_kb) | dst_range(block_kb)`), `fuse(@A, @B)`, `prefetch` (`none | source(dist)`).
- **SIMD / ILP:** `vectorize` (`none | avx2`), `unroll` (`1..8`), `assoc_fp` (`true | false`).

---

## 6. Decisiones de compilación

### Opciones evaluadas
1. **Generación directa de ensamblador x86-64:** Descartada. En algoritmos sobre grafos el cuello de botella real es la jerarquía de memoria (fallos L2/L3/TLB, tráfico DRAM, contención de hilos y aristas redundantes), no el *register allocation*. Reescribir un asignador de registros, planificador de instrucciones y runtime multihilo desde cero consumiría todo el proyecto sin aportar ventaja sobre GCC/Clang.
2. **Emisión directa de LLVM IR:** Descartada para esta versión. Aunque ofrece control fino sobre metadatos `noalias`/`alias.scope`, obliga a reimplementar el lowering de OpenMP/barreras de hilos y dificulta auditar el código generado frente a nuestra referencia en C++17. Su ganancia teórica frente a C++ con `__restrict__` e intrínsecos AVX2 en kernels limitados por memoria es marginal (<2–3%).
3. **Compilación AOT vía Graft-IR → C++17 de bajo nivel anotado + OpenMP + intrínsecos AVX2 (ELEGIDA).**

### Justificación de la arquitectura elegida
- **El valor vive en Graft-IR, no en reinventar GCC:** Las transformaciones que marcan diferencias de 1.3× a 3×+ (cambio push↔pull, CSR↔CSC↔bitmatrix, fusión con eliminación de buffers intermedios, *cache blocking* por segmentos, conmutación frontera lista↔bitset y *grain-gating* para evitar barreras OpenMP) **no pueden hacerlas ni GCC ni LLVM sobre código C++/Rust genérico**, porque carecen de la semántica de dominio. Graft las ejecuta en su IR propio.
- **C++17 como "ensamblador portable de alto nivel":** El código emitido no usa STL dinámica en el *hot path*, ni excepciones (`-fno-exceptions`), ni RTTI (`-fno-rtti`), ni `new`/`malloc` en bucles. Emite punteros crudos `__restrict__`, `alignas(64)`, `__builtin_assume_aligned`, intrínsecos AVX2 explícitos (`<immintrin.h>`) para bucles vectorizables y reducciones multi-acumulador, `_mm_prefetch` y `#pragma omp`.
- **Auditabilidad y rigor en benchmarks:** Podemos inspeccionar el C++17 generado y su desensamblado (`objdump`) junto a la referencia C++17 escrita a mano, comprobando exactamente de dónde sale cada milisegundo ganado o perdido.

---

## 7. Métricas de éxito

### Definición justa de la línea base
- **Referencia C++17:** implementación idiomática, limpia y bien optimizada por un ingeniero de sistemas (CSR/CSC estándar, OpenMP, sin allocaciones absurdas), compilada con `g++ -O3 -march=native -fopenmp`.
- **Referencia Rust 2021:** implementación idiomática equivalente (CSR/CSC, paralelismo con Rayon o `std::thread`), compilada con `rustc -C opt-level=3 -C target-cpu=native` (o `cargo --release` con `RUSTFLAGS="-C target-cpu=native"`).
- No se permiten baselines artificialmente lentas (p. ej. listas de listas enlazadas o `HashMap` de adyacencia) para inflar números.

### Umbrales de éxito propuestos y defensa técnica

| Escenario | Speedup mínimo aceptable vs C++17 `-O3 -march=native` (y Rust 2021) | Justificación técnica |
|---|---|---|
| **Piso mínimo (peor caso / topologías desfavorables)** | **≥ 0.95×** (paridad dentro del 5%) | Garantía de *zero-cost abstraction*: en grafos diminutos (en caché L1) o mallas 2D de alto diámetro en BFS, las optimizaciones de dominio aportan poco, pero el *grain-gating* y el Arena estático deben impedir que Graft pierda frente a C++. |
| **Objetivo global (media geométrica en la batería de Fase 3)** | **≥ 1.30×** | Sobre un compilador moderno con `-O3 -march=native`, lograr un +30% sostenido en media geométrica a partir de *un solo algoritmo declarativo* (sin reescribir código a mano por topología) demuestra ganancia real de arquitectura, en línea con la literatura (GraphIt/Ligra). |
| **BFS en grafos small-world / aleatorios medianos-grandes** | **1.50× – 3.00×** | El *direction-optimizing* (push↔pull) + bitset evita explorar 70–90% de las aristas en niveles de expansión masiva y elimina contención atómica. |
| **PageRank en grafos grandes (> L2/L3)** | **1.25× – 1.80×** | Fusión de etapas (eliminación de `next[]`), acumulación AVX2 con 4 acumuladores (gracias a `assoc_fp = true`), *prefetch* y *cache blocking* sobre CSC. |
| **Kernels densos / intersecciones combinatorias** | **≥ 2.00×** | Auto-selección de `bitmatrix` + `vpand`/`popcnt` AVX2 frente a barrido disperso CSR. |

**Criterio de fracaso honesto:** Si en Fase 3 la media geométrica frente a C++17 `-O3 -march=native` queda por debajo de **1.15×**, o si perdemos en cualquier benchmark por más de un **5%** sin justificación estructural de caché/barrera, el compilador no cumple el objetivo y debe diagnosticarse y reportarse explícitamente en Fase 4.
