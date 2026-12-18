#pragma once
// ============================================================================
// Graft Runtime (Fase 3) — C++17 + OpenMP + AVX2 + CSR/CSC/BitMatrix/SegmentedCSC
// Cero excepciones, cero RTTI, cero allocaciones ocultas en el hot path.
// Target primario: Linux x86-64 (GCC/Clang -O3 -march=native -fopenmp)
// Compatible con: Windows x86-64 (MSVC /O2 /arch:AVX2 /openmp:llvm)
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#include <malloc.h>
#define GRAFT_RESTRICT __restrict
#define GRAFT_FORCEINLINE __forceinline
#define GRAFT_LIKELY(x) (x)
#define GRAFT_UNLIKELY(x) (x)
#define GRAFT_PREFETCH_R(addr) _mm_prefetch(reinterpret_cast<const char*>(addr), _MM_HINT_T0)
#else
#include <immintrin.h>
#define GRAFT_RESTRICT __restrict__
#define GRAFT_FORCEINLINE inline __attribute__((always_inline))
#define GRAFT_LIKELY(x) __builtin_expect(!!(x), 1)
#define GRAFT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define GRAFT_PREFETCH_R(addr) __builtin_prefetch((addr), 0, 3)
#endif

namespace graft {

constexpr size_t CACHE_LINE = 64;

GRAFT_FORCEINLINE size_t align_up(size_t n, size_t align = CACHE_LINE) {
    if (GRAFT_UNLIKELY(n > std::numeric_limits<size_t>::max() - (align - 1))) {
        return std::numeric_limits<size_t>::max();
    }
    return (n + align - 1) & ~(align - 1);
}

GRAFT_FORCEINLINE void* aligned_alloc_bytes(size_t bytes, size_t align = CACHE_LINE) {
    if (GRAFT_UNLIKELY(bytes > std::numeric_limits<size_t>::max() - (align - 1))) {
        return nullptr;
    }
    size_t sz = align_up(bytes == 0 ? align : bytes, align);
#if defined(_MSC_VER)
    void* ptr = _aligned_malloc(sz, align);
#else
    void* ptr = std::aligned_alloc(align, sz);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && sz >= (2ull * 1024ull * 1024ull)) {
        ::madvise(ptr, sz, MADV_HUGEPAGE);
    }
#endif
#endif
    return ptr;
}

GRAFT_FORCEINLINE void aligned_free_bytes(void* ptr) {
    if (!ptr) return;
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Detección del tamaño de caché L3 del host (bytes) para guiar SegmentedCSC.
// En Linux lee sysfs (no probado en Linux desde este host Windows);
// en Windows/x86-64 usa CPUID leaf 4; fallback 16 MiB.
inline size_t detect_l3_cache_bytes() {
#if defined(__linux__)
    if (FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r")) {
        unsigned long long val = 0;
        char unit = 0;
        if (std::fscanf(f, "%llu%c", &val, &unit) >= 1 && val > 0) {
            std::fclose(f);
            if (unit == 'K' || unit == 'k') return static_cast<size_t>(val) * 1024ull;
            if (unit == 'M' || unit == 'm') return static_cast<size_t>(val) * 1024ull * 1024ull;
            return static_cast<size_t>(val);
        }
        std::fclose(f);
    }
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    for (int sub = 0; sub < 16; ++sub) {
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 4, sub);
        int cache_type = regs[0] & 0x1F;
        if (cache_type == 0) break;
        int level = (regs[0] >> 5) & 0x7;
        if (level == 3) {
            size_t line_size = static_cast<size_t>((regs[1] & 0xFFF) + 1);
            size_t partitions = static_cast<size_t>(((regs[1] >> 12) & 0x3FF) + 1);
            size_t ways = static_cast<size_t>(((regs[1] >> 22) & 0x3FF) + 1);
            size_t sets = static_cast<size_t>(regs[2]) + 1;
            return ways * partitions * line_size * sets;
        }
    }
#endif
    return 16ull * 1024ull * 1024ull;
}

GRAFT_FORCEINLINE bool should_use_segmented_csc(uint32_t num_vertices) {
    size_t l3 = detect_l3_cache_bytes();
    return static_cast<size_t>(num_vertices) * sizeof(float) > (l3 * 3u) / 4u;
}

// ----------------------------------------------------------------------------
// Primitivas atómicas, bits y AVX2 portables (x86-64)
// ----------------------------------------------------------------------------

GRAFT_FORCEINLINE bool cas_i32(int32_t* ptr, int32_t expected, int32_t desired) {
#if defined(_MSC_VER)
    return _InterlockedCompareExchange(
        reinterpret_cast<volatile long*>(ptr),
        static_cast<long>(desired),
        static_cast<long>(expected)) == static_cast<long>(expected);
#else
    return __sync_bool_compare_and_swap(ptr, expected, desired);
#endif
}

GRAFT_FORCEINLINE uint32_t atomic_fetch_add_u32(uint32_t* ptr, uint32_t val) {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_InterlockedExchangeAdd(
        reinterpret_cast<volatile long*>(ptr),
        static_cast<long>(val)));
#else
    return __sync_fetch_and_add(ptr, val);
#endif
}

GRAFT_FORCEINLINE void atomic_or_u64(uint64_t* ptr, uint64_t mask) {
#if defined(_MSC_VER)
    _InterlockedOr64(reinterpret_cast<volatile long long*>(ptr), static_cast<long long>(mask));
#else
    __sync_fetch_and_or(ptr, mask);
#endif
}

GRAFT_FORCEINLINE void atomic_add_f32(float* ptr, float val) {
    uint32_t old_bits, new_bits;
    do {
        std::memcpy(&old_bits, ptr, sizeof(float));
        float f;
        std::memcpy(&f, &old_bits, sizeof(float));
        f += val;
        std::memcpy(&new_bits, &f, sizeof(float));
#if defined(_MSC_VER)
    } while (_InterlockedCompareExchange(
        reinterpret_cast<volatile long*>(ptr),
        static_cast<long>(new_bits),
        static_cast<long>(old_bits)) != static_cast<long>(old_bits));
#else
    } while (!__sync_bool_compare_and_swap(
        reinterpret_cast<uint32_t*>(ptr), old_bits, new_bits));
#endif
}

GRAFT_FORCEINLINE bool atomic_min(int32_t* ptr, int32_t val) {
    int32_t cur = *ptr;
    while (val < cur) {
        if (cas_i32(ptr, cur, val)) return true;
        cur = *ptr;
    }
    return false;
}

GRAFT_FORCEINLINE bool atomic_min(uint32_t* ptr, uint32_t val) {
    uint32_t cur = *ptr;
    while (val < cur) {
#if defined(_MSC_VER)
        long prev = _InterlockedCompareExchange(
            reinterpret_cast<volatile long*>(ptr),
            static_cast<long>(val),
            static_cast<long>(cur));
        if (static_cast<uint32_t>(prev) == cur) return true;
        cur = static_cast<uint32_t>(prev);
#else
        if (__sync_bool_compare_and_swap(ptr, cur, val)) return true;
        cur = *ptr;
#endif
    }
    return false;
}

GRAFT_FORCEINLINE bool atomic_min(int64_t* ptr, int64_t val) {
    int64_t cur = *ptr;
    while (val < cur) {
#if defined(_MSC_VER)
        long long prev = _InterlockedCompareExchange64(
            reinterpret_cast<volatile long long*>(ptr),
            static_cast<long long>(val),
            static_cast<long long>(cur));
        if (static_cast<int64_t>(prev) == cur) return true;
        cur = static_cast<int64_t>(prev);
#else
        if (__sync_bool_compare_and_swap(ptr, cur, val)) return true;
        cur = *ptr;
#endif
    }
    return false;
}

GRAFT_FORCEINLINE bool atomic_min(float* ptr, float val) {
    uint32_t old_bits, new_bits;
    std::memcpy(&new_bits, &val, sizeof(float));
    while (true) {
        std::memcpy(&old_bits, ptr, sizeof(float));
        float cur;
        std::memcpy(&cur, &old_bits, sizeof(float));
        if (!(val < cur)) return false;
#if defined(_MSC_VER)
        if (_InterlockedCompareExchange(
            reinterpret_cast<volatile long*>(ptr),
            static_cast<long>(new_bits),
            static_cast<long>(old_bits)) == static_cast<long>(old_bits)) return true;
#else
        if (__sync_bool_compare_and_swap(
            reinterpret_cast<uint32_t*>(ptr), old_bits, new_bits)) return true;
#endif
    }
}

GRAFT_FORCEINLINE bool atomic_min(double* ptr, double val) {
    uint64_t old_bits, new_bits;
    std::memcpy(&new_bits, &val, sizeof(double));
    while (true) {
        std::memcpy(&old_bits, ptr, sizeof(double));
        double cur;
        std::memcpy(&cur, &old_bits, sizeof(double));
        if (!(val < cur)) return false;
#if defined(_MSC_VER)
        if (_InterlockedCompareExchange64(
            reinterpret_cast<volatile long long*>(ptr),
            static_cast<long long>(new_bits),
            static_cast<long long>(old_bits)) == static_cast<long long>(old_bits)) return true;
#else
        if (__sync_bool_compare_and_swap(
            reinterpret_cast<uint64_t*>(ptr), old_bits, new_bits)) return true;
#endif
    }
}

GRAFT_FORCEINLINE uint32_t popcnt64(uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

GRAFT_FORCEINLINE uint32_t ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

GRAFT_FORCEINLINE uint32_t ctz32(uint32_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

#if defined(__AVX2__)
GRAFT_FORCEINLINE float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// Comprueba si dos filas de bitsets de `num_u64_words` (múltiplo de 4) tienen algún bit común (AVX2 256-bit)
GRAFT_FORCEINLINE bool bitrow_intersects_avx2(
    const uint64_t* GRAFT_RESTRICT row_a,
    const uint64_t* GRAFT_RESTRICT row_b,
    uint32_t num_u64_words
) {
    uint32_t w = 0;
    for (; w + 3 < num_u64_words; w += 4) {
        __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(row_a + w));
        __m256i vb = _mm256_load_si256(reinterpret_cast<const __m256i*>(row_b + w));
        if (!_mm256_testz_si256(va, vb)) return true;
    }
    for (; w < num_u64_words; ++w) {
        if ((row_a[w] & row_b[w]) != 0) return true;
    }
    return false;
}
#endif

GRAFT_FORCEINLINE int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

GRAFT_FORCEINLINE int thread_id() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// ----------------------------------------------------------------------------
// Arena explícita por bloques encadenados alineados a línea de caché (64B)
// Camino rápido: 1 comparación (bytes > capacity - offset) sin indirección.
// Camino lento: encadena un bloque nuevo sin invalidar punteros ya entregados.
// ----------------------------------------------------------------------------

struct Arena {
    struct Block {
        uint8_t* ptr = nullptr;
        size_t cap = 0;
        Block* next = nullptr;
    };

    static constexpr size_t DEFAULT_GROW_BYTES = 16ull * 1024ull * 1024ull; // 16 MiB

    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    Block* head = nullptr;
    Block* current = nullptr;

    Arena() = default;
    explicit Arena(size_t bytes) { reserve(bytes); }

    ~Arena() {
        free_all_blocks();
    }

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    static void fail_oom(size_t requested_bytes) {
        double mib = static_cast<double>(requested_bytes) / (1024.0 * 1024.0);
        std::fprintf(
            stderr,
            "graft: out of memory al reservar %zu bytes (%.2f MiB) en Arena\n",
            requested_bytes,
            mib
        );
        std::fflush(stderr);
        std::exit(137);
    }

    static void fail_overflow(const char* what, size_t a, size_t b) {
        std::fprintf(
            stderr,
            "graft: overflow de tamaño en Arena (%s: %zu * %zu)\n",
            what,
            a,
            b
        );
        std::fflush(stderr);
        std::exit(137);
    }

    void free_all_blocks() {
        Block* b = head;
        while (b != nullptr) {
            Block* nxt = b->next;
            aligned_free_bytes(b->ptr);
            std::free(b);
            b = nxt;
        }
        head = nullptr;
        current = nullptr;
        base = nullptr;
        capacity = 0;
        offset = 0;
    }

    Block* allocate_block(size_t need_bytes, size_t preferred_bytes) {
        size_t target = (preferred_bytes > need_bytes) ? preferred_bytes : need_bytes;
        void* mem = aligned_alloc_bytes(target, CACHE_LINE);
        if (mem == nullptr && target > need_bytes) {
            // Reintentar con el tamaño exacto solicitado si el crecimiento heurístico no cupo
            target = need_bytes;
            mem = aligned_alloc_bytes(target, CACHE_LINE);
        }
        if (mem == nullptr) {
            fail_oom(need_bytes);
        }
        Block* blk = static_cast<Block*>(std::malloc(sizeof(Block)));
        if (blk == nullptr) {
            aligned_free_bytes(mem);
            fail_oom(sizeof(Block));
        }
        blk->ptr = static_cast<uint8_t*>(mem);
        blk->cap = align_up(target == 0 ? CACHE_LINE : target, CACHE_LINE);
        blk->next = nullptr;
        return blk;
    }

    void reserve(size_t bytes) {
        if (GRAFT_UNLIKELY(bytes > std::numeric_limits<size_t>::max() - CACHE_LINE)) {
            fail_oom(bytes);
        }
        size_t need = align_up(bytes == 0 ? CACHE_LINE : bytes, CACHE_LINE);
        if (head != nullptr && need <= head->cap) {
            reset();
            return;
        }
        free_all_blocks();
        Block* blk = allocate_block(need, need);
        head = blk;
        current = blk;
        base = blk->ptr;
        capacity = blk->cap;
        offset = 0;
    }

    GRAFT_FORCEINLINE void reset() {
        if (head != nullptr) {
            current = head;
            base = head->ptr;
            capacity = head->cap;
        }
        offset = 0;
    }

    void grow_for(size_t need_bytes) {
        // 1. Reusar bloques ya encadenados tras un reset() si alguno tiene capacidad suficiente
        if (current != nullptr) {
            Block* scan = current->next;
            while (scan != nullptr) {
                if (scan->cap >= need_bytes) {
                    current = scan;
                    base = scan->ptr;
                    capacity = scan->cap;
                    offset = 0;
                    return;
                }
                scan = scan->next;
            }
        }

        // 2. Calcular tamaño de crecimiento sin overflow (min 16 MiB, 2x bloque actual, o need_bytes)
        size_t doubled = (capacity <= std::numeric_limits<size_t>::max() / 2)
            ? (capacity * 2)
            : capacity;
        size_t grow_sz = std::max(need_bytes, std::max(DEFAULT_GROW_BYTES, doubled));
        if (grow_sz > std::numeric_limits<size_t>::max() - CACHE_LINE) {
            grow_sz = need_bytes;
        } else {
            grow_sz = align_up(grow_sz, CACHE_LINE);
        }

        Block* blk = allocate_block(need_bytes, grow_sz);
        if (head == nullptr) {
            head = blk;
        } else {
            // Insertar al final de la cadena para no invalidar ningún bloque previo
            Block* tail = current;
            while (tail->next != nullptr) {
                tail = tail->next;
            }
            tail->next = blk;
        }
        current = blk;
        base = blk->ptr;
        capacity = blk->cap;
        offset = 0;
    }

    template <typename T>
    GRAFT_FORCEINLINE T* alloc(size_t count) {
        constexpr size_t max_count = (std::numeric_limits<size_t>::max() - CACHE_LINE) / sizeof(T);
        if (GRAFT_UNLIKELY(count > max_count)) {
            fail_overflow("alloc<T>", count, sizeof(T));
        }
        size_t raw_bytes = count * sizeof(T);
        size_t bytes = align_up(raw_bytes == 0 ? CACHE_LINE : raw_bytes, CACHE_LINE);
        if (GRAFT_UNLIKELY(bytes > capacity - offset)) {
            grow_for(bytes);
        }
        T* ptr = reinterpret_cast<T*>(base + offset);
        offset += bytes;
        return ptr;
    }
};

// ----------------------------------------------------------------------------
// Estructuras de Grafo: CSR, CSC, BitMatrix (auto por densidad) y SegmentedCSC (L2 blocking)
// ----------------------------------------------------------------------------

struct Edge {
    uint32_t u;
    uint32_t v;
};

enum class LayoutKind : uint8_t {
    SparseCSR_CSC = 0,
    DenseBitMatrix = 1,
};

// CSC particionado en segmentos de vértices origen `u` de tamaño `seg_vertices`
// para que contrib[u] quepa 100% en caché L2 durante PageRank/SpMV.
struct SegmentedCSC {
    uint32_t num_segments = 0;
    uint32_t seg_vertices = 0;
    uint32_t num_vertices = 0;
    // Para segmento s y vértice destino v:
    //   aristas entrantes con u en [s*seg_vertices, (s+1)*seg_vertices)
    //   están en seg_col_idx[seg_row_ptr[s * (n+1) + v] .. seg_row_ptr[s * (n+1) + v + 1])
    uint32_t* seg_row_ptr = nullptr;
    uint32_t* seg_col_idx = nullptr;

    SegmentedCSC() = default;
    ~SegmentedCSC() { clear(); }
    SegmentedCSC(const SegmentedCSC&) = delete;
    SegmentedCSC& operator=(const SegmentedCSC&) = delete;

    void clear() {
        aligned_free_bytes(seg_row_ptr);
        aligned_free_bytes(seg_col_idx);
        seg_row_ptr = nullptr;
        seg_col_idx = nullptr;
        num_segments = 0;
        seg_vertices = 0;
        num_vertices = 0;
    }

    bool valid() const { return num_segments > 0 && seg_row_ptr != nullptr; }

    static void build(
        SegmentedCSC& out,
        uint32_t n,
        const uint32_t* in_row,
        const uint32_t* in_col,
        uint32_t block_kb
    ) {
        out.clear();
        const uint32_t verts_per_seg = std::max<uint32_t>(4096u, (block_kb * 1024u) / 4u);
        const uint32_t num_segs = (n + verts_per_seg - 1u) / verts_per_seg;
        if (num_segs <= 1) {
            return; // Cabe entero en un bloque L2: no hace falta segmentar
        }

        const uint32_t m = in_row[n];
        out.num_segments = num_segs;
        out.seg_vertices = verts_per_seg;
        out.num_vertices = n;

        const size_t stride = static_cast<size_t>(n) + 1u;
        out.seg_row_ptr = static_cast<uint32_t*>(aligned_alloc_bytes(static_cast<size_t>(num_segs) * stride * sizeof(uint32_t)));
        out.seg_col_idx = static_cast<uint32_t*>(aligned_alloc_bytes(std::max<size_t>(1, m) * sizeof(uint32_t)));
        std::memset(out.seg_row_ptr, 0, static_cast<size_t>(num_segs) * stride * sizeof(uint32_t));

        // 1. Contar grados por (segmento, v)
        for (uint32_t v = 0; v < n; ++v) {
            for (uint32_t e = in_row[v]; e < in_row[v + 1]; ++e) {
                uint32_t u = in_col[e];
                uint32_t s = u / verts_per_seg;
                out.seg_row_ptr[static_cast<size_t>(s) * stride + v + 1]++;
            }
        }

        // 2. Prefix sum global consecutivo sobre todos los segmentos
        uint32_t running = 0;
        for (uint32_t s = 0; s < num_segs; ++s) {
            uint32_t* rp = out.seg_row_ptr + static_cast<size_t>(s) * stride;
            rp[0] = running;
            for (uint32_t v = 0; v < n; ++v) {
                rp[v + 1] += rp[v];
            }
            running = rp[n];
        }

        // 3. Rellenar col_idx particionado
        uint32_t* cursor = static_cast<uint32_t*>(aligned_alloc_bytes(static_cast<size_t>(num_segs) * stride * sizeof(uint32_t)));
        std::memcpy(cursor, out.seg_row_ptr, static_cast<size_t>(num_segs) * stride * sizeof(uint32_t));
        for (uint32_t v = 0; v < n; ++v) {
            for (uint32_t e = in_row[v]; e < in_row[v + 1]; ++e) {
                uint32_t u = in_col[e];
                uint32_t s = u / verts_per_seg;
                uint32_t pos = cursor[static_cast<size_t>(s) * stride + v]++;
                out.seg_col_idx[pos] = u;
            }
        }
        aligned_free_bytes(cursor);
    }
};

struct Graph {
    uint32_t num_vertices = 0;
    uint32_t num_edges = 0;
    bool directed = false;
    double density = 0.0;
    LayoutKind layout_kind = LayoutKind::SparseCSR_CSC;

    // CSR (salientes: u -> v)
    const uint32_t* GRAFT_RESTRICT out_row_ptr = nullptr;
    const uint32_t* GRAFT_RESTRICT out_col_idx = nullptr;

    // CSC (entrantes: v <- u). Para grafos no dirigidos apunta al mismo CSR.
    const uint32_t* GRAFT_RESTRICT in_row_ptr = nullptr;
    const uint32_t* GRAFT_RESTRICT in_col_idx = nullptr;

    // Pesos opcionales para grafos ponderados (`Graph<T>` / `DiGraph<T>`)
    const void* GRAFT_RESTRICT out_weights = nullptr;
    const void* GRAFT_RESTRICT in_weights = nullptr;

    // BitMatrix entrante (construida automáticamente si densidad >= umbral y |V| <= 16384)
    // Cada fila tiene `bit_row_words` uint64_t (múltiplo de 4 = 256 bits para AVX2 alineado).
    const uint64_t* GRAFT_RESTRICT in_bitmatrix = nullptr;
    uint32_t bit_row_words = 0;

    // CSC segmentado opcional para L2 cache blocking (`tile = src_range`)
    const SegmentedCSC* seg_csc = nullptr;

    template <typename W>
    GRAFT_FORCEINLINE W out_weight(uint32_t edge_idx) const {
        return static_cast<const W*>(out_weights)[edge_idx];
    }

    template <typename W>
    GRAFT_FORCEINLINE W in_weight(uint32_t edge_idx) const {
        return static_cast<const W*>(in_weights)[edge_idx];
    }

    GRAFT_FORCEINLINE uint32_t out_degree(uint32_t v) const {
        return out_row_ptr[v + 1] - out_row_ptr[v];
    }

    GRAFT_FORCEINLINE uint32_t in_degree(uint32_t v) const {
        return in_row_ptr[v + 1] - in_row_ptr[v];
    }

    GRAFT_FORCEINLINE uint32_t degree(uint32_t v) const {
        return out_degree(v);
    }

    GRAFT_FORCEINLINE bool has_bitmatrix() const {
        return in_bitmatrix != nullptr && bit_row_words > 0;
    }
};

struct OwnedGraph {
    uint32_t num_vertices = 0;
    uint32_t num_edges = 0;
    bool directed = false;
    double density = 0.0;
    LayoutKind layout_kind = LayoutKind::SparseCSR_CSC;

    uint32_t* out_row_ptr = nullptr;
    uint32_t* out_col_idx = nullptr;
    uint32_t* in_row_ptr = nullptr;
    uint32_t* in_col_idx = nullptr;

    uint64_t* in_bitmatrix = nullptr;
    uint32_t bit_row_words = 0;

    SegmentedCSC seg_csc;

    OwnedGraph() = default;
    ~OwnedGraph() {
        aligned_free_bytes(out_row_ptr);
        aligned_free_bytes(out_col_idx);
        if (directed) {
            aligned_free_bytes(in_row_ptr);
            aligned_free_bytes(in_col_idx);
        }
        aligned_free_bytes(in_bitmatrix);
    }
    OwnedGraph(const OwnedGraph&) = delete;
    OwnedGraph& operator=(const OwnedGraph&) = delete;

    Graph view() const {
        Graph g;
        g.num_vertices = num_vertices;
        g.num_edges = num_edges;
        g.directed = directed;
        g.density = density;
        g.layout_kind = layout_kind;
        g.out_row_ptr = out_row_ptr;
        g.out_col_idx = out_col_idx;
        g.in_row_ptr = directed ? in_row_ptr : out_row_ptr;
        g.in_col_idx = directed ? in_col_idx : out_col_idx;
        g.in_bitmatrix = in_bitmatrix;
        g.bit_row_words = bit_row_words;
        g.seg_csc = seg_csc.valid() ? &seg_csc : nullptr;
        return g;
    }

    void build_segmented_csc(uint32_t block_kb) {
        const uint32_t* ir = directed ? in_row_ptr : out_row_ptr;
        const uint32_t* ic = directed ? in_col_idx : out_col_idx;
        SegmentedCSC::build(seg_csc, num_vertices, ir, ic, block_kb);
    }

    static void build(
        OwnedGraph& og,
        uint32_t n,
        const Edge* edges,
        size_t m,
        bool is_directed,
        bool enable_auto_bitmatrix = true
    ) {
        og.num_vertices = n;
        og.directed = is_directed;
        const size_t total_dir_edges = is_directed ? m : m * 2;
        og.num_edges = static_cast<uint32_t>(total_dir_edges);
        og.density = (n > 1)
            ? static_cast<double>(total_dir_edges) / (static_cast<double>(n) * static_cast<double>(n))
            : 0.0;

        og.out_row_ptr = static_cast<uint32_t*>(aligned_alloc_bytes((n + 1) * sizeof(uint32_t)));
        og.out_col_idx = static_cast<uint32_t*>(aligned_alloc_bytes(std::max<size_t>(1, total_dir_edges) * sizeof(uint32_t)));
        std::memset(og.out_row_ptr, 0, (n + 1) * sizeof(uint32_t));

        for (size_t i = 0; i < m; ++i) {
            og.out_row_ptr[edges[i].u + 1]++;
            if (!is_directed) {
                og.out_row_ptr[edges[i].v + 1]++;
            }
        }
        for (uint32_t v = 0; v < n; ++v) {
            og.out_row_ptr[v + 1] += og.out_row_ptr[v];
        }

        uint32_t* cursor = static_cast<uint32_t*>(aligned_alloc_bytes((n + 1) * sizeof(uint32_t)));
        std::memcpy(cursor, og.out_row_ptr, (n + 1) * sizeof(uint32_t));
        for (size_t i = 0; i < m; ++i) {
            uint32_t u = edges[i].u;
            uint32_t v = edges[i].v;
            og.out_col_idx[cursor[u]++] = v;
            if (!is_directed) {
                og.out_col_idx[cursor[v]++] = u;
            }
        }

        if (is_directed) {
            og.in_row_ptr = static_cast<uint32_t*>(aligned_alloc_bytes((n + 1) * sizeof(uint32_t)));
            og.in_col_idx = static_cast<uint32_t*>(aligned_alloc_bytes(std::max<size_t>(1, m) * sizeof(uint32_t)));
            std::memset(og.in_row_ptr, 0, (n + 1) * sizeof(uint32_t));
            for (size_t i = 0; i < m; ++i) {
                og.in_row_ptr[edges[i].v + 1]++;
            }
            for (uint32_t v = 0; v < n; ++v) {
                og.in_row_ptr[v + 1] += og.in_row_ptr[v];
            }
            std::memcpy(cursor, og.in_row_ptr, (n + 1) * sizeof(uint32_t));
            for (size_t i = 0; i < m; ++i) {
                og.in_col_idx[cursor[edges[i].v]++] = edges[i].u;
            }
        } else {
            og.in_row_ptr = og.out_row_ptr;
            og.in_col_idx = og.out_col_idx;
        }
        aligned_free_bytes(cursor);

        // Auto-selección de BitMatrix cuando densidad >= 10% y cabe en presupuesto razonable (<= 32 MB)
        og.layout_kind = LayoutKind::SparseCSR_CSC;
        if (enable_auto_bitmatrix && og.density >= 0.10 && n <= 16384u) {
            uint32_t raw_words = (n + 63u) >> 6;
            uint32_t padded_words = (raw_words + 3u) & ~3u; // múltiplo de 4 uint64_t = 256 bits (AVX2)
            og.bit_row_words = padded_words;
            size_t total_words = static_cast<size_t>(n) * static_cast<size_t>(padded_words);
            og.in_bitmatrix = static_cast<uint64_t*>(aligned_alloc_bytes(total_words * sizeof(uint64_t), CACHE_LINE));
            std::memset(og.in_bitmatrix, 0, total_words * sizeof(uint64_t));

            const uint32_t* ir = og.directed ? og.in_row_ptr : og.out_row_ptr;
            const uint32_t* ic = og.directed ? og.in_col_idx : og.out_col_idx;
            for (uint32_t v = 0; v < n; ++v) {
                uint64_t* row = og.in_bitmatrix + static_cast<size_t>(v) * padded_words;
                for (uint32_t e = ir[v]; e < ir[v + 1]; ++e) {
                    uint32_t u = ic[e];
                    row[u >> 6] |= (1ull << (u & 63u));
                }
            }
            og.layout_kind = LayoutKind::DenseBitMatrix;
        }
    }

    // Ordena listas de adyacencia (requisito para intersect_count AVX2 sobre CSR)
    void sort_adjacency() {
        for (uint32_t v = 0; v < num_vertices; ++v) {
            std::sort(out_col_idx + out_row_ptr[v], out_col_idx + out_row_ptr[v + 1]);
        }
        if (directed && in_col_idx) {
            for (uint32_t v = 0; v < num_vertices; ++v) {
                std::sort(in_col_idx + in_row_ptr[v], in_col_idx + in_row_ptr[v + 1]);
            }
        }
    }
};

// ----------------------------------------------------------------------------
// Grafos ponderados CSR/CSC (`Graph<T>` / `DiGraph<T>`) e intersección AVX2
// ----------------------------------------------------------------------------

template <typename W>
struct WeightedEdge {
    uint32_t u;
    uint32_t v;
    W w;
};

template <typename W>
struct OwnedWeightedGraph {
    uint32_t num_vertices = 0;
    uint32_t num_edges = 0;
    bool directed = false;
    double density = 0.0;

    uint32_t* out_row_ptr = nullptr;
    uint32_t* out_col_idx = nullptr;
    W* out_weights = nullptr;

    uint32_t* in_row_ptr = nullptr;
    uint32_t* in_col_idx = nullptr;
    W* in_weights = nullptr;

    OwnedWeightedGraph() = default;
    ~OwnedWeightedGraph() {
        aligned_free_bytes(out_row_ptr);
        aligned_free_bytes(out_col_idx);
        aligned_free_bytes(out_weights);
        if (directed) {
            aligned_free_bytes(in_row_ptr);
            aligned_free_bytes(in_col_idx);
            aligned_free_bytes(in_weights);
        }
    }
    OwnedWeightedGraph(const OwnedWeightedGraph&) = delete;
    OwnedWeightedGraph& operator=(const OwnedWeightedGraph&) = delete;

    Graph view() const {
        Graph g;
        g.num_vertices = num_vertices;
        g.num_edges = num_edges;
        g.directed = directed;
        g.density = density;
        g.layout_kind = LayoutKind::SparseCSR_CSC;
        g.out_row_ptr = out_row_ptr;
        g.out_col_idx = out_col_idx;
        g.out_weights = out_weights;
        g.in_row_ptr = directed ? in_row_ptr : out_row_ptr;
        g.in_col_idx = directed ? in_col_idx : out_col_idx;
        g.in_weights = directed ? in_weights : out_weights;
        return g;
    }

    static void build(
        OwnedWeightedGraph<W>& og,
        uint32_t n,
        const WeightedEdge<W>* edges,
        size_t m,
        bool is_directed
    ) {
        og.num_vertices = n;
        og.directed = is_directed;
        const size_t total_dir_edges = is_directed ? m : m * 2;
        og.num_edges = static_cast<uint32_t>(total_dir_edges);
        og.density = (n > 1)
            ? static_cast<double>(total_dir_edges) / (static_cast<double>(n) * static_cast<double>(n))
            : 0.0;

        og.out_row_ptr = static_cast<uint32_t*>(aligned_alloc_bytes((n + 1) * sizeof(uint32_t)));
        og.out_col_idx = static_cast<uint32_t*>(aligned_alloc_bytes(std::max<size_t>(1, total_dir_edges) * sizeof(uint32_t)));
        og.out_weights = static_cast<W*>(aligned_alloc_bytes(std::max<size_t>(1, total_dir_edges) * sizeof(W)));
        std::memset(og.out_row_ptr, 0, (n + 1) * sizeof(uint32_t));

        for (size_t i = 0; i < m; ++i) {
            og.out_row_ptr[edges[i].u + 1]++;
            if (!is_directed) og.out_row_ptr[edges[i].v + 1]++;
        }
        for (uint32_t v = 0; v < n; ++v) og.out_row_ptr[v + 1] += og.out_row_ptr[v];

        uint32_t* cursor = static_cast<uint32_t*>(aligned_alloc_bytes((n + 1) * sizeof(uint32_t)));
        std::memcpy(cursor, og.out_row_ptr, (n + 1) * sizeof(uint32_t));
        for (size_t i = 0; i < m; ++i) {
            uint32_t u = edges[i].u;
            uint32_t v = edges[i].v;
            W w = edges[i].w;
            uint32_t pos = cursor[u]++;
            og.out_col_idx[pos] = v;
            og.out_weights[pos] = w;
            if (!is_directed) {
                uint32_t pos2 = cursor[v]++;
                og.out_col_idx[pos2] = u;
                og.out_weights[pos2] = w;
            }
        }

        if (is_directed) {
            og.in_row_ptr = static_cast<uint32_t*>(aligned_alloc_bytes((n + 1) * sizeof(uint32_t)));
            og.in_col_idx = static_cast<uint32_t*>(aligned_alloc_bytes(std::max<size_t>(1, m) * sizeof(uint32_t)));
            og.in_weights = static_cast<W*>(aligned_alloc_bytes(std::max<size_t>(1, m) * sizeof(W)));
            std::memset(og.in_row_ptr, 0, (n + 1) * sizeof(uint32_t));
            for (size_t i = 0; i < m; ++i) og.in_row_ptr[edges[i].v + 1]++;
            for (uint32_t v = 0; v < n; ++v) og.in_row_ptr[v + 1] += og.in_row_ptr[v];
            std::memcpy(cursor, og.in_row_ptr, (n + 1) * sizeof(uint32_t));
            for (size_t i = 0; i < m; ++i) {
                uint32_t pos = cursor[edges[i].v]++;
                og.in_col_idx[pos] = edges[i].u;
                og.in_weights[pos] = edges[i].w;
            }
        }
        aligned_free_bytes(cursor);
    }
};

// Intersección vectorizada AVX2 de listas ordenadas de vecinos (Triangle Counting / Cliques)
GRAFT_FORCEINLINE uint32_t intersect_sorted_u32_avx2(
    const uint32_t* GRAFT_RESTRICT a,
    uint32_t len_a,
    const uint32_t* GRAFT_RESTRICT b,
    uint32_t len_b
) {
    if (len_a == 0 || len_b == 0) return 0;
    if (len_a > len_b) {
        std::swap(a, b);
        std::swap(len_a, len_b);
    }
    uint32_t count = 0;
    uint32_t i = 0, j = 0;

#if defined(__AVX2__)
    // Para cada elemento de la lista más corta, comparamos bloques de 8 en la lista más larga
    while (i < len_a && j + 7 < len_b) {
        uint32_t va = a[i];
        if (b[j + 7] < va) {
            j += 8;
            continue;
        }
        if (va < b[j]) {
            ++i;
            continue;
        }
        __m256i v_key = _mm256_set1_epi32(static_cast<int32_t>(va));
        __m256i v_blk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j));
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_key, v_blk)));
        if (mask != 0) ++count;
        ++i;
    }
#endif

    while (i < len_a && j < len_b) {
        uint32_t va = a[i];
        uint32_t vb = b[j];
        if (va == vb) {
            ++count;
            ++i;
            ++j;
        } else if (va < vb) {
            ++i;
        } else {
            ++j;
        }
    }
    return count;
}

GRAFT_FORCEINLINE uint32_t intersect_count(const Graph& g, uint32_t u, uint32_t v) {
    if (g.has_bitmatrix()) {
        const uint64_t* GRAFT_RESTRICT ra = g.in_bitmatrix + static_cast<size_t>(u) * g.bit_row_words;
        const uint64_t* GRAFT_RESTRICT rb = g.in_bitmatrix + static_cast<size_t>(v) * g.bit_row_words;
        uint32_t count = 0;
        for (uint32_t w = 0; w < g.bit_row_words; ++w) {
            count += popcnt64(ra[w] & rb[w]);
        }
        return count;
    }
    const uint32_t sa = g.out_row_ptr[u];
    const uint32_t ea = g.out_row_ptr[u + 1];
    const uint32_t sb = g.out_row_ptr[v];
    const uint32_t eb = g.out_row_ptr[v + 1];
    return intersect_sorted_u32_avx2(g.out_col_idx + sa, ea - sa, g.out_col_idx + sb, eb - sb);
}

// ----------------------------------------------------------------------------
// Bitset (rellenado a múltiplo de 4 palabras = 256 bits para AVX2) y VSet dual
// ----------------------------------------------------------------------------

struct Bitset {
    uint64_t* GRAFT_RESTRICT words = nullptr;
    uint32_t num_bits = 0;
    uint32_t num_words = 0;
    uint32_t padded_words = 0;

    void init(Arena& arena, uint32_t n) {
        num_bits = n;
        num_words = (n + 63u) >> 6;
        padded_words = (num_words + 3u) & ~3u;
        words = arena.alloc<uint64_t>(std::max<uint32_t>(4u, padded_words));
        clear();
    }

    GRAFT_FORCEINLINE void clear() {
        std::memset(words, 0, static_cast<size_t>(padded_words) * sizeof(uint64_t));
    }

    GRAFT_FORCEINLINE void set(uint32_t v) {
        words[v >> 6] |= (uint64_t(1) << (v & 63u));
    }

    GRAFT_FORCEINLINE void set_atomic(uint32_t v) {
        uint64_t mask = uint64_t(1) << (v & 63u);
        if ((words[v >> 6] & mask) == 0) {
            atomic_or_u64(&words[v >> 6], mask);
        }
    }

    GRAFT_FORCEINLINE bool test(uint32_t v) const {
        return (words[v >> 6] & (uint64_t(1) << (v & 63u))) != 0;
    }
};

struct VSet {
    uint32_t* GRAFT_RESTRICT sparse = nullptr;
    uint32_t count = 0;
    uint32_t capacity = 0;
    Bitset dense;
    bool is_dense = false;

    void init(Arena& arena, uint32_t n) {
        capacity = n;
        count = 0;
        is_dense = false;
        sparse = arena.alloc<uint32_t>(std::max<uint32_t>(1u, n));
        dense.init(arena, n);
    }

    GRAFT_FORCEINLINE bool empty() const { return count == 0; }
    GRAFT_FORCEINLINE uint32_t size() const { return count; }

    GRAFT_FORCEINLINE void clear() {
        if (is_dense) {
            dense.clear();
        }
        count = 0;
        is_dense = false;
    }

    GRAFT_FORCEINLINE void push_sparse(uint32_t v) {
        sparse[count++] = v;
    }

    void to_dense() {
        if (is_dense) return;
        dense.clear();
        for (uint32_t i = 0; i < count; ++i) {
            dense.set(sparse[i]);
        }
        is_dense = true;
    }

    void to_sparse() {
        if (!is_dense) return;
        uint32_t out = 0;
        for (uint32_t w = 0; w < dense.num_words; ++w) {
            uint64_t bits = dense.words[w];
            while (bits != 0) {
                uint32_t tz = ctz64(bits);
                sparse[out++] = (w << 6) | tz;
                bits &= (bits - 1);
            }
        }
        count = out;
        dense.clear();
        is_dense = false;
    }

    GRAFT_FORCEINLINE void swap_with(VSet& other) {
        std::swap(sparse, other.sparse);
        std::swap(count, other.count);
        std::swap(capacity, other.capacity);
        std::swap(dense, other.dense);
        std::swap(is_dense, other.is_dense);
    }
};

// ----------------------------------------------------------------------------
// Primitivas Algorítmicas Generales (v0.4): Mat<T>, AVX2 argmin, relax_min,
// top-k en Arena plana y utilidades combinatorias sin allocaciones ocultas.
// ----------------------------------------------------------------------------

template <typename T>
struct Mat {
    T* GRAFT_RESTRICT data = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;

    GRAFT_FORCEINLINE T& operator()(int64_t r, int64_t c) const {
        return data[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)];
    }

    GRAFT_FORCEINLINE T* row(int64_t r) const {
        return data + static_cast<size_t>(r) * static_cast<size_t>(cols);
    }
};

template <typename T>
GRAFT_FORCEINLINE Mat<T> alloc_mat(Arena& arena, uint32_t rows, uint32_t cols) {
    size_t r = static_cast<size_t>(rows);
    size_t c = static_cast<size_t>(cols);
    if (GRAFT_UNLIKELY(r > 0 && c > std::numeric_limits<size_t>::max() / r)) {
        Arena::fail_overflow("alloc_mat", r, c);
    }
    size_t total = r * c;
    Mat<T> m;
    m.rows = rows;
    m.cols = cols;
    m.data = arena.alloc<T>(total == 0 ? 1u : total);
    return m;
}

// ----------------------------------------------------------------------------
// FixedHeap<K, V, IsMax> en Arena (v0.5): cola de prioridad binaria SoA
// Cero mallocs/std::vector; claves contiguas en keys[] para mejor localidad L1.
// ----------------------------------------------------------------------------

template <typename K, typename V, bool IsMax = false>
struct FixedHeap {
    K* GRAFT_RESTRICT keys = nullptr;
    V* GRAFT_RESTRICT vals = nullptr;
    uint32_t cap = 0;
    uint32_t sz = 0;

    GRAFT_FORCEINLINE static bool better(K a, K b) {
        if constexpr (IsMax) {
            return a > b;
        } else {
            return a < b;
        }
    }

    GRAFT_FORCEINLINE bool empty() const { return sz == 0; }
    GRAFT_FORCEINLINE uint32_t size() const { return sz; }
    GRAFT_FORCEINLINE void clear() { sz = 0; }

    GRAFT_FORCEINLINE K top_key() const { return keys[0]; }
    GRAFT_FORCEINLINE V top_val() const { return vals[0]; }

    GRAFT_FORCEINLINE void push(K key, V val) {
        if (GRAFT_UNLIKELY(sz >= cap)) {
            std::fprintf(stderr, "graft: overflow de capacidad en FixedHeap (cap=%u)\n", cap);
            std::exit(137);
        }
        uint32_t i = sz++;
        while (i > 0) {
            uint32_t p = (i - 1u) >> 1;
            if (!better(key, keys[p])) break;
            keys[i] = keys[p];
            vals[i] = vals[p];
            i = p;
        }
        keys[i] = key;
        vals[i] = val;
    }

    GRAFT_FORCEINLINE void pop() {
        if (GRAFT_UNLIKELY(sz == 0)) return;
        --sz;
        if (sz == 0) return;
        K last_k = keys[sz];
        V last_v = vals[sz];
        uint32_t i = 0;
        while (true) {
            uint32_t l = (i << 1) + 1u;
            if (l >= sz) break;
            uint32_t r = l + 1u;
            uint32_t best = (r < sz && better(keys[r], keys[l])) ? r : l;
            if (!better(keys[best], last_k)) break;
            keys[i] = keys[best];
            vals[i] = vals[best];
            i = best;
        }
        keys[i] = last_k;
        vals[i] = last_v;
    }
};

template <typename K, typename V, bool IsMax = false>
GRAFT_FORCEINLINE FixedHeap<K, V, IsMax> alloc_heap(Arena& arena, uint32_t capacity) {
    FixedHeap<K, V, IsMax> h;
    h.cap = capacity;
    h.sz = 0;
    uint32_t alloc_cap = capacity == 0 ? 1u : capacity;
    h.keys = arena.alloc<K>(alloc_cap);
    h.vals = arena.alloc<V>(alloc_cap);
    return h;
}

// AVX2 4-wide f64 argmin (branchless cuando key[visitado] == +INF o máscara 0/1)
GRAFT_FORCEINLINE void argmin_masked_f64(
    const double* GRAFT_RESTRICT key,
    const uint8_t* GRAFT_RESTRICT mask,
    int32_t start,
    int32_t end,
    uint8_t mask_eq,
    int32_t& out_idx,
    double& out_val
) {
    int32_t best_i = -1;
    double best_v = 1e300;
    int32_t j = start;

#if defined(__AVX2__)
    const __m256d vinf = _mm256_set1_pd(1e300);
    __m256d vbest = vinf;
    __m256d vidx_d = _mm256_set1_pd(-1.0);
    __m256d vcur_d = _mm256_setr_pd(
        static_cast<double>(j),
        static_cast<double>(j + 1),
        static_cast<double>(j + 2),
        static_cast<double>(j + 3));
    const __m256d vstep_d = _mm256_set1_pd(4.0);
    const uint32_t skip_word = (mask_eq == 0) ? 0x01010101u : 0x00000000u;

    // Lookup table de 16 entradas (4 bits de máscara -> 4 lanes double all-1 / all-0)
    alignas(32) static constexpr uint64_t mask_lut[16][4] = {
        {0,0,0,0}, {~0ull,0,0,0}, {0,~0ull,0,0}, {~0ull,~0ull,0,0},
        {0,0,~0ull,0}, {~0ull,0,~0ull,0}, {0,~0ull,~0ull,0}, {~0ull,~0ull,~0ull,0},
        {0,0,0,~0ull}, {~0ull,0,0,~0ull}, {0,~0ull,0,~0ull}, {~0ull,~0ull,0,~0ull},
        {0,0,~0ull,~0ull}, {~0ull,0,~0ull,~0ull}, {0,~0ull,~0ull,~0ull}, {~0ull,~0ull,~0ull,~0ull},
    };

    for (; j + 3 < end; j += 4) {
        if (mask != nullptr) {
            uint32_t m4;
            std::memcpy(&m4, mask + j, 4);
            if (m4 == skip_word) {
                vcur_d = _mm256_add_pd(vcur_d, vstep_d);
                continue;
            }
            __m256d vk = _mm256_loadu_pd(key + j);
            if (m4 != 0u && mask_eq == 0) {
                // Convertir los 4 bytes 0/1 en 4 bits de vértices activos (0 => activo)
                // m4 bytes: b0=bit0, b1=bit8, b2=bit16, b3=bit24 -> empaquetar con multiplicación mágica
                uint32_t vis_bits = ((m4 & 0x01010101u) * 0x01020408u) >> 24;
                uint32_t act_bits = (~vis_bits) & 0xFu;
                __m256d amask = _mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i*>(mask_lut[act_bits])));
                vk = _mm256_blendv_pd(vinf, vk, amask);
            }
            __m256d lt = _mm256_cmp_pd(vk, vbest, _CMP_LT_OQ);
            vbest = _mm256_blendv_pd(vbest, vk, lt);
            vidx_d = _mm256_blendv_pd(vidx_d, vcur_d, lt);
        } else {
            __m256d vk = _mm256_loadu_pd(key + j);
            __m256d lt = _mm256_cmp_pd(vk, vbest, _CMP_LT_OQ);
            vbest = _mm256_blendv_pd(vbest, vk, lt);
            vidx_d = _mm256_blendv_pd(vidx_d, vcur_d, lt);
        }
        vcur_d = _mm256_add_pd(vcur_d, vstep_d);
    }
    alignas(32) double bb[4], id[4];
    _mm256_store_pd(bb, vbest);
    _mm256_store_pd(id, vidx_d);
    for (int k = 0; k < 4; ++k) {
        int32_t ci = static_cast<int32_t>(id[k]);
        if (ci != -1 && bb[k] < best_v) {
            best_v = bb[k];
            best_i = ci;
        }
    }
#endif

    for (; j < end; ++j) {
        if (mask != nullptr && mask[j] != mask_eq) continue;
        if (key[j] < best_v) {
            best_v = key[j];
            best_i = j;
        }
    }
    out_idx = best_i;
    out_val = best_v;
}

// AVX2 4-wide f64 relax_min secuencial branchless sobre fila de matriz i32 + potencial pi[v]
GRAFT_FORCEINLINE void relax_min_mat_pi_f64_avx2(
    const int32_t* GRAFT_RESTRICT w_row,
    const double* GRAFT_RESTRICT pi,
    const uint8_t* GRAFT_RESTRICT mask,
    uint8_t mask_eq,
    double piu,
    double* GRAFT_RESTRICT key,
    int32_t* GRAFT_RESTRICT par,
    int32_t tag_val,
    int32_t start,
    int32_t end
) {
    int32_t v = start;
#if defined(__AVX2__)
    const uint32_t skip_word = (mask_eq == 0) ? 0x01010101u : 0x00000000u;
    const __m256d vpiu = _mm256_set1_pd(piu);
    for (; v + 3 < end; v += 4) {
        uint32_t act_bits = 0xFu;
        if (mask != nullptr) {
            uint32_t m4;
            std::memcpy(&m4, mask + v, 4);
            if (m4 == skip_word) continue;
            if (mask_eq == 0) {
                uint32_t vis_bits = ((m4 & 0x01010101u) * 0x01020408u) >> 24;
                act_bits = (~vis_bits) & 0xFu;
            }
        }
        __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + v));
        __m256d wd = _mm256_cvtepi32_pd(wi);
        __m256d pv = _mm256_loadu_pd(pi + v);
        __m256d wp = _mm256_add_pd(wd, _mm256_add_pd(vpiu, pv));
        __m256d kv = _mm256_loadu_pd(key + v);
        uint32_t upd = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_cmp_pd(wp, kv, _CMP_LT_OQ))) & act_bits;
        if (GRAFT_UNLIKELY(upd != 0u)) {
            alignas(32) double wbuf[4];
            _mm256_store_pd(wbuf, wp);
            if (upd & 1u) { key[v + 0] = wbuf[0]; if (par) par[v + 0] = tag_val; }
            if (upd & 2u) { key[v + 1] = wbuf[1]; if (par) par[v + 1] = tag_val; }
            if (upd & 4u) { key[v + 2] = wbuf[2]; if (par) par[v + 2] = tag_val; }
            if (upd & 8u) { key[v + 3] = wbuf[3]; if (par) par[v + 3] = tag_val; }
        }
    }
#endif
    for (; v < end; ++v) {
        if (mask != nullptr && mask[v] != mask_eq) continue;
        double wp = static_cast<double>(w_row[v]) + piu + pi[v];
        if (wp < key[v]) {
            key[v] = wp;
            if (par) par[v] = tag_val;
        }
    }
}

// Selección rápida top-k en memoria plana prealocada (cero std::vector)
GRAFT_FORCEINLINE void topk_i32_row(
    const int32_t* GRAFT_RESTRICT row,
    int32_t n,
    int32_t skip_v,
    int32_t k,
    int32_t* GRAFT_RESTRICT out_idx,
    uint64_t* GRAFT_RESTRICT scratch_pairs
) {
    int32_t cnt = 0;
    for (int32_t j = 0; j < n; ++j) {
        if (j == skip_v) continue;
        // Empaquetado sin signo: (dist << 32) | j -> ordenación de enteros 64b ultra-rápida!
        scratch_pairs[cnt++] = (static_cast<uint64_t>(static_cast<uint32_t>(row[j])) << 32) | static_cast<uint32_t>(j);
    }
    if (k < cnt) {
        std::nth_element(scratch_pairs, scratch_pairs + k, scratch_pairs + cnt);
    }
    int32_t lim = (k < cnt) ? k : cnt;
    std::sort(scratch_pairs, scratch_pairs + lim);
    for (int32_t t = 0; t < lim; ++t) {
        out_idx[t] = static_cast<int32_t>(scratch_pairs[t] & 0xFFFFFFFFu);
    }
}

GRAFT_FORCEINLINE void topk_f64_row(
    const double* GRAFT_RESTRICT vals,
    int32_t n,
    int32_t skip_v,
    int32_t k,
    int32_t* GRAFT_RESTRICT out_idx,
    std::pair<double, int32_t>* GRAFT_RESTRICT scratch_pairs
) {
    int32_t cnt = 0;
    for (int32_t j = 0; j < n; ++j) {
        if (j == skip_v) continue;
        scratch_pairs[cnt++] = {vals[j], j};
    }
    if (k < cnt) {
        std::nth_element(scratch_pairs, scratch_pairs + k, scratch_pairs + cnt,
            [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    int32_t lim = (k < cnt) ? k : cnt;
    std::sort(scratch_pairs, scratch_pairs + lim,
        [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int32_t t = 0; t < lim; ++t) {
        out_idx[t] = scratch_pairs[t].second;
    }
}

} // namespace graft
