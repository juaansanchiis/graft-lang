// ============================================================================
// Referencia Rust 2021 para Fase 3 (Malla 2D, Aleatorio, Small-World, Densos)
// Compilar con: rustc --edition 2021 -C opt-level=3 -C target-cpu=native
// Incluye un Thread Pool persistente (8 hilos, barrera atómica) sin crates
// externas para que Rust paralelo compita en igualdad de condiciones con OpenMP.
// ============================================================================

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// ----------------------------------------------------------------------------
// Generadores deterministas SplitMix64 (idénticos a bench/graph_gen.hpp)
// ----------------------------------------------------------------------------

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    #[inline]
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_u32(&mut self, bound: u32) -> u32 {
        (self.next() % (bound as u64)) as u32
    }
}

fn gen_grid2d_edges(side: u32, directed: bool) -> Vec<(u32, u32)> {
    let approx = (side as usize) * (side as usize) * if directed { 4 } else { 2 };
    let mut edges = Vec::with_capacity(approx);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let v = u + 1;
                edges.push((u, v));
                if directed {
                    edges.push((v, u));
                }
            }
            if r + 1 < side {
                let v = u + side;
                edges.push((u, v));
                if directed {
                    edges.push((v, u));
                }
            }
        }
    }
    edges
}

fn gen_random_edges(n: u32, avg_deg: u32, directed: bool, seed: u64) -> Vec<(u32, u32)> {
    let mut rng = SplitMix64::new(seed);
    let target_m = if directed {
        (n as usize) * (avg_deg as usize)
    } else {
        ((n as usize) * (avg_deg as usize)) / 2
    };
    let mut edges = Vec::with_capacity(target_m);
    for i in 0..n {
        edges.push((i, (i + 1) % n));
    }
    while edges.len() < target_m {
        let u = rng.next_u32(n);
        let v = rng.next_u32(n);
        if u != v {
            edges.push((u, v));
        }
    }
    edges
}

fn gen_small_world_edges(n: u32, avg_deg: u32, directed: bool, seed: u64) -> Vec<(u32, u32)> {
    let mut rng = SplitMix64::new(seed);
    let target_m = if directed {
        (n as usize) * (avg_deg as usize)
    } else {
        ((n as usize) * (avg_deg as usize)) / 2
    };
    let mut edges = Vec::with_capacity(target_m);
    for i in 0..n {
        edges.push((i, (i + 1) % n));
        if n > 2 {
            edges.push((i, (i + 2) % n));
        }
    }
    while edges.len() < target_m {
        let u = rng.next_u32(n);
        let a = rng.next_u32(n);
        let b = rng.next_u32(n);
        let mut v = if a < b { a } else { b };
        if (rng.next() & 3) == 0 {
            let c = rng.next_u32(n);
            if c < v {
                v = c;
            }
        }
        if u != v {
            edges.push((u, v));
        }
    }
    edges
}

fn gen_dense_edges(n: u32, density_pct: u32, directed: bool, seed: u64) -> Vec<(u32, u32)> {
    let mut rng = SplitMix64::new(seed);
    let mut edges = Vec::with_capacity(
        ((n as usize) * (n as usize) * (density_pct as usize)) / if directed { 100 } else { 200 }
            + (n as usize),
    );
    for i in 0..n {
        edges.push((i, (i + 1) % n));
    }
    for u in 0..n {
        let v_start = if directed { 0 } else { u + 1 };
        for v in v_start..n {
            if u == v || v == (u + 1) % n {
                continue;
            }
            if (rng.next() % 100) < (density_pct as u64) {
                edges.push((u, v));
            }
        }
    }
    edges
}

fn edges_checksum(edges: &[(u32, u32)]) -> u64 {
    let mut h: u64 = 0;
    for &(u, v) in edges {
        h ^= (u as u64).wrapping_mul(0x9e3779b185ebca87)
            ^ (v as u64).wrapping_mul(0xc2b2ae3d27d4eb4f);
        h = h.rotate_left(13);
    }
    h
}

// ----------------------------------------------------------------------------
// Grafo CSR/CSC en Rust
// ----------------------------------------------------------------------------

struct Graph {
    n: usize,
    m_dir: usize,
    out_row: Vec<u32>,
    out_col: Vec<u32>,
    in_row: Vec<u32>,
    in_col: Vec<u32>,
}

impl Graph {
    fn build(n: u32, edges: &[(u32, u32)], directed: bool) -> Self {
        let nu = n as usize;
        let total = if directed { edges.len() } else { edges.len() * 2 };
        let mut out_row = vec![0u32; nu + 1];
        for &(u, v) in edges {
            out_row[u as usize + 1] += 1;
            if !directed {
                out_row[v as usize + 1] += 1;
            }
        }
        for i in 0..nu {
            out_row[i + 1] += out_row[i];
        }
        let mut out_col = vec![0u32; total.max(1)];
        let mut cursor = out_row.clone();
        for &(u, v) in edges {
            let cu = cursor[u as usize] as usize;
            out_col[cu] = v;
            cursor[u as usize] += 1;
            if !directed {
                let cv = cursor[v as usize] as usize;
                out_col[cv] = u;
                cursor[v as usize] += 1;
            }
        }
        let (in_row, in_col) = if directed {
            let mut ir = vec![0u32; nu + 1];
            for &(_, v) in edges {
                ir[v as usize + 1] += 1;
            }
            for i in 0..nu {
                ir[i + 1] += ir[i];
            }
            let mut ic = vec![0u32; edges.len().max(1)];
            let mut cur = ir.clone();
            for &(u, v) in edges {
                let cv = cur[v as usize] as usize;
                ic[cv] = u;
                cur[v as usize] += 1;
            }
            (ir, ic)
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            n: nu,
            m_dir: total,
            out_row,
            out_col,
            in_row,
            in_col,
        }
    }

    #[inline]
    fn out_degree(&self, v: usize) -> u32 {
        self.out_row[v + 1] - self.out_row[v]
    }
}

// ----------------------------------------------------------------------------
// Thread Pool persistente ligero (barrera atómica spin-then-yield, sin crates)
// ----------------------------------------------------------------------------

struct PoolShared {
    num_threads: usize,
    epoch: AtomicUsize,
    done: AtomicUsize,
    shutdown: AtomicUsize,
    task_fn: AtomicUsize,
    task_ctx: AtomicUsize,
}

struct ThreadPool {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl ThreadPool {
    fn new(num_threads: usize) -> Self {
        let shared = Arc::new(PoolShared {
            num_threads,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            shutdown: AtomicUsize::new(0),
            task_fn: AtomicUsize::new(0),
            task_ctx: AtomicUsize::new(0),
        });
        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let sh = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let mut seen_epoch = 0usize;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let cur = sh.epoch.load(Ordering::Acquire);
                        if cur != seen_epoch {
                            seen_epoch = cur;
                            break;
                        }
                        if sh.shutdown.load(Ordering::Relaxed) != 0 {
                            return;
                        }
                        spins += 1;
                        if spins < 2000 {
                            std::hint::spin_loop();
                        } else {
                            thread::yield_now();
                        }
                    }
                    let f_addr = sh.task_fn.load(Ordering::Relaxed);
                    let ctx_addr = sh.task_ctx.load(Ordering::Relaxed);
                    let f: fn(usize, usize, usize) = unsafe { std::mem::transmute(f_addr) };
                    f(tid, sh.num_threads, ctx_addr);
                    sh.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, handles }
    }

    #[inline]
    fn run<F: Fn(usize, usize) + Sync>(&self, f: &F) {
        fn trampoline<F: Fn(usize, usize) + Sync>(tid: usize, nt: usize, ctx: usize) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, nt);
        }
        let nt = self.shared.num_threads;
        if nt <= 1 {
            f(0, 1);
            return;
        }
        let f_ptr = trampoline::<F> as *const () as usize;
        let ctx_ptr = (f as *const F) as usize;
        self.shared.task_fn.store(f_ptr, Ordering::Relaxed);
        self.shared.task_ctx.store(ctx_ptr, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);

        // Hilo 0 (maestro) ejecuta su slice
        f(0, nt);

        // Esperar a los nt-1 workers
        let target = nt - 1;
        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < target {
            spins += 1;
            if spins < 4000 {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(1, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ----------------------------------------------------------------------------
// Referencias BFS (Serie y Paralelo Top-Down con ThreadPool persistente)
// ----------------------------------------------------------------------------

fn bfs_rust_serial(g: &Graph, src: u32, dist: &mut [i32], queue: &mut Vec<u32>) {
    dist.fill(-1);
    queue.clear();
    dist[src as usize] = 0;
    queue.push(src);

    let out_row = &g.out_row;
    let out_col = &g.out_col;
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        let next_d = dist[u] + 1;
        let start = out_row[u] as usize;
        let end = out_row[u + 1] as usize;
        for &v_u32 in &out_col[start..end] {
            let v = v_u32 as usize;
            if dist[v] == -1 {
                dist[v] = next_d;
                queue.push(v_u32);
            }
        }
    }
}

fn bfs_rust_parallel(
    g: &Graph,
    src: u32,
    dist: &[AtomicI32],
    frontier: &mut Vec<u32>,
    next: &mut Vec<u32>,
    local_bufs: &mut [Vec<u32>],
    pool: &ThreadPool,
) {
    for d in dist {
        d.store(-1, Ordering::Relaxed);
    }
    frontier.clear();
    dist[src as usize].store(0, Ordering::Relaxed);
    frontier.push(src);
    let mut level = 0i32;

    let out_row = &g.out_row;
    let out_col = &g.out_col;

    while !frontier.is_empty() {
        next.clear();
        let fsz = frontier.len();
        if fsz < 1024 {
            for &u_u32 in frontier.iter() {
                let u = u_u32 as usize;
                let es = out_row[u] as usize;
                let ee = out_row[u + 1] as usize;
                for &v_u32 in &out_col[es..ee] {
                    let v = v_u32 as usize;
                    if dist[v].load(Ordering::Relaxed) == -1 {
                        dist[v].store(level + 1, Ordering::Relaxed);
                        next.push(v_u32);
                    }
                }
            }
        } else {
            let f_slice: &[u32] = frontier;
            let bufs_ptr = local_bufs.as_mut_ptr() as usize;
            let next_lvl = level + 1;
            pool.run(&|tid, nt| {
                let start = (fsz * tid) / nt;
                let end = (fsz * (tid + 1)) / nt;
                let lbuf = unsafe { &mut *(bufs_ptr as *mut Vec<u32>).add(tid) };
                lbuf.clear();
                for &u_u32 in &f_slice[start..end] {
                    let u = u_u32 as usize;
                    let es = out_row[u] as usize;
                    let ee = out_row[u + 1] as usize;
                    for &v_u32 in &out_col[es..ee] {
                        let v = v_u32 as usize;
                        if dist[v].load(Ordering::Relaxed) == -1
                            && dist[v]
                                .compare_exchange(-1, next_lvl, Ordering::Relaxed, Ordering::Relaxed)
                                .is_ok()
                        {
                            lbuf.push(v_u32);
                        }
                    }
                }
            });
            for lb in local_bufs.iter() {
                next.extend_from_slice(lb);
            }
        }
        std::mem::swap(frontier, next);
        level += 1;
    }
}

// ----------------------------------------------------------------------------
// Referencias PageRank (Serie y Paralelo 8 hilos con ThreadPool persistente)
// ----------------------------------------------------------------------------

fn pagerank_rust_serial(
    g: &Graph,
    damping: f32,
    max_iters: i32,
    eps: f32,
    rank: &mut [f32],
    next: &mut [f32],
    contrib: &mut [f32],
    inv_deg: &mut [f32],
) {
    let n = g.n;
    let nf = n as f32;
    rank.fill(1.0 / nf);
    inv_deg.fill(0.0);
    for v in 0..n {
        let d = g.out_degree(v);
        if d > 0 {
            inv_deg[v] = 1.0 / (d as f32);
        }
    }

    let base = (1.0 - damping) / nf;
    let mut diff = eps + 1.0;
    let in_row = &g.in_row;
    let in_col = &g.in_col;

    for _ in 0..max_iters {
        if diff <= eps {
            break;
        }
        let mut dangling = 0.0f32;
        for v in 0..n {
            let r = rank[v];
            let id = inv_deg[v];
            contrib[v] = r * id;
            if id == 0.0 {
                dangling += r;
            }
        }

        for v in 0..n {
            let es = in_row[v] as usize;
            let ee = in_row[v + 1] as usize;
            let mut acc = 0.0f32;
            for &u in &in_col[es..ee] {
                acc += contrib[u as usize];
            }
            next[v] = acc;
        }

        let dangle_term = base + damping * (dangling / nf);
        diff = 0.0;
        for v in 0..n {
            let new_r = dangle_term + damping * next[v];
            diff += (new_r - rank[v]).abs();
            rank[v] = new_r;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pagerank_rust_parallel(
    g: &Graph,
    damping: f32,
    max_iters: i32,
    eps: f32,
    rank: &mut [f32],
    next: &mut [f32],
    contrib: &mut [f32],
    inv_deg: &mut [f32],
    pool: &ThreadPool,
) {
    let n = g.n;
    let nf = n as f32;
    rank.fill(1.0 / nf);
    inv_deg.fill(0.0);
    for v in 0..n {
        let d = g.out_degree(v);
        if d > 0 {
            inv_deg[v] = 1.0 / (d as f32);
        }
    }

    let base = (1.0 - damping) / nf;
    let mut diff = eps + 1.0;
    let in_row = &g.in_row;
    let in_col = &g.in_col;
    let nt = pool.shared.num_threads;
    let mut partial = vec![0.0f32; nt];

    for _ in 0..max_iters {
        if diff <= eps {
            break;
        }
        // 1. contrib + dangling (paralelo)
        let r_ptr = rank.as_ptr() as usize;
        let id_ptr = inv_deg.as_ptr() as usize;
        let c_ptr = contrib.as_mut_ptr() as usize;
        let p_ptr = partial.as_mut_ptr() as usize;
        pool.run(&|tid, num_t| {
            let s = (n * tid) / num_t;
            let e = (n * (tid + 1)) / num_t;
            let mut dang = 0.0f32;
            unsafe {
                let r = r_ptr as *const f32;
                let id = id_ptr as *const f32;
                let c = c_ptr as *mut f32;
                for v in s..e {
                    let rv = *r.add(v);
                    let iv = *id.add(v);
                    *c.add(v) = rv * iv;
                    if iv == 0.0 {
                        dang += rv;
                    }
                }
                *(p_ptr as *mut f32).add(tid) = dang;
            }
        });
        let dangling: f32 = partial.iter().sum();

        // 2. SpMV pull sobre CSC con reparto dinámico por bloques de 256 vértices
        let next_chunk = AtomicUsize::new(0);
        let n_ptr = next.as_mut_ptr() as usize;
        let c_ro = contrib.as_ptr() as usize;
        pool.run(&|_tid, _num_t| {
            const CHUNK: usize = 256;
            loop {
                let s = next_chunk.fetch_add(CHUNK, Ordering::Relaxed);
                if s >= n {
                    break;
                }
                let e = (s + CHUNK).min(n);
                unsafe {
                    let c = c_ro as *const f32;
                    let nx = n_ptr as *mut f32;
                    for v in s..e {
                        let es = *in_row.get_unchecked(v) as usize;
                        let ee = *in_row.get_unchecked(v + 1) as usize;
                        let mut acc = 0.0f32;
                        for idx in es..ee {
                            let u = *in_col.get_unchecked(idx) as usize;
                            acc += *c.add(u);
                        }
                        *nx.add(v) = acc;
                    }
                }
            }
        });

        // 3. update + L1 diff (paralelo)
        let dangle_term = base + damping * (dangling / nf);
        let r_mut = rank.as_mut_ptr() as usize;
        let n_ro = next.as_ptr() as usize;
        pool.run(&|tid, num_t| {
            let s = (n * tid) / num_t;
            let e = (n * (tid + 1)) / num_t;
            let mut ldiff = 0.0f32;
            unsafe {
                let r = r_mut as *mut f32;
                let nx = n_ro as *const f32;
                for v in s..e {
                    let new_r = dangle_term + damping * (*nx.add(v));
                    ldiff += (new_r - *r.add(v)).abs();
                    *r.add(v) = new_r;
                }
                *(p_ptr as *mut f32).add(tid) = ldiff;
            }
        });
        diff = partial.iter().sum();
    }
}

fn bench_median_ms<F: FnMut()>(mut f: F, warmup: usize, runs: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

#[derive(Clone, Copy)]
enum TopoKind {
    Grid2D,
    Random,
    SmallWorld,
    Dense,
}

struct BenchCase {
    name: &'static str,
    kind: TopoKind,
    param: u32,
    avg_deg: u32,
    seed: u64,
    runs_bfs: usize,
    runs_pr: usize,
}

fn make_edges(c: &BenchCase, directed: bool) -> (u32, Vec<(u32, u32)>) {
    match c.kind {
        TopoKind::Grid2D => (c.param * c.param, gen_grid2d_edges(c.param, directed)),
        TopoKind::Random => (
            c.param,
            gen_random_edges(c.param, c.avg_deg, directed, c.seed + if directed { 1000 } else { 0 }),
        ),
        TopoKind::SmallWorld => (
            c.param,
            gen_small_world_edges(c.param, c.avg_deg, directed, c.seed + if directed { 1000 } else { 0 }),
        ),
        TopoKind::Dense => (
            c.param,
            gen_dense_edges(c.param, c.avg_deg, directed, c.seed + if directed { 1000 } else { 0 }),
        ),
    }
}

fn main() {
    let threads = 8usize;
    let pool = ThreadPool::new(threads);
    println!("=== Fase 3 Referencia Rust 2021 (ThreadPool persistente = {} hilos) ===", threads);

    let cases = [
        BenchCase { name: "Grid-128",  kind: TopoKind::Grid2D,     param: 128,    avg_deg: 4,  seed: 11, runs_bfs: 40, runs_pr: 20 },
        BenchCase { name: "Grid-320",  kind: TopoKind::Grid2D,     param: 320,    avg_deg: 4,  seed: 12, runs_bfs: 15, runs_pr: 10 },
        BenchCase { name: "Grid-700",  kind: TopoKind::Grid2D,     param: 700,    avg_deg: 4,  seed: 13, runs_bfs: 7,  runs_pr: 5  },
        BenchCase { name: "Rand-20K",  kind: TopoKind::Random,     param: 20000,  avg_deg: 16, seed: 21, runs_bfs: 30, runs_pr: 15 },
        BenchCase { name: "Rand-100K", kind: TopoKind::Random,     param: 100000, avg_deg: 16, seed: 22, runs_bfs: 15, runs_pr: 9  },
        BenchCase { name: "Rand-500K", kind: TopoKind::Random,     param: 500000, avg_deg: 16, seed: 23, runs_bfs: 7,  runs_pr: 5  },
        BenchCase { name: "SW-20K",    kind: TopoKind::SmallWorld, param: 20000,  avg_deg: 16, seed: 31, runs_bfs: 30, runs_pr: 15 },
        BenchCase { name: "SW-100K",   kind: TopoKind::SmallWorld, param: 100000, avg_deg: 16, seed: 32, runs_bfs: 15, runs_pr: 9  },
        BenchCase { name: "SW-500K",   kind: TopoKind::SmallWorld, param: 500000, avg_deg: 16, seed: 33, runs_bfs: 7,  runs_pr: 5  },
        BenchCase { name: "Dense-1K",  kind: TopoKind::Dense,      param: 1024,   avg_deg: 25, seed: 41, runs_bfs: 40, runs_pr: 15 },
        BenchCase { name: "Dense-2K",  kind: TopoKind::Dense,      param: 2048,   avg_deg: 25, seed: 42, runs_bfs: 20, runs_pr: 9  },
    ];

    println!("\n[Rust BFS Fase 3] (mediana en milisegundos)");
    println!("{:<10} {:>8} {:>9} {:>16} | {:>9} {:>9} | {:>10}",
             "Grafo", "|V|", "|E_dir|", "TopoHash", "RustSer", "RustPar", "sum_d");
    println!("----------------------------------------------------------------------------------------");

    for c in &cases {
        let (n, edges) = make_edges(c, false);
        let thash = edges_checksum(&edges);
        let g = Graph::build(n, &edges, false);

        let mut dist_s = vec![-1i32; g.n];
        let mut q = Vec::with_capacity(g.n);
        let dist_p: Vec<AtomicI32> = (0..g.n).map(|_| AtomicI32::new(-1)).collect();
        let mut f1 = Vec::with_capacity(g.n);
        let mut f2 = Vec::with_capacity(g.n);
        let mut lbufs: Vec<Vec<u32>> = (0..threads).map(|_| Vec::with_capacity(1024)).collect();

        bfs_rust_serial(&g, 0, &mut dist_s, &mut q);
        bfs_rust_parallel(&g, 0, &dist_p, &mut f1, &mut f2, &mut lbufs, &pool);

        let mut sum_d = 0i64;
        for v in 0..g.n {
            assert_eq!(dist_s[v], dist_p[v].load(Ordering::Relaxed));
            if dist_s[v] >= 0 {
                sum_d += dist_s[v] as i64;
            }
        }

        let t_ser = bench_median_ms(|| bfs_rust_serial(&g, 0, &mut dist_s, &mut q), 2, c.runs_bfs);
        let t_par = bench_median_ms(
            || bfs_rust_parallel(&g, 0, &dist_p, &mut f1, &mut f2, &mut lbufs, &pool),
            2,
            c.runs_bfs,
        );
        println!(
            "{:<10} {:>8} {:>9} {:016x} | {:>9.3} {:>9.3} | {:>10}",
            c.name, g.n, g.m_dir, thash, t_ser, t_par, sum_d
        );
    }

    println!("\n[Rust PageRank Fase 3: 25 iters, d=0.85, eps=1e-6] (mediana en milisegundos)");
    println!("{:<10} {:>8} {:>9} {:>16} | {:>9} {:>9} | {:>9}",
             "Grafo", "|V|", "|E_dir|", "TopoHash", "RustSer", "RustPar", "sum_r");
    println!("----------------------------------------------------------------------------------------");

    for c in &cases {
        if matches!(c.kind, TopoKind::Dense) {
            continue;
        }
        let (n, edges) = make_edges(c, true);
        let thash = edges_checksum(&edges);
        let g = Graph::build(n, &edges, true);

        let mut rank_s = vec![0.0f32; g.n];
        let mut rank_p = vec![0.0f32; g.n];
        let mut next = vec![0.0f32; g.n];
        let mut contrib = vec![0.0f32; g.n];
        let mut inv_deg = vec![0.0f32; g.n];

        pagerank_rust_serial(&g, 0.85, 25, 1e-6, &mut rank_s, &mut next, &mut contrib, &mut inv_deg);
        pagerank_rust_parallel(&g, 0.85, 25, 1e-6, &mut rank_p, &mut next, &mut contrib, &mut inv_deg, &pool);

        let mut max_err = 0.0f64;
        let mut sum_r = 0.0f64;
        for v in 0..g.n {
            max_err = max_err.max((rank_s[v] as f64 - rank_p[v] as f64).abs());
            sum_r += rank_p[v] as f64;
        }
        assert!(max_err < 1e-4, "ERROR Rust PR en {}: max_err={}", c.name, max_err);

        let t_ser = bench_median_ms(
            || pagerank_rust_serial(&g, 0.85, 25, 1e-6, &mut rank_s, &mut next, &mut contrib, &mut inv_deg),
            1,
            c.runs_pr,
        );
        let t_par = bench_median_ms(
            || pagerank_rust_parallel(&g, 0.85, 25, 1e-6, &mut rank_p, &mut next, &mut contrib, &mut inv_deg, &pool),
            2,
            c.runs_pr,
        );
        println!(
            "{:<10} {:>8} {:>9} {:016x} | {:>9.3} {:>9.3} | {:>9.5}",
            c.name, g.n, g.m_dir, thash, t_ser, t_par, sum_r
        );
    }
}
