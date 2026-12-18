// ============================================================================
// Implementaciones de referencia escritas a mano en Rust (edición 2021)
// Compilar con: rustc --edition 2021 -C opt-level=3 -C target-cpu=native
// Usa exactamente el mismo SplitMix64 que C++17 (verificado con TopoHash).
// Cero dependencias externas: paralelismo mediante `std::thread::scope`.
// ============================================================================

use std::time::Instant;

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

fn edges_checksum(edges: &[(u32, u32)]) -> u64 {
    let mut h: u64 = 0;
    for &(u, v) in edges {
        h ^= (u as u64).wrapping_mul(0x9e3779b185ebca87)
            ^ (v as u64).wrapping_mul(0xc2b2ae3d27d4eb4f);
        h = h.rotate_left(13);
    }
    h
}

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

// BFS idiomático en Rust 2021 sobre CSR (buffers reutilizados, cero allocaciones por ejecución)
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

// PageRank idiomático en Rust 2021 (serie sobre CSC)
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
    next.fill(0.0);
    contrib.fill(0.0);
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

// PageRank paralelo idiomático en Rust 2021 con std::thread::scope (sin crates externas)
fn pagerank_rust_parallel(
    g: &Graph,
    damping: f32,
    max_iters: i32,
    eps: f32,
    rank: &mut [f32],
    next: &mut [f32],
    contrib: &mut [f32],
    inv_deg: &mut [f32],
    threads: usize,
) {
    let n = g.n;
    if n < 2048 || threads <= 1 {
        pagerank_rust_serial(g, damping, max_iters, eps, rank, next, contrib, inv_deg);
        return;
    }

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
    let chunk = (n + threads - 1) / threads;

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

        let contrib_ref: &[f32] = contrib;
        std::thread::scope(|s| {
            for (tid, next_chunk) in next.chunks_mut(chunk).enumerate() {
                let start_v = tid * chunk;
                s.spawn(move || {
                    for (off, out_slot) in next_chunk.iter_mut().enumerate() {
                        let v = start_v + off;
                        let es = in_row[v] as usize;
                        let ee = in_row[v + 1] as usize;
                        let mut acc = 0.0f32;
                        for &u in &in_col[es..ee] {
                            acc += contrib_ref[u as usize];
                        }
                        *out_slot = acc;
                    }
                });
            }
        });

        let dangle_term = base + damping * (dangling / nf);
        diff = 0.0;
        for v in 0..n {
            let new_r = dangle_term + damping * next[v];
            diff += (new_r - rank[v]).abs();
            rank[v] = new_r;
        }
    }
}

fn bench_median_us<F: FnMut()>(mut f: F, warmup: usize, runs: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed();
        samples.push(dt.as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

struct CaseSpec {
    name: &'static str,
    n: u32,
    avg_deg: u32,
    small_world: bool,
    seed: u64,
    runs_bfs: usize,
    runs_pr: usize,
}

fn main() {
    let threads = std::thread::available_parallelism()
        .map(|p| p.get().min(8))
        .unwrap_or(4);
    println!("=== Fase 2 Referencia Rust 2021 (threads_pool={}) ===", threads);

    let cases = [
        CaseSpec { name: "Rand-100",  n: 100,   avg_deg: 16, small_world: false, seed: 101, runs_bfs: 500, runs_pr: 200 },
        CaseSpec { name: "Rand-1K",   n: 1000,  avg_deg: 16, small_world: false, seed: 202, runs_bfs: 200, runs_pr: 100 },
        CaseSpec { name: "Rand-10K",  n: 10000, avg_deg: 16, small_world: false, seed: 303, runs_bfs: 80,  runs_pr: 40  },
        CaseSpec { name: "SW-1K",     n: 1000,  avg_deg: 16, small_world: true,  seed: 404, runs_bfs: 200, runs_pr: 100 },
        CaseSpec { name: "SW-10K",    n: 10000, avg_deg: 16, small_world: true,  seed: 505, runs_bfs: 80,  runs_pr: 40  },
    ];

    println!("\n[Rust BFS] (mediana en microsegundos)");
    println!("{:<10} {:>8} {:>8} {:>16} | {:>12} | {:>12}", "Grafo", "|V|", "|E_dir|", "TopoHash", "RustSer(us)", "sum_d");
    println!("-------------------------------------------------------------------------------");
    for c in &cases {
        let edges = if c.small_world {
            gen_small_world_edges(c.n, c.avg_deg, false, c.seed)
        } else {
            gen_random_edges(c.n, c.avg_deg, false, c.seed)
        };
        let thash = edges_checksum(&edges);
        let g = Graph::build(c.n, &edges, false);

        let mut dist = vec![-1i32; g.n];
        let mut queue = Vec::with_capacity(g.n);
        bfs_rust_serial(&g, 0, &mut dist, &mut queue);
        let sum_d: i64 = dist.iter().filter(|&&d| d >= 0).map(|&d| d as i64).sum();

        let t_ser = bench_median_us(|| bfs_rust_serial(&g, 0, &mut dist, &mut queue), 10, c.runs_bfs);
        println!("{:<10} {:>8} {:>8} {:016x} | {:>12.2} | {:>12}", c.name, g.n, g.m_dir, thash, t_ser, sum_d);
    }

    println!("\n[Rust PageRank: 25 iters, d=0.85, eps=1e-6] (mediana en microsegundos)");
    println!("{:<10} {:>8} {:>8} {:>16} | {:>12} {:>12} | {:>10}", "Grafo", "|V|", "|E_dir|", "TopoHash", "RustSer(us)", "RustPar(us)", "sum_r");
    println!("----------------------------------------------------------------------------------------------");
    for c in &cases {
        let edges = if c.small_world {
            gen_small_world_edges(c.n, c.avg_deg, true, c.seed + 1000)
        } else {
            gen_random_edges(c.n, c.avg_deg, true, c.seed + 1000)
        };
        let thash = edges_checksum(&edges);
        let g = Graph::build(c.n, &edges, true);

        let mut rank = vec![0.0f32; g.n];
        let mut next = vec![0.0f32; g.n];
        let mut contrib = vec![0.0f32; g.n];
        let mut inv_deg = vec![0.0f32; g.n];

        pagerank_rust_serial(&g, 0.85, 25, 1e-6, &mut rank, &mut next, &mut contrib, &mut inv_deg);
        let sum_r: f64 = rank.iter().map(|&x| x as f64).sum();

        let t_ser = bench_median_us(
            || pagerank_rust_serial(&g, 0.85, 25, 1e-6, &mut rank, &mut next, &mut contrib, &mut inv_deg),
            5,
            c.runs_pr,
        );
        let t_par = bench_median_us(
            || pagerank_rust_parallel(&g, 0.85, 25, 1e-6, &mut rank, &mut next, &mut contrib, &mut inv_deg, threads),
            5,
            c.runs_pr,
        );
        println!("{:<10} {:>8} {:>8} {:016x} | {:>12.2} {:>12.2} | {:>10.5}", c.name, g.n, g.m_dir, thash, t_ser, t_par, sum_r);
    }
}
