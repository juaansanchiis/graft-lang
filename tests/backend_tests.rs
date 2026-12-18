use graftc::ast::TopItem;
use graftc::codegen_cpp::compile_program_cpp;
use graftc::ir::analyze_algo;
use graftc::parser::parse_source;
use graftc::runner::{
    generate_wrapper_main_cpp, select_algo, validate_cli_args, validate_runnable_signature,
};
use graftc::schedule_check::check_and_resolve_schedule;
use std::path::Path;

#[test]
fn backend_compiles_bfs_hybrid_openmp_avx2_and_bitmatrix() {
    let src = include_str!("../examples/bfs_hello.grf");
    let prog = parse_source(src).unwrap();
    let cpp = compile_program_cpp(&prog, Some("HybridBFS")).expect("HybridBFS debe compilar");
    assert!(cpp.contains("#include \"graft_rt.hpp\""));
    assert!(cpp.contains("BFS_arena_bytes"));
    assert!(cpp.contains("BFS_into"));
    assert!(cpp.contains("_hybrid_in_pull"));
    assert!(cpp.contains("DenseBitMatrix"));
    assert!(cpp.contains("bitrow_intersects_avx2"));
    assert!(cpp.contains("_mm256_cmpeq_epi32"));
    assert!(cpp.contains("graft::cas_i32"));
    assert!(cpp.contains("graft::popcnt64"));
    assert!(cpp.contains("#pragma omp parallel"));
}

#[test]
fn backend_compiles_pagerank_fused_and_eliminates_next_array() {
    let src = include_str!("../examples/pagerank.grf");
    let prog = parse_source(src).unwrap();
    let cpp = compile_program_cpp(&prog, Some("FusedPullPR")).expect("FusedPullPR debe compilar");
    assert!(cpp.contains("PageRank_arena_bytes"));
    assert!(cpp.contains("PageRank_into"));
    assert!(cpp.contains("@FUSED: @spmv + @apply_diff"));
    assert!(cpp.contains("prop 'next' eliminada de DRAM por fusión"));
    assert!(!cpp.contains("_arena.alloc<float>(G.num_vertices);\n    const float _init_next"));
    assert!(cpp.contains("_mm256_mul_ps"));
    assert!(cpp.contains("_mm256_cmp_ps"));
    assert!(cpp.contains("graft::hsum256_ps"));
    assert!(cpp.contains("reduction(+:diff)"));
    assert!(cpp.contains("G.in_row_ptr"));
    assert!(cpp.contains("GRAFT_PREFETCH_R"));
}

#[test]
fn backend_compiles_pagerank_cache_tiled_and_avx2_fma() {
    let src = include_str!("../examples/pagerank.grf");
    let prog = parse_source(src).unwrap();
    let cpp = compile_program_cpp(&prog, Some("CacheTiledPR")).expect("CacheTiledPR debe compilar");
    assert!(cpp.contains("L2 Cache Blocking: tile = src_range(block_kb = 256)"));
    assert!(cpp.contains("G.seg_csc"));
    assert!(cpp.contains("_mm256_fmadd_ps"));
    assert!(cpp.contains("_mm256_andnot_ps"));
}

#[test]
fn backend_compiles_general_algo_mat_argmin_relax_min_avx2() {
    let src = r#"
        algo DensePrimKernel(xs: arr<f64>, ys: arr<f64>, n: i32) -> f64 {
            mat<i32> W(n, n);
            @dist_outer:
            for i in 0..n {
                var xi: f64 = xs[i];
                var yi: f64 = ys[i];
                W[i, i] = 0;
                simd_for j in (i + 1)..n {
                    var dx: f64 = xi - xs[j];
                    var dy: f64 = yi - ys[j];
                    var d: i32 = i32(sqrt(dx * dx + dy * dy) + 0.5);
                    W[i, j] = d;
                    W[j, i] = d;
                }
            }
            arr<f64> pi(n) = 0.0;
            arr<f64> key(n) = 1.0e100;
            arr<i32> par(n) = -1;
            arr<u8> in_tree(n) = 0;
            key[0] = 0.0;
            var total: f64 = 0.0;
            for step in 0..n {
                var u: i32 = -1;
                var bk: f64 = 1.0e100;
                argmin (j in 0..n where in_tree[j] == 0) -> (u, bk) {
                    key[j]
                }
                in_tree[u] = 1;
                total += bk;
                var piu: f64 = pi[u];
                relax_min (v in 0..n where in_tree[v] == 0)
                    key[v] min= f64(W[u, v]) + piu + pi[v],
                    par[v] = u;
            }
            return total;
        }
        schedule SingleCore for DensePrimKernel {
            on @dist_outer { parallel = serial; }
        }
    "#;
    let prog = parse_source(src).expect("DensePrimKernel debe parsear sin errores");
    let cpp = compile_program_cpp(&prog, Some("SingleCore"))
        .expect("SingleCore debe compilar");
    assert!(cpp.contains("DensePrimKernel_into"));
    assert!(cpp.contains("graft::argmin_masked_f64"));
    assert!(cpp.contains("graft::relax_min_mat_pi_f64_avx2"));
    assert!(cpp.contains("_mm256_fmadd_pd"));
    assert!(cpp.contains("_mm256_sqrt_pd"));
}

#[test]
fn safety_checker_rejects_pull_on_digraph_with_csr_layout() {
    let src = r#"
        algo BadPR(G: DiGraph) -> prop<f32>(G) {
            prop<f32> a(G) = 1.0;
            prop<f32> b(G) = 0.0;
            @spmv:
            edge_map(G) reduce(u, v) {
                b[v] += a[u];
            }
            return b;
        }
        schedule IllegalPull for BadPR {
            layout G = csr;
            on @spmv {
                direction = pull;
            }
        }
    "#;
    let prog = parse_source(src).unwrap();
    let err = compile_program_cpp(&prog, Some("IllegalPull")).unwrap_err();
    assert!(
        err.to_string().contains("sin aristas entrantes"),
        "error esperado sobre CSR sin entrantes, obtenido: {}",
        err
    );
}

#[test]
fn safety_checker_rejects_unroll_fp_without_assoc_fp() {
    let src = r#"
        algo PR(G: DiGraph) -> prop<f32>(G) {
            prop<f32> a(G) = 1.0;
            prop<f32> b(G) = 0.0;
            @spmv:
            edge_map(G) reduce(u, v) {
                b[v] += a[u];
            }
            return b;
        }
        schedule MissingAssoc for PR {
            layout G = csc;
            on @spmv {
                direction = pull;
                unroll = 4;
            }
        }
    "#;
    let prog = parse_source(src).unwrap();
    let err = compile_program_cpp(&prog, Some("MissingAssoc")).unwrap_err();
    assert!(
        err.to_string().contains("assoc_fp = true"),
        "error esperado sobre assoc_fp, obtenido: {}",
        err
    );
}

#[test]
fn safety_checker_rejects_fuse_with_src_range_tiling() {
    let src = r#"
        algo PR(G: DiGraph) -> prop<f32>(G) {
            prop<f32> a(G) = 1.0;
            prop<f32> b(G) = 0.0;
            @spmv:
            edge_map(G) reduce(u, v) { b[v] += a[u]; }
            @upd:
            vertex_map(G) (v) { a[v] = b[v]; }
            return a;
        }
        schedule BadFuse for PR {
            layout G = csc;
            on @spmv { direction = pull; tile = src_range(block_kb = 256); }
            fuse(@spmv, @upd);
        }
    "#;
    let prog = parse_source(src).unwrap();
    let TopItem::Algo(algo) = &prog.items[0] else { unreachable!() };
    let TopItem::Schedule(sched) = &prog.items[1] else { unreachable!() };
    let analysis = analyze_algo(algo).unwrap();
    let err = check_and_resolve_schedule(&analysis, sched).unwrap_err();
    assert!(
        err.message.contains("incompatible con tile=src_range"),
        "mensaje inesperado: {}",
        err.message
    );
}

#[test]
fn runner_rejects_graph_params_and_suggests_emit_cpp() {
    let src = include_str!("../examples/bfs_hello.grf");
    let prog = parse_source(src).unwrap();
    let algo = select_algo(&prog, None).unwrap();
    let err = validate_runnable_signature(algo).unwrap_err();
    assert!(err.contains("emit-cpp"), "mensaje inesperado: {}", err);
}

#[test]
fn runner_generates_wrapper_with_namespace_and_time() {
    let src = r#"
        algo AddFlags(a: i32, b: bool) -> i32 {
            if b { return a + 1; }
            return a;
        }
    "#;
    let prog = parse_source(src).unwrap();
    let algo = select_algo(&prog, None).unwrap();
    validate_runnable_signature(algo).unwrap();
    validate_cli_args(
        Path::new("add.grf"),
        algo,
        &["41".to_string(), "true".to_string()],
    )
    .unwrap();
    assert!(validate_cli_args(Path::new("add.grf"), algo, &["41".to_string()]).is_err());

    let main_cpp = generate_wrapper_main_cpp(
        algo,
        "kernel.hpp",
        Some("myns"),
        true,
        "graftc run add.grf -- <a:i32> <b:bool>",
    );
    assert!(main_cpp.contains("myns::AddFlags_into(_arg_0, _arg_1, _arena)"));
    assert!(main_cpp.contains("std::chrono::steady_clock::now()"));
    assert!(main_cpp.contains("parse_bool"));
}

#[test]
fn backend_compiles_pod_struct_and_arena_heap() {
    let src = r#"
        struct State {
            node: i32,
            cost: f64,
        }

        fn make_state(n: i32, c: f64) -> State {
            return State { cost: c, node: n };
        }

        algo HeapStructDemo(n: i32) -> f64 {
            arr<State> items(n);
            heap<f64, State> pq(n * 2);
            max_heap<i32, i32> maxpq(n);

            for i in 0..n {
                var st: State = make_state(i, f64(n - i));
                items[i] = st;
                push(pq, st.cost, st);
                push(maxpq, i, i * 10);
            }
            var best: State = top_val(pq);
            var best_k: f64 = top_key(pq);
            pop(pq);
            var top_m: i32 = top_val(maxpq);
            pop(maxpq);
            best.cost += f64(top_m);
            return best.cost + best_k;
        }
    "#;
    let prog = parse_source(src).expect("debe parsear struct y heap/max_heap");
    let cpp = compile_program_cpp(&prog, None).expect("debe compilar struct y heap");
    assert!(cpp.contains("struct State {"));
    assert!(cpp.contains("return State{n, c};"), "debe ordenar campos en literal C++17");
    assert!(cpp.contains("graft::FixedHeap<double, State, false> pq = graft::alloc_heap<double, State, false>(_arena"));
    assert!(cpp.contains("graft::FixedHeap<int32_t, int32_t, true> maxpq = graft::alloc_heap<int32_t, int32_t, true>(_arena"));
    assert!(cpp.contains("pq.push(st.cost, st);"));
    assert!(cpp.contains("pq.top_val()"));
    assert!(cpp.contains("pq.top_key()"));
    assert!(cpp.contains("pq.pop();"));
}

#[test]
fn typechecker_catches_expression_struct_and_heap_errors() {
    // 1. bool asignado a i32
    let e1 = compile_program_cpp(
        &parse_source("algo A() -> i32 { var x: i32 = true; return x; }").unwrap(),
        None,
    )
    .unwrap_err();
    assert!(e1.0.contains("error de tipos"), "e1={}", e1);

    // 2. condición de if no booleana
    let e2 = compile_program_cpp(
        &parse_source("algo A() -> i32 { if 42 { return 1; } return 0; }").unwrap(),
        None,
    )
    .unwrap_err();
    assert!(e2.0.contains("bool"), "e2={}", e2);

    // 3. campo inexistente en struct
    let e3 = compile_program_cpp(
        &parse_source("struct P { x: i32 } algo A() -> i32 { var p: P = P { x: 1 }; return p.y; }")
            .unwrap(),
        None,
    )
    .unwrap_err();
    assert!(e3.0.contains("no tiene el campo 'y'"), "e3={}", e3);

    // 4. struct recursivo prohibido (POD)
    let e4 = compile_program_cpp(
        &parse_source("struct Node { next: Node } algo A() -> i32 { return 0; }").unwrap(),
        None,
    )
    .unwrap_err();
    assert!(e4.0.contains("recursivo"), "e4={}", e4);

    // 5. pop() sobre tipo no-heap
    let e5 = compile_program_cpp(
        &parse_source("algo A() -> i32 { var x: i32 = 1; pop(x); return x; }").unwrap(),
        None,
    )
    .unwrap_err();
    assert!(e5.0.contains("heap"), "e5={}", e5);

    // 6. break fuera de bucle
    let e6 = compile_program_cpp(
        &parse_source("algo A() -> i32 { break; return 0; }").unwrap(),
        None,
    )
    .unwrap_err();
    assert!(e6.0.contains("bucle"), "e6={}", e6);
}

#[test]
fn backend_compiles_weighted_graph_atomic_min_and_intersect_count() {
    let src = r#"
        algo WeightedSSSP(G: DiGraph<f32>, src: Vertex) -> prop<f32>(G) {
            prop<f32> dist(G) = 1000000000.0;
            dist[src] = 0.0;
            for it in 0..4 {
                @relax_pull:
                edge_map(G)
                    reduce(u, v, w) {
                        dist[v] min= dist[u] + w;
                    }
                @relax_push:
                edge_map(G)
                    reduce(u, v, w) {
                        dist[v] min= dist[u] + w;
                    }
            }
            var tc: u32 = intersect_count(G, src, src);
            if tc > 0 {
                dist[src] = 0.0;
            }
            return dist;
        }

        schedule S for WeightedSSSP {
            on @relax_pull { direction = pull; parallel = omp_static(min_grain = 64); }
            on @relax_push { direction = push; parallel = omp_static(min_grain = 64); }
        }
    "#;
    let prog = parse_source(src).expect("debe parsear DiGraph<f32>, reduce(u,v,w) e intersect_count");
    let cpp = compile_program_cpp(&prog, Some("S")).expect("debe compilar grafo ponderado");
    assert!(cpp.contains("G.in_weight<float>(_e)"), "pull ponderado debe leer in_weight<float>");
    assert!(cpp.contains("G.out_weight<float>(_e)"), "push ponderado debe leer out_weight<float>");
    assert!(cpp.contains("graft::atomic_min(&dist[v]"), "push paralelo min= debe usar atomic_min");
    assert!(cpp.contains("graft::intersect_count(G, src, src)"), "debe emitir intersect_count");
}
