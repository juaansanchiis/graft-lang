use graftc::ast::*;
use graftc::codegen_proto::emit_proto_cpp;
use graftc::lexer::Lexer;
use graftc::parser::parse_source;
use graftc::token::TokenKind;

#[test]
fn lex_basic_tokens_and_comments() {
    let src = r#"
        // comentario de línea
        /* comentario
           de bloque */
        algo Foo(G: Graph, src: Vertex) -> i32 {
            var x: f32 = 1_000.5e-2;
            var a: i32 = 0;
            for i in 0..10 {
                a += min(i, 5);
                a min= i;
                a max= i;
            }
            return a;
        }
    "#;
    let toks = Lexer::new(src).tokenize().expect("lexer debe aceptar entrada válida");
    assert!(toks.iter().any(|t| matches!(t.kind, TokenKind::FloatLit(v) if (v - 10.005).abs() < 1e-9)));
    assert!(toks.iter().any(|t| t.kind == TokenKind::DotDot));
    assert!(toks.iter().any(|t| t.kind == TokenKind::PlusEq));
    assert!(toks.iter().any(|t| t.kind == TokenKind::MinEq));
    assert!(toks.iter().any(|t| t.kind == TokenKind::MaxEq));
    // `min(i, 5)` debe lexarse como Ident("min") + LParen, NO como MinEq
    let min_call = toks.windows(2).any(|w| {
        matches!(&w[0].kind, TokenKind::Ident(s) if s == "min") && w[1].kind == TokenKind::LParen
    });
    assert!(min_call, "min(...) debe lexarse como llamada, no como min=");
}

#[test]
fn lex_rejects_unterminated_block_comment_and_bad_chars() {
    let err1 = Lexer::new("/* sin cerrar").tokenize().unwrap_err();
    assert!(err1.message.contains("sin cerrar"));

    let err2 = Lexer::new("var x: i32 = $;").tokenize().unwrap_err();
    assert!(err2.message.contains("inesperado"));
    assert_eq!(err2.span.line, 1);

    let err3 = Lexer::new("a & b").tokenize().unwrap_err();
    assert!(err3.message.contains("&&"));
}

#[test]
fn parse_bfs_example_file() {
    let src = include_str!("../examples/bfs_hello.grf");
    let prog = parse_source(src).expect("bfs_hello.grf debe parsear sin errores");
    assert_eq!(prog.items.len(), 2);

    // 1. Verificar algoritmo BFS
    let TopItem::Algo(bfs) = &prog.items[0] else {
        panic!("primer item debe ser Algo");
    };
    assert_eq!(bfs.name, "BFS");
    assert_eq!(bfs.params.len(), 2);
    assert_eq!(bfs.params[0].name, "G");
    assert_eq!(bfs.params[0].ty, TypeExpr::Graph { directed: false, weight: None });
    assert_eq!(bfs.params[1].name, "src");
    assert_eq!(bfs.params[1].ty, TypeExpr::Scalar(ScalarType::Vertex));
    assert_eq!(bfs.ret_ty, TypeExpr::Prop { elem: ScalarType::I32, graph: "G".into() });

    // Verificar existencia de while con @expand: edge_map(...) cond(v) update(u, v)
    let while_stmt = bfs.body.stmts.iter().find(|s| matches!(s.kind, StmtKind::While { .. })).unwrap();
    let StmtKind::While { body, .. } = &while_stmt.kind else { unreachable!() };
    let StmtKind::DomainOp { label, op: DomainOp::EdgeMap(em) } = &body.stmts[0].kind else {
        panic!("primera sentencia dentro del while debe ser @expand: edge_map");
    };
    assert_eq!(label.as_deref(), Some("expand"));
    assert_eq!(em.graph, "G");
    assert_eq!(em.src_set.as_deref(), Some("frontier"));
    assert_eq!(em.dst_set.as_deref(), Some("next"));
    assert!(em.cond.is_some());
    assert_eq!(em.body_kind, EdgeBodyKind::Update);
    assert_eq!(em.src_var, "u");
    assert_eq!(em.dst_var, "v");

    // 2. Verificar schedule HybridBFS
    let TopItem::Schedule(sched) = &prog.items[1] else {
        panic!("segundo item debe ser Schedule");
    };
    assert_eq!(sched.name, "HybridBFS");
    assert_eq!(sched.target_algo, "BFS");
    assert_eq!(sched.directives.len(), 4);
    assert!(matches!(
        &sched.directives[0],
        SchedDirective::Layout { graph, value: SchedValue::Ident(v), .. }
        if graph == "G" && v == "auto"
    ));
    let SchedDirective::OnStage { stage, options, .. } = &sched.directives[3] else {
        panic!("cuarta directiva debe ser on @expand");
    };
    assert_eq!(stage, "expand");
    assert_eq!(options.len(), 4);
    assert!(matches!(
        &options[0].value,
        SchedValue::Call { name, args }
        if name == "hybrid" && args.len() == 2
    ));
}

#[test]
fn parse_pagerank_example_with_multiple_schedules() {
    let src = include_str!("../examples/pagerank.grf");
    let prog = parse_source(src).expect("pagerank.grf debe parsear sin errores");
    assert_eq!(prog.items.len(), 3);

    let TopItem::Algo(pr) = &prog.items[0] else { panic!("se esperaba algo PageRank") };
    assert_eq!(pr.name, "PageRank");
    assert_eq!(pr.params[0].ty, TypeExpr::Graph { directed: true, weight: None });

    let TopItem::Schedule(s1) = &prog.items[1] else { panic!("se esperaba FusedPullPR") };
    assert_eq!(s1.name, "FusedPullPR");
    assert!(s1.directives.iter().any(|d| matches!(
        d,
        SchedDirective::Fuse { first_stage, second_stage, .. }
        if first_stage == "spmv" && second_stage == "apply_diff"
    )));

    let TopItem::Schedule(s2) = &prog.items[2] else { panic!("se esperaba CacheTiledPR") };
    assert_eq!(s2.name, "CacheTiledPR");
    assert_eq!(s2.target_algo, "PageRank");
}

#[test]
fn parse_weighted_graph_and_combinatorial_constructs() {
    let src = r#"
        fn clamp_pos(x: i32) -> i32 {
            if x < 0 {
                return 0;
            } else {
                return x;
            }
        }

        algo WeightedSSSPAndComb(G: DiGraph<f32>, src: Vertex) -> prop<f32>(G) {
            prop<f32> dist(G) = 1.0e9;
            vset active(G) = all;
            buf<Vertex> stack(num_vertices(G));
            dist[src] = 0.0;

            @relax:
            edge_map(G, src: active)
                reduce(u, v, w) {
                    dist[v] min= dist[u] + w;
                }

            for u in 0..num_vertices(G) {
                for v in neighbors(G, u) {
                    push(stack, v);
                    if len(stack) > 10 {
                        break;
                    }
                }
            }

            return dist;
        }
    "#;
    let prog = parse_source(src).expect("debe soportar fn, grafos ponderados, buf, vset=all, min= y for");
    assert_eq!(prog.items.len(), 2);
    assert!(matches!(prog.items[0], TopItem::Fn(_)));

    let TopItem::Algo(algo) = &prog.items[1] else { unreachable!() };
    assert_eq!(
        algo.params[0].ty,
        TypeExpr::Graph {
            directed: true,
            weight: Some(ScalarType::F32)
        }
    );

    // Verificar edge_map con peso `w` y `min=`
    let relax_stmt = &algo.body.stmts[4];
    let StmtKind::DomainOp { label, op: DomainOp::EdgeMap(em) } = &relax_stmt.kind else {
        panic!("se esperaba @relax: edge_map");
    };
    assert_eq!(label.as_deref(), Some("relax"));
    assert_eq!(em.body_kind, EdgeBodyKind::Reduce);
    assert_eq!(em.weight_var.as_deref(), Some("w"));
    assert!(matches!(
        &em.body.stmts[0].kind,
        StmtKind::Assign { op: AssignOp::MinEq, .. }
    ));

    // Verificar for rango + for iterador anidado
    let StmtKind::For { source: ForSource::Range { .. }, body, .. } = &algo.body.stmts[5].kind else {
        panic!("se esperaba for con rango 0..n");
    };
    assert!(matches!(
        &body.stmts[0].kind,
        StmtKind::For { source: ForSource::Iter(_), .. }
    ));
}

#[test]
fn parse_operator_precedence_and_casts() {
    let src = r#"
        algo Prec(G: Graph) -> bool {
            var x: f32 = 1.0 + 2.0 * 3.0 - f32(4) / 2.0;
            var ok: bool = !false && x == 5.0 || x < -1.0;
            return ok;
        }
    "#;
    let prog = parse_source(src).expect("precedencia debe parsear correctamente");
    let TopItem::Algo(algo) = &prog.items[0] else { unreachable!() };

    // 1.0 + (2.0 * 3.0) - (f32(4) / 2.0) => Sub(Add(1.0, Mul(2.0, 3.0)), Div(Cast(4), 2.0))
    let StmtKind::VarDecl { init: x_expr, .. } = &algo.body.stmts[0].kind else { unreachable!() };
    let ExprKind::Binary { op: BinOp::Sub, lhs, rhs } = &x_expr.kind else {
        panic!("raíz debe ser Sub, obtenido {:?}", x_expr.kind);
    };
    assert!(matches!(&lhs.kind, ExprKind::Binary { op: BinOp::Add, .. }));
    assert!(matches!(&rhs.kind, ExprKind::Binary { op: BinOp::Div, .. }));
    if let ExprKind::Binary { lhs: cast_lhs, .. } = &rhs.kind {
        assert!(matches!(cast_lhs.kind, ExprKind::Cast { ty: ScalarType::F32, .. }));
    }

    // (!false && x == 5.0) || (x < -1.0) => Or(And(Not(false), Eq(x, 5.0)), Lt(x, Neg(1.0)))
    let StmtKind::VarDecl { init: ok_expr, .. } = &algo.body.stmts[1].kind else { unreachable!() };
    let ExprKind::Binary { op: BinOp::Or, lhs, rhs } = &ok_expr.kind else {
        panic!("raíz booleana debe ser Or");
    };
    assert!(matches!(&lhs.kind, ExprKind::Binary { op: BinOp::And, .. }));
    assert!(matches!(&rhs.kind, ExprKind::Binary { op: BinOp::Lt, .. }));
}

#[test]
fn parse_errors_are_clear_and_located() {
    // 1. Falta punto y coma
    let err = parse_source("algo A(G: Graph) -> i32 { var x: i32 = 1 return x; }").unwrap_err();
    assert!(err.message.contains("';'"), "mensaje inesperado: {}", err.message);

    // 2. Etiqueta @foo sobre sentencia que no es operador de dominio
    let err = parse_source("algo A(G: Graph) -> i32 { @bad: var x: i32 = 1; return x; }").unwrap_err();
    assert!(err.message.contains("vertex_map") && err.message.contains("edge_map"));

    // 3. Directiva de schedule desconocida
    let err = parse_source("schedule S for A { magic = true; }").unwrap_err();
    assert!(err.message.contains("desconocida"));

    // 4. Argumento nombrado inválido en edge_map
    let err = parse_source(
        "algo A(G: Graph) -> i32 { edge_map(G, foo: s) update(u, v) {} return 0; }",
    )
    .unwrap_err();
    assert!(err.message.contains("desconocido"));

    // 5. Asignación a un rvalue literal
    let err = parse_source("algo A(G: Graph) -> i32 { 1 + 2 = 3; return 0; }").unwrap_err();
    assert!(err.message.contains("lado izquierdo"));
}

#[test]
fn parse_else_if_vertex_map_subset_and_bit_reductions() {
    let src = r#"
        algo SubsetAndBits(G: Graph, a: Vertex, b: Vertex) -> prop<u32>(G) {
            prop<u32> mask(G) = 0;
            vset active(G) = { a, b, };

            @mark:
            vertex_map(G, on: active) (v) {
                if v == a {
                    mask[v] |= 1;
                } else if v == b {
                    mask[v] |= 2;
                } else {
                    mask[v] &= 0;
                }
            }
            return mask;
        }
    "#;
    let prog = parse_source(src).expect("debe parsear else-if, vertex_map con subset y |= / &=");
    let TopItem::Algo(algo) = &prog.items[0] else { unreachable!() };
    let StmtKind::DomainOp { label, op: DomainOp::VertexMap(vm) } = &algo.body.stmts[2].kind else {
        panic!("tercera sentencia debe ser @mark: vertex_map");
    };
    assert_eq!(label.as_deref(), Some("mark"));
    assert_eq!(vm.subset.as_deref(), Some("active"));
    let StmtKind::If { else_branch: Some(ElseBranch::ElseIf(_)), .. } = &vm.body.stmts[0].kind else {
        panic!("debe parsear rama else if");
    };
}

#[test]
fn parse_nested_index_unary_chains_and_edge_map_arg_order() {
    let src = r#"
        algo ReorderedArgs(G: Graph, p: prop<u32>(G)) -> i32 {
            vset f1(G) = {};
            vset f2(G) = {};
            var x: i32 = --5;
            var flag: bool = !!true;
            var nested: u32 = p[p[0]];

            edge_map(G, dst: f2, src: f1)
                update(u, v) {
                    emit(v);
                }

            return x;
        }
    "#;
    let prog = parse_source(src).expect("debe parsear índices anidados, unarios encadenados y dst/src en cualquier orden");
    let TopItem::Algo(algo) = &prog.items[0] else { unreachable!() };
    let StmtKind::DomainOp { label: None, op: DomainOp::EdgeMap(em) } = &algo.body.stmts[5].kind else {
        panic!("debe parsear edge_map sin etiqueta");
    };
    assert_eq!(em.src_set.as_deref(), Some("f1"));
    assert_eq!(em.dst_set.as_deref(), Some("f2"));
}

#[test]
fn parse_more_negative_cases() {
    // Argumento src duplicado en edge_map
    let err = parse_source(
        "algo A(G: Graph) -> i32 { edge_map(G, src: a, src: b) update(u, v) {} return 0; }",
    )
    .unwrap_err();
    assert!(err.message.contains("duplicado"));

    // Bloque sin cerrar (EOF inesperado)
    let err = parse_source("algo A(G: Graph) -> i32 { var x: i32 = 1;").unwrap_err();
    assert!(err.message.contains("'}'"));

    // Nivel superior inválido
    let err = parse_source("var global_x: i32 = 1;").unwrap_err();
    assert!(err.message.contains("nivel superior"));

    // Falta update/reduce en edge_map
    let err = parse_source("algo A(G: Graph) -> i32 { edge_map(G) cond(v) { true } return 0; }")
        .unwrap_err();
    assert!(err.message.contains("update") && err.message.contains("reduce"));
}

#[test]
fn proto_codegen_emits_valid_bfs_cpp() {
    let src = include_str!("../examples/bfs_hello.grf");
    let prog = parse_source(src).unwrap();
    let cpp = emit_proto_cpp(&prog).expect("codegen prototipo debe emitir BFS");
    assert!(cpp.contains("inline std::vector<int32_t> BFS(const graft::CSRGraph& G, uint32_t src)"));
    assert!(cpp.contains("graft::VSet frontier(G.num_vertices);"));
    assert!(cpp.contains("frontier.swap_with(next);"));
    assert!(cpp.contains("next.push(v);"));
}
