//! Backend de Compilación C++17 + OpenMP + AVX2 (Fase 3).
//! Optimizaciones de dominio implementadas:
//! 1. Auto-selección de estructura de datos por densidad (`layout = auto` -> BitMatrix+AVX2 vs CSR/CSC).
//! 2. Fusión de etapas (`fuse(@spmv, @apply_diff)`) con eliminación de arrays temporales (`next[]`)
//!    y eliminación de escrituras muertas (`dead-store elimination`).
//! 3. Cache blocking L2 (`tile = src_range(block_kb = K)`) sobre `SegmentedCSC`.
//! 4. Vectorización explícita AVX2 (`<immintrin.h>`) en bucles de vértices (`vertex_map`),
//!    salto de vértices ya visitados (8-wide `cmpeq_epi32` + `movemask`) en BFS pull,
//!    e intersección de filas `BitMatrix` de 256 bits (`_mm256_testz_si256`).
//! 5. Dual-versioning explícito por `min_grain` (cero llamadas a `libomp` debajo del umbral).

use crate::ast::*;
use crate::ir::{analyze_algo, AlgoAnalysis, SemanticError, StageKindInfo};
use crate::schedule_check::{
    check_and_resolve_schedule, DirectionPolicy, LayoutPolicy, ParallelPolicy, ResolvedSchedule,
    StageSchedule, TilePolicy,
};
use crate::typecheck::check_program;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

#[derive(Debug)]
pub struct CompileError(pub String);

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CompileError {}

impl From<SemanticError> for CompileError {
    fn from(e: SemanticError) -> Self {
        CompileError(e.to_string())
    }
}

/// Información de una fusión válida `fuse(@edge_stage, @vertex_stage)`.
#[derive(Debug, Clone)]
struct FusionPlan {
    edge_stage: String,
    vertex_stage: String,
    eliminated_prop: Option<String>,
}

pub fn compile_program_cpp(
    program: &Program,
    schedule_name: Option<&str>,
) -> Result<String, CompileError> {
    compile_program_cpp_ns(program, schedule_name, None)
}

pub fn compile_program_cpp_ns(
    program: &Program,
    schedule_name: Option<&str>,
    namespace_name: Option<&str>,
) -> Result<String, CompileError> {
    check_program(program).map_err(|e| CompileError(e.to_string()))?;

    let mut structs: Vec<&StructDecl> = Vec::new();
    let mut struct_map: HashMap<String, StructDecl> = HashMap::new();
    let mut algos: Vec<&AlgoDecl> = Vec::new();
    let mut schedules: Vec<&ScheduleDecl> = Vec::new();
    let mut fns: Vec<&FnDecl> = Vec::new();

    for item in &program.items {
        match item {
            TopItem::Struct(s) => {
                structs.push(s);
                struct_map.insert(s.name.clone(), s.clone());
            }
            TopItem::Algo(a) => algos.push(a),
            TopItem::Schedule(s) => schedules.push(s),
            TopItem::Fn(f) => fns.push(f),
        }
    }

    if algos.is_empty() {
        return Err(CompileError(
            "el programa no contiene ninguna declaración `algo`".to_string(),
        ));
    }

    let mut out = String::new();
    writeln!(
        out,
        "// ============================================================================"
    )
    .unwrap();
    writeln!(
        out,
        "// Código C++17 + OpenMP + AVX2 generado automáticamente por graftc 0.3 (Fase 3)"
    )
    .unwrap();
    writeln!(
        out,
        "// ============================================================================"
    )
    .unwrap();
    writeln!(out, "#pragma once").unwrap();
    writeln!(out, "#include \"graft_rt.hpp\"\n").unwrap();

    if let Some(ns) = namespace_name {
        writeln!(out, "namespace {} {{\n", ns).unwrap();
    }

    for s in &structs {
        emit_struct(&mut out, s);
    }

    for f in &fns {
        emit_fn(&mut out, f, &struct_map)?;
    }

    for algo in &algos {
        let analysis = analyze_algo(algo)?;
        let chosen_sched = if let Some(req) = schedule_name {
            let found = schedules
                .iter()
                .copied()
                .find(|s| s.name == req && s.target_algo == algo.name);
            match found {
                Some(s) => Some(s),
                None if algos.len() == 1 => {
                    return Err(CompileError(format!(
                        "schedule '{}' no encontrado para algoritmo '{}'",
                        req, algo.name
                    )));
                }
                None => None,
            }
        } else {
            schedules
                .iter()
                .copied()
                .find(|s| s.target_algo == algo.name)
        };

        let resolved = match chosen_sched {
            Some(s) => check_and_resolve_schedule(&analysis, s)?,
            None => ResolvedSchedule::default_for(&analysis),
        };

        emit_algo_kernel(&mut out, algo, &analysis, &resolved, &struct_map)?;
    }

    if let Some(ns) = namespace_name {
        writeln!(out, "}} // namespace {}\n", ns).unwrap();
    }

    Ok(out)
}

fn cpp_scalar(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::U8 => "uint8_t",
        ScalarType::I32 => "int32_t",
        ScalarType::I64 => "int64_t",
        ScalarType::U32 | ScalarType::Vertex => "uint32_t",
        ScalarType::U64 => "uint64_t",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
        ScalarType::Bool => "bool",
    }
}

fn scalar_size(ty: ScalarType) -> usize {
    match ty {
        ScalarType::Bool | ScalarType::U8 => 1,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 | ScalarType::Vertex => 4,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => 8,
    }
}

/// Analiza qué propiedades temporales pueden eliminarse completamente gracias a `fuse(@A, @B)`.
fn build_fusion_plans(
    analysis: &AlgoAnalysis,
    sched: &ResolvedSchedule,
) -> (HashMap<String, FusionPlan>, HashSet<String>) {
    let mut plans = HashMap::new();
    let mut eliminated_props = HashSet::new();

    for (st_a, st_b) in &sched.fusions {
        let info_a = &analysis.stages[st_a];
        let info_b = &analysis.stages[st_b];
        let mut elim = None;

        if let StageKindInfo::EdgeMap {
            dst_reduce: Some(red),
            ..
        } = &info_a.kind
        {
            let cand = &red.dst_prop;
            // Es eliminable si no es la propiedad retornada y ninguna otra etapa fuera de (A, B) la lee
            let is_ret = analysis.returned_prop.as_deref() == Some(cand.as_str());
            let read_elsewhere = analysis.stages.iter().any(|(name, st)| {
                name != st_a && name != st_b && st.reads_props.contains(cand)
            });
            if !is_ret && !read_elsewhere && info_b.reads_props.contains(cand) {
                elim = Some(cand.clone());
                eliminated_props.insert(cand.clone());
            }
        }

        plans.insert(
            st_a.clone(),
            FusionPlan {
                edge_stage: st_a.clone(),
                vertex_stage: st_b.clone(),
                eliminated_prop: elim,
            },
        );
    }

    (plans, eliminated_props)
}

fn cpp_value_type(ty: &ValueType) -> String {
    match ty {
        ValueType::Scalar(s) => cpp_scalar(*s).to_string(),
        ValueType::Struct(name) => name.clone(),
    }
}

fn emit_struct(out: &mut String, s: &StructDecl) {
    writeln!(out, "struct {} {{", s.name).unwrap();
    for field in &s.fields {
        writeln!(out, "    {} {};", cpp_value_type(&field.ty), field.name).unwrap();
    }
    writeln!(out, "}};\n").unwrap();
}

fn emit_fn(
    out: &mut String,
    f: &FnDecl,
    structs: &HashMap<String, StructDecl>,
) -> Result<(), CompileError> {
    let ret_cpp = match &f.ret_ty {
        TypeExpr::Void => "void".to_string(),
        TypeExpr::Scalar(s) => cpp_scalar(*s).to_string(),
        TypeExpr::Struct(name) => name.clone(),
        other => {
            return Err(CompileError(format!(
                "función '{}' tiene tipo de retorno {:?} no soportado",
                f.name, other
            )));
        }
    };
    write!(out, "inline {} {}(", ret_cpp, f.name).unwrap();
    emit_params(out, &f.params)?;
    writeln!(out, ") {{").unwrap();

    // Analizar parámetros mínimos para reutilizar EmitCtx completo dentro de `fn`
    let dummy_algo = AlgoDecl {
        name: f.name.clone(),
        params: f.params.clone(),
        ret_ty: f.ret_ty.clone(),
        body: f.body.clone(),
        span: f.span,
    };
    let analysis = analyze_algo(&dummy_algo)?;
    let resolved = ResolvedSchedule::default_for(&analysis);
    let mut ctx = EmitCtx {
        analysis: &analysis,
        sched: &resolved,
        structs,
        fusion_plans: HashMap::new(),
        eliminated_props: HashSet::new(),
        anon_counter: 0,
    };
    ctx.emit_block_stmts(out, &f.body.stmts, 1, None)?;
    writeln!(out, "}}\n").unwrap();
    Ok(())
}

fn emit_algo_kernel(
    out: &mut String,
    algo: &AlgoDecl,
    analysis: &AlgoAnalysis,
    sched: &ResolvedSchedule,
    structs: &HashMap<String, StructDecl>,
) -> Result<(), CompileError> {
    let (fusion_plans, eliminated_props) = build_fusion_plans(analysis, sched);

    writeln!(
        out,
        "// Algoritmo: {} | Schedule: {} | Props eliminadas por fusión: {:?}",
        algo.name, sched.name, eliminated_props
    )
    .unwrap();

    // 1. Tamaño estático exacto del Arena (excluye propiedades eliminadas por fusión!)
    let mut prop_bytes_per_v: usize = 0;
    let mut prop_count: usize = 0;
    for (pname, pi) in &analysis.props {
        if !pi.is_returned && !eliminated_props.contains(pname) {
            prop_bytes_per_v += scalar_size(pi.elem);
            prop_count += 1;
        }
    }
    let vset_count = analysis.vsets.len();

    writeln!(
        out,
        "inline size_t {}_arena_bytes(uint32_t num_vertices) {{",
        algo.name
    )
    .unwrap();
    writeln!(out, "    size_t n = static_cast<size_t>(num_vertices);").unwrap();
    writeln!(out, "    size_t words = (((n + 63u) >> 6) + 3u) & ~size_t(3u);").unwrap();
    writeln!(
        out,
        "    size_t bytes = n * {}u + {}u * graft::CACHE_LINE;",
        prop_bytes_per_v,
        prop_count + 4
    )
    .unwrap();
    writeln!(
        out,
        "    bytes += {}u * (graft::align_up((n + 8u) * sizeof(uint32_t)) + graft::align_up((words + 4u) * sizeof(uint64_t)));",
        vset_count
    )
    .unwrap();
    writeln!(out, "    return graft::align_up(bytes + 1024u);").unwrap();
    writeln!(out, "}}\n").unwrap();

    // 2. Firma del kernel zero-allocation `<AlgoName>_into(...)`
    match &algo.ret_ty {
        TypeExpr::Prop { elem, .. } => {
            write!(out, "inline void {}_into(", algo.name).unwrap();
            emit_params(out, &algo.params)?;
            if !algo.params.is_empty() {
                out.push_str(", ");
            }
            writeln!(
                out,
                "{}* GRAFT_RESTRICT _graft_out, graft::Arena& _arena) {{",
                cpp_scalar(*elem)
            )
            .unwrap();
        }
        TypeExpr::Scalar(s) => {
            write!(out, "inline {} {}_into(", cpp_scalar(*s), algo.name).unwrap();
            emit_params(out, &algo.params)?;
            if !algo.params.is_empty() {
                out.push_str(", ");
            }
            writeln!(out, "graft::Arena& _arena) {{").unwrap();
        }
        TypeExpr::Struct(name) => {
            write!(out, "inline {} {}_into(", name, algo.name).unwrap();
            emit_params(out, &algo.params)?;
            if !algo.params.is_empty() {
                out.push_str(", ");
            }
            writeln!(out, "graft::Arena& _arena) {{").unwrap();
        }
        TypeExpr::Void => {
            write!(out, "inline void {}_into(", algo.name).unwrap();
            emit_params(out, &algo.params)?;
            if !algo.params.is_empty() {
                out.push_str(", ");
            }
            writeln!(out, "graft::Arena& _arena) {{").unwrap();
        }
        other => {
            return Err(CompileError(format!(
                "tipo de retorno {:?} no soportado",
                other
            )));
        }
    }

    writeln!(out, "    _arena.reset();").unwrap();

    let uses_hybrid = sched
        .stages
        .values()
        .any(|s| matches!(s.direction, DirectionPolicy::Hybrid { .. }));
    if uses_hybrid {
        writeln!(out, "    bool _hybrid_in_pull = false;").unwrap();
    }

    let mut ctx = EmitCtx {
        analysis,
        sched,
        structs,
        fusion_plans,
        eliminated_props,
        anon_counter: 0,
    };

    ctx.emit_block_stmts(out, &algo.body.stmts, 1, None)?;

    writeln!(out, "}}\n").unwrap();
    Ok(())
}

fn emit_params(out: &mut String, params: &[Param]) -> Result<(), CompileError> {
    for (i, p) in params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        match &p.ty {
            TypeExpr::Graph { .. } => write!(out, "const graft::Graph& {}", p.name).unwrap(),
            TypeExpr::Scalar(s) => {
                if p.is_mut {
                    write!(out, "{}& {}", cpp_scalar(*s), p.name).unwrap()
                } else {
                    write!(out, "{} {}", cpp_scalar(*s), p.name).unwrap()
                }
            }
            TypeExpr::Struct(name) => {
                if p.is_mut {
                    write!(out, "{}& {}", name, p.name).unwrap()
                } else {
                    write!(out, "{} {}", name, p.name).unwrap()
                }
            }
            TypeExpr::Prop { elem, .. } => {
                write!(out, "{}* GRAFT_RESTRICT {}", cpp_scalar(*elem), p.name).unwrap()
            }
            TypeExpr::Arr { elem } | TypeExpr::Buf { elem } => {
                let cty = cpp_value_type(elem);
                if p.is_mut {
                    write!(out, "{}* GRAFT_RESTRICT {}", cty, p.name).unwrap()
                } else {
                    write!(out, "const {}* GRAFT_RESTRICT {}", cty, p.name).unwrap()
                }
            }
            TypeExpr::Mat { elem } => {
                write!(out, "graft::Mat<{}> {}", cpp_scalar(*elem), p.name).unwrap()
            }
            TypeExpr::Heap { key, val, is_max } => {
                let kty = cpp_scalar(*key);
                let vty = cpp_value_type(val);
                let max_s = if *is_max { "true" } else { "false" };
                if p.is_mut {
                    write!(out, "graft::FixedHeap<{}, {}, {}>& {}", kty, vty, max_s, p.name).unwrap()
                } else {
                    write!(out, "const graft::FixedHeap<{}, {}, {}>& {}", kty, vty, max_s, p.name).unwrap()
                }
            }
            other => {
                return Err(CompileError(format!(
                    "tipo de parámetro {:?} no soportado",
                    other
                )));
            }
        }
    }
    Ok(())
}

struct EmitCtx<'a> {
    analysis: &'a AlgoAnalysis,
    sched: &'a ResolvedSchedule,
    structs: &'a HashMap<String, StructDecl>,
    fusion_plans: HashMap<String, FusionPlan>,
    eliminated_props: HashSet<String>,
    anon_counter: usize,
}

impl<'a> EmitCtx<'a> {
    fn emit_e(&self, expr: &Expr) -> Result<String, CompileError> {
        emit_expr_with_structs(expr, Some(self.structs))
    }
    /// Emite una lista de sentencias detectando y aplicando fusiones `fuse(@A, @B)`
    /// con hoisting seguro de sentencias escalares intermedias.
    fn emit_block_stmts(
        &mut self,
        out: &mut String,
        stmts: &[Stmt],
        level: usize,
        emit_dst: Option<&str>,
    ) -> Result<(), CompileError> {
        let mut i = 0;
        while i < stmts.len() {
            // Comprobar si stmts[i] es la primera etapa de un FusionPlan
            if let StmtKind::DomainOp {
                label: Some(ref lbl_a),
                op: DomainOp::EdgeMap(ref em),
            } = stmts[i].kind
            {
                if let Some(plan) = self.fusion_plans.get(lbl_a).cloned() {
                    // Buscar stmts[j] correspondiente a plan.vertex_stage en el mismo bloque
                    let mut found_j = None;
                    for (j, st) in stmts.iter().enumerate().skip(i + 1) {
                        if let StmtKind::DomainOp {
                            label: Some(ref lbl_b),
                            op: DomainOp::VertexMap(_),
                        } = st.kind
                        {
                            if lbl_b == &plan.vertex_stage {
                                found_j = Some(j);
                                break;
                            }
                        }
                    }

                    if let Some(j) = found_j {
                        // Verificar que las sentencias intermedias i+1..j no dependan de la prop eliminada
                        let elim_name = plan.eliminated_prop.as_deref();
                        let safe_to_hoist = stmts[i + 1..j].iter().all(|mid| {
                            !matches!(mid.kind, StmtKind::DomainOp { .. })
                                && elim_name.map_or(true, |en| !stmt_mentions_ident(mid, en))
                        });

                        if safe_to_hoist {
                            let StmtKind::DomainOp {
                                op: DomainOp::VertexMap(ref vm),
                                ..
                            } = stmts[j].kind
                            else {
                                unreachable!()
                            };

                            // 1. Emitir sentencias escalares intermedias ANTES del bucle fusionado
                            for mid in &stmts[i + 1..j] {
                                self.emit_stmt(out, mid, level, emit_dst)?;
                            }

                            // 2. Emitir kernel fusionado (@edge_stage + @vertex_stage)
                            self.emit_fused_pull_and_vm(out, em, vm, &plan, level)?;
                            i = j + 1;
                            continue;
                        }
                    }
                }
            }

            self.emit_stmt(out, &stmts[i], level, emit_dst)?;
            i += 1;
        }
        Ok(())
    }

    fn emit_fused_pull_and_vm(
        &mut self,
        out: &mut String,
        em: &EdgeMapOp,
        vm: &VertexMapOp,
        plan: &FusionPlan,
        level: usize,
    ) -> Result<(), CompileError> {
        let st_a = &self.analysis.stages[&plan.edge_stage];
        let st_b = &self.analysis.stages[&plan.vertex_stage];
        let ss_a = self.sched.stages[&plan.edge_stage].clone();

        let StageKindInfo::EdgeMap {
            dst_reduce: Some(ref red),
            ..
        } = st_a.kind
        else {
            return Err(CompileError(format!(
                "fusión '@{}' + '@{}' requiere reducción sobre destino en '@{}'",
                plan.edge_stage, plan.vertex_stage, plan.edge_stage
            )));
        };

        let vm_reds = match &st_b.kind {
            StageKindInfo::VertexMap {
                scalar_reductions, ..
            } => scalar_reductions.as_slice(),
            _ => &[],
        };

        let dst_elem = self.analysis.props[&red.dst_prop].elem;
        let cty = cpp_scalar(dst_elem);
        let grain = parallel_min_grain(ss_a.parallel);
        let omp_pragma = build_omp_for_pragma(ss_a.parallel, vm_reds);

        indent(out, level);
        writeln!(
            out,
            "// @FUSED: @{} + @{} (elimina '{}' de DRAM y 1 barrera OpenMP)",
            plan.edge_stage, plan.vertex_stage, red.dst_prop
        )
        .unwrap();
        indent(out, level);
        writeln!(out, "{{").unwrap();

        let inner = level + 1;
        indent(out, inner);
        writeln!(
            out,
            "const int64_t _n = static_cast<int64_t>({}.num_vertices);",
            em.graph
        )
        .unwrap();
        indent(out, inner);
        writeln!(
            out,
            "const uint32_t* GRAFT_RESTRICT _in_row = {}.in_row_ptr;",
            em.graph
        )
        .unwrap();
        indent(out, inner);
        writeln!(
            out,
            "const uint32_t* GRAFT_RESTRICT _in_col = {}.in_col_idx;",
            em.graph
        )
        .unwrap();

        let emit_loop = |out: &mut String, pragma: Option<&str>, lvl: usize| -> Result<(), CompileError> {
            if let Some(p) = pragma {
                indent(out, lvl);
                writeln!(out, "{}", p).unwrap();
            }
            indent(out, lvl);
            writeln!(out, "for (int64_t _vi = 0; _vi < _n; ++_vi) {{").unwrap();
            indent(out, lvl + 1);
            writeln!(
                out,
                "const uint32_t {} = static_cast<uint32_t>(_vi);",
                em.dst_var
            )
            .unwrap();
            if vm.vertex_var != em.dst_var {
                indent(out, lvl + 1);
                writeln!(out, "const uint32_t {} = {};", vm.vertex_var, em.dst_var).unwrap();
            }
            indent(out, lvl + 1);
            writeln!(
                out,
                "const uint32_t _e_start = _in_row[{}]; const uint32_t _e_end = _in_row[{} + 1];",
                em.dst_var, em.dst_var
            )
            .unwrap();

            // Reducción pull en registros (cero lectura/escritura de next[v])
            if red.op == AssignOp::AddEq && ss_a.unroll >= 4 && ss_a.assoc_fp {
                indent(out, lvl + 1);
                writeln!(
                    out,
                    "{} _a0 = static_cast<{}>(0), _a1 = static_cast<{}>(0), _a2 = static_cast<{}>(0), _a3 = static_cast<{}>(0);",
                    cty, cty, cty, cty, cty
                )
                .unwrap();
                indent(out, lvl + 1);
                writeln!(out, "uint32_t _e = _e_start;").unwrap();
                if let Some(pf) = ss_a.prefetch_dist {
                    if let Some(src_prop) = find_indexed_prop_by_var(&red.rhs, &em.src_var) {
                        indent(out, lvl + 1);
                        writeln!(out, "if (_n > 8192 && _e_end - _e_start >= {}) {{", pf + 8).unwrap();
                        indent(out, lvl + 2);
                        writeln!(out, "for (; _e + {} < _e_end; _e += 4) {{", pf + 3).unwrap();
                        indent(out, lvl + 3);
                        writeln!(
                            out,
                            "GRAFT_PREFETCH_R(&{}[_in_col[_e + {}]]);",
                            src_prop, pf
                        )
                        .unwrap();
                        for k in 0..4 {
                            indent(out, lvl + 3);
                            writeln!(
                                out,
                                "{{ const uint32_t {} = _in_col[_e + {}]; _a{} += {}; }}",
                                em.src_var,
                                k,
                                k,
                                emit_expr(&red.rhs)?
                            )
                            .unwrap();
                        }
                        indent(out, lvl + 2);
                        writeln!(out, "}}").unwrap();
                        indent(out, lvl + 1);
                        writeln!(out, "}}").unwrap();
                    }
                }
                indent(out, lvl + 1);
                writeln!(out, "for (; _e + 3 < _e_end; _e += 4) {{").unwrap();
                for k in 0..4 {
                    indent(out, lvl + 2);
                    writeln!(
                        out,
                        "{{ const uint32_t {} = _in_col[_e + {}]; _a{} += {}; }}",
                        em.src_var,
                        k,
                        k,
                        emit_expr(&red.rhs)?
                    )
                    .unwrap();
                }
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{} _fused_acc = (_a0 + _a1) + (_a2 + _a3);", cty).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "for (; _e < _e_end; ++_e) {{").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "const uint32_t {} = _in_col[_e];", em.src_var).unwrap();
                indent(out, lvl + 2);
                writeln!(out, "_fused_acc += {};", emit_expr(&red.rhs)?).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
            } else {
                indent(out, lvl + 1);
                writeln!(out, "{} _fused_acc = static_cast<{}>(0);", cty, cty).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "for (uint32_t _e = _e_start; _e < _e_end; ++_e) {{").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "const uint32_t {} = _in_col[_e];", em.src_var).unwrap();
                indent(out, lvl + 2);
                writeln!(out, "_fused_acc += {};", emit_expr(&red.rhs)?).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
            }

            // Si la propiedad no fue eliminada, persistirla también
            if plan.eliminated_prop.is_none() {
                indent(out, lvl + 1);
                writeln!(out, "{}[{}] = _fused_acc;", red.dst_prop, em.dst_var).unwrap();
            }

            // Cuerpo de @vertex_stage sustituyendo `dst_prop[v]` directamente por registro `_fused_acc`
            for s in &vm.body.stmts {
                emit_stmt_with_prop_subst(
                    out,
                    s,
                    lvl + 1,
                    &red.dst_prop,
                    &vm.vertex_var,
                    "_fused_acc",
                )?;
            }

            indent(out, lvl);
            writeln!(out, "}}").unwrap();
            Ok(())
        };

        if let Some(ref pragma) = omp_pragma {
            indent(out, inner);
            writeln!(
                out,
                "if (static_cast<int64_t>({}.num_edges) >= {}) {{",
                em.graph, grain
            )
            .unwrap();
            emit_loop(out, Some(pragma.as_str()), inner + 1)?;
            indent(out, inner);
            writeln!(out, "}} else {{").unwrap();
            emit_loop(out, None, inner + 1)?;
            indent(out, inner);
            writeln!(out, "}}").unwrap();
        } else {
            emit_loop(out, None, inner)?;
        }

        indent(out, level);
        writeln!(out, "}}").unwrap();
        Ok(())
    }

    fn emit_stmt(
        &mut self,
        out: &mut String,
        stmt: &Stmt,
        level: usize,
        emit_dst: Option<&str>,
    ) -> Result<(), CompileError> {
        match &stmt.kind {
            StmtKind::VarDecl { name, ty, init } => {
                indent(out, level);
                let init_cpp = self.emit_e(init)?;
                match ty {
                    ValueType::Scalar(s) => {
                        writeln!(
                            out,
                            "{} {} = static_cast<{}>({});",
                            cpp_scalar(*s),
                            name,
                            cpp_scalar(*s),
                            init_cpp
                        )
                        .unwrap();
                    }
                    ValueType::Struct(sname) => {
                        writeln!(out, "{} {} = {};", sname, name, init_cpp).unwrap();
                    }
                }
            }
            StmtKind::PropDecl {
                name,
                elem,
                graph,
                init,
            } => {
                // Eliminación de array muerto tras fusión
                if self.eliminated_props.contains(name) {
                    indent(out, level);
                    writeln!(out, "// prop '{}' eliminada de DRAM por fusión", name).unwrap();
                    return Ok(());
                }

                let cty = cpp_scalar(*elem);
                let is_ret = self
                    .analysis
                    .returned_prop
                    .as_deref()
                    .map(|r| r == name)
                    .unwrap_or(false);
                indent(out, level);
                if is_ret {
                    writeln!(out, "{}* GRAFT_RESTRICT {} = _graft_out;", cty, name).unwrap();
                } else {
                    writeln!(
                        out,
                        "{}* GRAFT_RESTRICT {} = _arena.alloc<{}>({}.num_vertices);",
                        cty, name, cty, graph
                    )
                    .unwrap();
                }
                indent(out, level);
                writeln!(
                    out,
                    "const {} _init_{} = static_cast<{}>({});",
                    cty,
                    name,
                    cty,
                    emit_expr(init)?
                )
                .unwrap();
                let is_zero = match init.kind {
                    ExprKind::Int(0) => true,
                    ExprKind::Float(x) => x == 0.0,
                    _ => false,
                };
                if is_zero {
                    indent(out, level);
                    writeln!(
                        out,
                        "std::memset({}, 0, static_cast<size_t>({}.num_vertices) * sizeof({}));",
                        name, graph, cty
                    )
                    .unwrap();
                } else {
                    indent(out, level);
                    writeln!(
                        out,
                        "for (uint32_t _iv = 0; _iv < {}.num_vertices; ++_iv) {}[_iv] = _init_{};",
                        graph, name, name
                    )
                    .unwrap();
                }
            }
            StmtKind::VSetDecl { name, graph, init } => {
                indent(out, level);
                writeln!(
                    out,
                    "graft::VSet {}; {}.init(_arena, {}.num_vertices);",
                    name, name, graph
                )
                .unwrap();
                match init {
                    VSetInit::List(elems) => {
                        for e in elems {
                            indent(out, level);
                            writeln!(out, "{}.push_sparse({});", name, emit_expr(e)?).unwrap();
                        }
                    }
                    VSetInit::All => {
                        indent(out, level);
                        writeln!(
                            out,
                            "for (uint32_t _iv = 0; _iv < {}.num_vertices; ++_iv) {}.push_sparse(_iv);",
                            graph, name
                        )
                        .unwrap();
                    }
                }
            }
            StmtKind::BufDecl {
                name,
                elem,
                capacity,
            } => {
                let cty = cpp_value_type(elem);
                indent(out, level);
                writeln!(
                    out,
                    "{}* GRAFT_RESTRICT {} = _arena.alloc<{}>({});",
                    cty,
                    name,
                    cty,
                    self.emit_e(capacity)?
                )
                .unwrap();
            }
            StmtKind::ArrDecl {
                name,
                elem,
                len,
                init,
            } => {
                let cty = cpp_value_type(elem);
                indent(out, level);
                writeln!(out, "const size_t _len_{} = static_cast<size_t>({});", name, self.emit_e(len)?).unwrap();
                indent(out, level);
                writeln!(
                    out,
                    "{}* GRAFT_RESTRICT {} = _arena.alloc<{}>(_len_{});",
                    cty, name, cty, name
                )
                .unwrap();
                if let Some(init_e) = init {
                    let is_zero = match init_e.kind {
                        ExprKind::Int(0) => true,
                        ExprKind::Float(x) => x == 0.0,
                        _ => false,
                    };
                    indent(out, level);
                    if is_zero {
                        writeln!(out, "std::memset({}, 0, _len_{} * sizeof({}));", name, name, cty).unwrap();
                    } else if matches!(elem, ValueType::Scalar(_)) {
                        writeln!(
                            out,
                            "{{ const {} _iv = static_cast<{}>({}); for (size_t _i = 0; _i < _len_{}; ++_i) {}[_i] = _iv; }}",
                            cty, cty, self.emit_e(init_e)?, name, name
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            out,
                            "{{ const {} _iv = {}; for (size_t _i = 0; _i < _len_{}; ++_i) {}[_i] = _iv; }}",
                            cty, self.emit_e(init_e)?, name, name
                        )
                        .unwrap();
                    }
                }
            }
            StmtKind::MatDecl {
                name,
                elem,
                rows,
                cols,
                init,
            } => {
                let cty = cpp_scalar(*elem);
                indent(out, level);
                writeln!(
                    out,
                    "graft::Mat<{}> {} = graft::alloc_mat<{}>(_arena, static_cast<uint32_t>({}), static_cast<uint32_t>({}));",
                    cty,
                    name,
                    cty,
                    emit_expr(rows)?,
                    emit_expr(cols)?
                )
                .unwrap();
                if let Some(init_e) = init {
                    let is_zero = match init_e.kind {
                        ExprKind::Int(0) => true,
                        ExprKind::Float(x) => x == 0.0,
                        _ => false,
                    };
                    indent(out, level);
                    if is_zero {
                        writeln!(
                            out,
                            "std::memset({}.data, 0, static_cast<size_t>({}.rows) * static_cast<size_t>({}.cols) * sizeof({}));",
                            name, name, name, cty
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            out,
                            "{{ const {} _iv = static_cast<{}>({}); const size_t _tot = static_cast<size_t>({}.rows) * static_cast<size_t>({}.cols); for (size_t _i = 0; _i < _tot; ++_i) {}.data[_i] = _iv; }}",
                            cty, cty, emit_expr(init_e)?, name, name, name
                        )
                        .unwrap();
                    }
                }
            }
            StmtKind::HeapDecl {
                name,
                key_ty,
                val_ty,
                is_max,
                capacity,
            } => {
                let kty = cpp_scalar(*key_ty);
                let vty = cpp_value_type(val_ty);
                let max_s = if *is_max { "true" } else { "false" };
                indent(out, level);
                writeln!(
                    out,
                    "graft::FixedHeap<{}, {}, {}> {} = graft::alloc_heap<{}, {}, {}>(_arena, static_cast<uint32_t>({}));",
                    kty,
                    vty,
                    max_s,
                    name,
                    kty,
                    vty,
                    max_s,
                    self.emit_e(capacity)?
                )
                .unwrap();
            }
            StmtKind::Assign { target, op, value } => {
                // Dead-store elimination si escribe sobre una propiedad eliminada por fusión
                if let ExprKind::Index { base, .. } = &target.kind {
                    if let ExprKind::Ident(pname) = &base.kind {
                        if self.eliminated_props.contains(pname) {
                            return Ok(());
                        }
                    }
                }
                indent(out, level);
                let t = self.emit_e(target)?;
                let v = self.emit_e(value)?;
                match op {
                    AssignOp::Assign => writeln!(out, "{} = {};", t, v).unwrap(),
                    AssignOp::AddEq => writeln!(out, "{} += {};", t, v).unwrap(),
                    AssignOp::SubEq => writeln!(out, "{} -= {};", t, v).unwrap(),
                    AssignOp::MulEq => writeln!(out, "{} *= {};", t, v).unwrap(),
                    AssignOp::BitOrEq => writeln!(out, "{} |= {};", t, v).unwrap(),
                    AssignOp::BitAndEq => writeln!(out, "{} &= {};", t, v).unwrap(),
                    AssignOp::MinEq => writeln!(out, "{} = std::min({}, {});", t, t, v).unwrap(),
                    AssignOp::MaxEq => writeln!(out, "{} = std::max({}, {});", t, t, v).unwrap(),
                }
            }
            StmtKind::Expr(expr) => {
                if let ExprKind::Call { callee, args } = &expr.kind {
                    match callee.as_str() {
                        "emit" if args.len() == 1 => {
                            let dst = emit_dst.ok_or_else(|| {
                                CompileError("emit() fuera de edge_map con dst".to_string())
                            })?;
                            indent(out, level);
                            writeln!(out, "{}.push_sparse({});", dst, emit_expr(&args[0])?).unwrap();
                            return Ok(());
                        }
                        "swap" if args.len() == 2 => {
                            let a0 = emit_expr(&args[0])?;
                            let a1 = emit_expr(&args[1])?;
                            indent(out, level);
                            if self.analysis.vsets.contains_key(&a0) {
                                writeln!(out, "{}.swap_with({});", a0, a1).unwrap();
                            } else {
                                writeln!(out, "std::swap({}, {});", a0, a1).unwrap();
                            }
                            return Ok(());
                        }
                        "clear" if args.len() == 1 => {
                            indent(out, level);
                            writeln!(out, "{}.clear();", self.emit_e(&args[0])?).unwrap();
                            return Ok(());
                        }
                        "push" if args.len() == 3 => {
                            indent(out, level);
                            writeln!(
                                out,
                                "{}.push({}, {});",
                                self.emit_e(&args[0])?,
                                self.emit_e(&args[1])?,
                                self.emit_e(&args[2])?
                            )
                            .unwrap();
                            return Ok(());
                        }
                        "push" if args.len() == 2 => {
                            indent(out, level);
                            let v = self.emit_e(&args[1])?;
                            writeln!(out, "{}.push({}, {});", self.emit_e(&args[0])?, v, v).unwrap();
                            return Ok(());
                        }
                        "pop" if args.len() == 1 => {
                            indent(out, level);
                            writeln!(out, "{}.pop();", self.emit_e(&args[0])?).unwrap();
                            return Ok(());
                        }
                        "fill" if args.len() == 3 => {
                            let arr = emit_expr(&args[0])?;
                            let len = emit_expr(&args[1])?;
                            let val = emit_expr(&args[2])?;
                            let is_zero = match args[2].kind {
                                ExprKind::Int(0) => true,
                                ExprKind::Float(x) => x == 0.0,
                                _ => false,
                            };
                            indent(out, level);
                            if is_zero {
                                writeln!(out, "std::memset({}, 0, static_cast<size_t>({}) * sizeof(({})[0]));", arr, len, arr).unwrap();
                            } else {
                                writeln!(out, "for (int64_t _fi = 0; _fi < static_cast<int64_t>({}); ++_fi) {}[_fi] = {};", len, arr, val).unwrap();
                            }
                            return Ok(());
                        }
                        "topk_i32" if args.len() == 6 => {
                            // topk_i32(W, row_i, n, k, out_mat, scratch_u64)
                            indent(out, level);
                            writeln!(
                                out,
                                "graft::topk_i32_row({}.row({}), static_cast<int32_t>({}), static_cast<int32_t>({}), static_cast<int32_t>({}), {}.row({}), {});",
                                emit_expr(&args[0])?,
                                emit_expr(&args[1])?,
                                emit_expr(&args[2])?,
                                emit_expr(&args[1])?,
                                emit_expr(&args[3])?,
                                emit_expr(&args[4])?,
                                emit_expr(&args[1])?,
                                emit_expr(&args[5])?,
                            )
                            .unwrap();
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                indent(out, level);
                writeln!(out, "{};", self.emit_e(expr)?).unwrap();
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                indent(out, level);
                writeln!(out, "if ({}) {{", emit_expr(cond)?).unwrap();
                self.emit_block_stmts(out, &then_block.stmts, level + 1, emit_dst)?;
                indent(out, level);
                out.push('}');
                if let Some(eb) = else_branch {
                    match eb {
                        ElseBranch::ElseBlock(blk) => {
                            writeln!(out, " else {{").unwrap();
                            self.emit_block_stmts(out, &blk.stmts, level + 1, emit_dst)?;
                            indent(out, level);
                            writeln!(out, "}}").unwrap();
                        }
                        ElseBranch::ElseIf(elif) => {
                            out.push_str(" else ");
                            self.emit_stmt(out, elif, level, emit_dst)?;
                        }
                    }
                } else {
                    out.push('\n');
                }
            }
            StmtKind::While { cond, body } => {
                indent(out, level);
                writeln!(out, "while ({}) {{", emit_expr(cond)?).unwrap();
                self.emit_block_stmts(out, &body.stmts, level + 1, emit_dst)?;
                indent(out, level);
                writeln!(out, "}}").unwrap();
            }
            StmtKind::For {
                label,
                simd,
                var,
                source,
                body,
            } => {
                // Comprobar si `simd_for` coincide con cálculo vectorial AVX2 de distancias euclídeas
                if *simd {
                    if let ForSource::Range { start, end } = source {
                        if self.try_emit_simd_euclid_row(out, var, start, end, body, level)? {
                            return Ok(());
                        }
                    }
                }

                let ss = label
                    .as_ref()
                    .and_then(|l| self.sched.stages.get(l))
                    .cloned();

                match source {
                    ForSource::Range { start, end } => {
                        let s_cpp = emit_expr(start)?;
                        let e_cpp = emit_expr(end)?;
                        if let Some(ref st_sched) = ss {
                            if let Some(pragma) = build_omp_for_pragma(st_sched.parallel, &[]) {
                                let grain = parallel_min_grain(st_sched.parallel);
                                indent(out, level);
                                writeln!(
                                    out,
                                    "if ((static_cast<int64_t>({}) - static_cast<int64_t>({})) >= {}) {{",
                                    e_cpp, s_cpp, grain
                                )
                                .unwrap();
                                indent(out, level + 1);
                                writeln!(out, "{}", pragma).unwrap();
                                indent(out, level + 1);
                                writeln!(
                                    out,
                                    "for (int32_t {} = static_cast<int32_t>({}); {} < static_cast<int32_t>({}); ++{}) {{",
                                    var, s_cpp, var, e_cpp, var
                                )
                                .unwrap();
                                self.emit_block_stmts(out, &body.stmts, level + 2, emit_dst)?;
                                indent(out, level + 1);
                                writeln!(out, "}}").unwrap();
                                indent(out, level);
                                writeln!(out, "}} else {{").unwrap();
                                indent(out, level + 1);
                                writeln!(
                                    out,
                                    "for (int32_t {} = static_cast<int32_t>({}); {} < static_cast<int32_t>({}); ++{}) {{",
                                    var, s_cpp, var, e_cpp, var
                                )
                                .unwrap();
                                self.emit_block_stmts(out, &body.stmts, level + 2, emit_dst)?;
                                indent(out, level + 1);
                                writeln!(out, "}}").unwrap();
                                indent(out, level);
                                writeln!(out, "}}").unwrap();
                                return Ok(());
                            }
                        }
                        indent(out, level);
                        writeln!(
                            out,
                            "for (int32_t {} = static_cast<int32_t>({}); {} < static_cast<int32_t>({}); ++{}) {{",
                            var, s_cpp, var, e_cpp, var
                        )
                        .unwrap();
                    }
                    ForSource::Iter(e) => {
                        indent(out, level);
                        if let ExprKind::Call { callee, args } = &e.kind {
                            if callee == "neighbors" && args.len() == 2 {
                                let g = emit_expr(&args[0])?;
                                let u = emit_expr(&args[1])?;
                                writeln!(
                                    out,
                                    "for (uint32_t _ne = {}.out_row_ptr[{}]; _ne < {}.out_row_ptr[({}) + 1]; ++_ne) {{",
                                    g, u, g, u
                                )
                                .unwrap();
                                indent(out, level + 1);
                                writeln!(out, "uint32_t {} = {}.out_col_idx[_ne];", var, g).unwrap();
                            } else {
                                return Err(CompileError(format!(
                                    "iterador '{}' no soportado aún en for",
                                    callee
                                )));
                            }
                        } else {
                            return Err(CompileError(
                                "for-in espera rango `a..b` o `neighbors(G, u)`".to_string(),
                            ));
                        }
                    }
                }
                self.emit_block_stmts(out, &body.stmts, level + 1, emit_dst)?;
                indent(out, level);
                writeln!(out, "}}").unwrap();
            }
            StmtKind::ArgMin {
                start,
                end,
                mask_arr,
                mask_eq,
                val_arr,
                out_idx,
                out_val,
                ..
            } => {
                let m_ptr = mask_arr.as_deref().unwrap_or("nullptr");
                let m_eq = mask_eq.unwrap_or(0);
                indent(out, level);
                writeln!(
                    out,
                    "graft::argmin_masked_f64({}, {}, static_cast<int32_t>({}), static_cast<int32_t>({}), static_cast<uint8_t>({}), {}, {});",
                    val_arr,
                    m_ptr,
                    emit_expr(start)?,
                    emit_expr(end)?,
                    m_eq,
                    out_idx,
                    out_val
                )
                .unwrap();
            }
            StmtKind::RelaxMin {
                var,
                start,
                end,
                mask_arr,
                mask_eq,
                key_arr,
                val_expr,
                tag_arr,
                tag_expr,
            } => {
                // Patrón AVX2: `f64(W[u, v]) + piu + pi[v]` (o `((f64(W[u, v]) + piu) + pi[v])`)
                if let Some((mat_name, row_expr, scalar_expr, pi_arr)) =
                    match_mat_pi_relax(val_expr, var)
                {
                    let m_ptr = mask_arr.as_deref().unwrap_or("nullptr");
                    let m_eq = mask_eq.unwrap_or(0);
                    let t_ptr = tag_arr.as_deref().unwrap_or("nullptr");
                    let t_val = match tag_expr {
                        Some(te) => emit_expr(te)?,
                        None => "0".to_string(),
                    };
                    indent(out, level);
                    writeln!(
                        out,
                        "graft::relax_min_mat_pi_f64_avx2({}.row({}), {}, {}, static_cast<uint8_t>({}), static_cast<double>({}), {}, {}, static_cast<int32_t>({}), static_cast<int32_t>({}), static_cast<int32_t>({}));",
                        mat_name,
                        emit_expr(&row_expr)?,
                        pi_arr,
                        m_ptr,
                        m_eq,
                        emit_expr(&scalar_expr)?,
                        key_arr,
                        t_ptr,
                        t_val,
                        emit_expr(start)?,
                        emit_expr(end)?
                    )
                    .unwrap();
                } else {
                    // Fallback escalar limpio
                    indent(out, level);
                    writeln!(
                        out,
                        "for (int32_t {} = static_cast<int32_t>({}); {} < static_cast<int32_t>({}); ++{}) {{",
                        var,
                        emit_expr(start)?,
                        var,
                        emit_expr(end)?,
                        var
                    )
                    .unwrap();
                    if let (Some(ma), Some(me)) = (mask_arr, mask_eq) {
                        indent(out, level + 1);
                        writeln!(out, "if ({}[{}] != {}) continue;", ma, var, me).unwrap();
                    }
                    indent(out, level + 1);
                    writeln!(out, "auto _rcand = {};", emit_expr(val_expr)?).unwrap();
                    indent(out, level + 1);
                    writeln!(out, "if (_rcand < {}[{}]) {{", key_arr, var).unwrap();
                    indent(out, level + 2);
                    writeln!(out, "{}[{}] = _rcand;", key_arr, var).unwrap();
                    if let (Some(ta), Some(te)) = (tag_arr, tag_expr) {
                        indent(out, level + 2);
                        writeln!(out, "{}[{}] = {};", ta, var, emit_expr(te)?).unwrap();
                    }
                    indent(out, level + 1);
                    writeln!(out, "}}").unwrap();
                    indent(out, level);
                    writeln!(out, "}}").unwrap();
                }
            }
            StmtKind::DomainOp { label, op } => {
                let stage_name = match label {
                    Some(l) => l.clone(),
                    None => {
                        let s = format!("__anon_{}", self.anon_counter);
                        self.anon_counter += 1;
                        s
                    }
                };
                let ss = self
                    .sched
                    .stages
                    .get(&stage_name)
                    .cloned()
                    .unwrap_or_default();
                let st_info = &self.analysis.stages[&stage_name];

                indent(out, level);
                writeln!(out, "// @stage: {}", stage_name).unwrap();

                match op {
                    DomainOp::VertexMap(vm) => {
                        let reds = match &st_info.kind {
                            StageKindInfo::VertexMap {
                                scalar_reductions, ..
                            } => scalar_reductions.as_slice(),
                            _ => &[],
                        };
                        self.emit_vertex_map(out, vm, &ss, reds, level)?;
                    }
                    DomainOp::EdgeMap(em) => {
                        self.emit_edge_map(out, em, st_info, &ss, level)?;
                    }
                }
            }
            StmtKind::Break => {
                indent(out, level);
                writeln!(out, "break;").unwrap();
            }
            StmtKind::Continue => {
                indent(out, level);
                writeln!(out, "continue;").unwrap();
            }
            StmtKind::Return(opt) => {
                indent(out, level);
                if self.analysis.returned_prop.is_some() {
                    writeln!(out, "return;").unwrap();
                } else if let Some(e) = opt {
                    writeln!(out, "return {};", self.emit_e(e)?).unwrap();
                } else {
                    writeln!(out, "return;").unwrap();
                }
            }
        }
        Ok(())
    }

    fn emit_vertex_map(
        &mut self,
        out: &mut String,
        vm: &VertexMapOp,
        ss: &StageSchedule,
        scalar_reds: &[(String, AssignOp, ScalarType)],
        level: usize,
    ) -> Result<(), CompileError> {
        // Intentar bajar directamente a intrínsecos AVX2 (8-wide float) si `vectorize = avx2` y sin subset
        if ss.vectorize_avx2 && vm.subset.is_none() {
            if let Some(avx_plan) = try_build_avx2_vm_plan(
                vm,
                self.analysis,
                &self.eliminated_props,
                scalar_reds,
            ) {
                return self.emit_vertex_map_avx2(out, vm, ss, &avx_plan, level);
            }
        }

        let omp_clause = build_omp_for_pragma(ss.parallel, scalar_reds);
        let grain = parallel_min_grain(ss.parallel);

        indent(out, level);
        writeln!(out, "{{").unwrap();
        let inner = level + 1;

        if let Some(sub) = &vm.subset {
            indent(out, inner);
            writeln!(out, "{}.to_sparse();", sub).unwrap();
            indent(out, inner);
            writeln!(out, "const int64_t _vm_n = static_cast<int64_t>({}.size());", sub).unwrap();
        } else {
            indent(out, inner);
            writeln!(
                out,
                "const int64_t _vm_n = static_cast<int64_t>({}.num_vertices);",
                vm.graph
            )
            .unwrap();
        }

        let emit_vm_loop = |this: &mut Self, out: &mut String, pragma: Option<&str>, lvl: usize| -> Result<(), CompileError> {
            if let Some(p) = pragma {
                indent(out, lvl);
                writeln!(out, "{}", p).unwrap();
            }
            indent(out, lvl);
            writeln!(out, "for (int64_t _vi = 0; _vi < _vm_n; ++_vi) {{").unwrap();
            indent(out, lvl + 1);
            if let Some(sub) = &vm.subset {
                writeln!(out, "const uint32_t {} = {}.sparse[_vi];", vm.vertex_var, sub).unwrap();
            } else {
                writeln!(
                    out,
                    "const uint32_t {} = static_cast<uint32_t>(_vi);",
                    vm.vertex_var
                )
                .unwrap();
            }
            for s in &vm.body.stmts {
                this.emit_stmt(out, s, lvl + 1, None)?;
            }
            indent(out, lvl);
            writeln!(out, "}}").unwrap();
            Ok(())
        };

        if let Some(pragma) = &omp_clause {
            indent(out, inner);
            writeln!(out, "if (_vm_n >= {}) {{", grain).unwrap();
            emit_vm_loop(self, out, Some(pragma.as_str()), inner + 1)?;
            indent(out, inner);
            writeln!(out, "}} else {{").unwrap();
            emit_vm_loop(self, out, None, inner + 1)?;
            indent(out, inner);
            writeln!(out, "}}").unwrap();
        } else {
            emit_vm_loop(self, out, None, inner)?;
        }

        indent(out, level);
        writeln!(out, "}}").unwrap();
        Ok(())
    }

    /// Emite un bucle `vertex_map` explícitamente vectorizado en AVX2 (8 floats/iteración)
    /// con epílogo escalar para `N % 8` y dual-versioning OpenMP por `min_grain`.
    fn emit_vertex_map_avx2(
        &mut self,
        out: &mut String,
        vm: &VertexMapOp,
        ss: &StageSchedule,
        plan: &Avx2VmPlan,
        level: usize,
    ) -> Result<(), CompileError> {
        let grain = parallel_min_grain(ss.parallel);
        let is_par = !matches!(ss.parallel, ParallelPolicy::Serial);

        indent(out, level);
        writeln!(out, "// [AVX2 8-wide float SIMD + dual-versioning]").unwrap();
        indent(out, level);
        writeln!(out, "{{").unwrap();
        let inner = level + 1;
        indent(out, inner);
        writeln!(
            out,
            "const int64_t _vm_n = static_cast<int64_t>({}.num_vertices);",
            vm.graph
        )
        .unwrap();
        indent(out, inner);
        writeln!(out, "const int64_t _vm_vec = _vm_n & ~int64_t(7);").unwrap();

        let emit_avx_body = |out: &mut String, lvl: usize| {
            for line in &plan.vec_lines {
                indent(out, lvl);
                writeln!(out, "{}", line).unwrap();
            }
        };

        let emit_scalar_tail = |this: &mut Self, out: &mut String, start_expr: &str, lvl: usize| -> Result<(), CompileError> {
            indent(out, lvl);
            writeln!(out, "for (int64_t _vi = {}; _vi < _vm_n; ++_vi) {{", start_expr).unwrap();
            indent(out, lvl + 1);
            writeln!(out, "const uint32_t {} = static_cast<uint32_t>(_vi);", vm.vertex_var).unwrap();
            for s in &vm.body.stmts {
                this.emit_stmt(out, s, lvl + 1, None)?;
            }
            indent(out, lvl);
            writeln!(out, "}}").unwrap();
            Ok(())
        };

        indent(out, inner);
        writeln!(out, "#if defined(__AVX2__)").unwrap();
        if is_par {
            indent(out, inner);
            writeln!(out, "if (_vm_n >= {}) {{", grain).unwrap();
            // Paralelo + AVX2 con acumulador vectorial privado por hilo
            if let Some(ref rvar) = plan.red_scalar {
                indent(out, inner + 1);
                writeln!(out, "float _avx_red_total = 0.0f;").unwrap();
                indent(out, inner + 1);
                writeln!(out, "#pragma omp parallel reduction(+:_avx_red_total)").unwrap();
                indent(out, inner + 1);
                writeln!(out, "{{").unwrap();
                indent(out, inner + 2);
                writeln!(out, "__m256 _vred = _mm256_setzero_ps();").unwrap();
                for init_l in &plan.vec_inits {
                    indent(out, inner + 2);
                    writeln!(out, "{}", init_l).unwrap();
                }
                indent(out, inner + 2);
                writeln!(out, "#pragma omp for schedule(static) nowait").unwrap();
                indent(out, inner + 2);
                writeln!(out, "for (int64_t _vi = 0; _vi < _vm_vec; _vi += 8) {{").unwrap();
                emit_avx_body(out, inner + 3);
                indent(out, inner + 2);
                writeln!(out, "}}").unwrap();
                indent(out, inner + 2);
                writeln!(out, "_avx_red_total += graft::hsum256_ps(_vred);").unwrap();
                indent(out, inner + 1);
                writeln!(out, "}}").unwrap();
                indent(out, inner + 1);
                writeln!(out, "{} += _avx_red_total;", rvar).unwrap();
            } else {
                indent(out, inner + 1);
                writeln!(out, "#pragma omp parallel").unwrap();
                indent(out, inner + 1);
                writeln!(out, "{{").unwrap();
                for init_l in &plan.vec_inits {
                    indent(out, inner + 2);
                    writeln!(out, "{}", init_l).unwrap();
                }
                indent(out, inner + 2);
                writeln!(out, "#pragma omp for schedule(static) nowait").unwrap();
                indent(out, inner + 2);
                writeln!(out, "for (int64_t _vi = 0; _vi < _vm_vec; _vi += 8) {{").unwrap();
                emit_avx_body(out, inner + 3);
                indent(out, inner + 2);
                writeln!(out, "}}").unwrap();
                indent(out, inner + 1);
                writeln!(out, "}}").unwrap();
            }
            emit_scalar_tail(self, out, "_vm_vec", inner + 1)?;
            indent(out, inner);
            writeln!(out, "}} else {{").unwrap();
            // Serie + AVX2 (cero llamadas a libomp)
            if plan.red_scalar.is_some() {
                indent(out, inner + 1);
                writeln!(out, "__m256 _vred = _mm256_setzero_ps();").unwrap();
            }
            for init_l in &plan.vec_inits {
                indent(out, inner + 1);
                writeln!(out, "{}", init_l).unwrap();
            }
            indent(out, inner + 1);
            writeln!(out, "for (int64_t _vi = 0; _vi < _vm_vec; _vi += 8) {{").unwrap();
            emit_avx_body(out, inner + 2);
            indent(out, inner + 1);
            writeln!(out, "}}").unwrap();
            if let Some(ref rvar) = plan.red_scalar {
                indent(out, inner + 1);
                writeln!(out, "{} += graft::hsum256_ps(_vred);", rvar).unwrap();
            }
            emit_scalar_tail(self, out, "_vm_vec", inner + 1)?;
            indent(out, inner);
            writeln!(out, "}}").unwrap();
        } else {
            if plan.red_scalar.is_some() {
                indent(out, inner);
                writeln!(out, "__m256 _vred = _mm256_setzero_ps();").unwrap();
            }
            for init_l in &plan.vec_inits {
                indent(out, inner);
                writeln!(out, "{}", init_l).unwrap();
            }
            indent(out, inner);
            writeln!(out, "for (int64_t _vi = 0; _vi < _vm_vec; _vi += 8) {{").unwrap();
            emit_avx_body(out, inner + 1);
            indent(out, inner);
            writeln!(out, "}}").unwrap();
            if let Some(ref rvar) = plan.red_scalar {
                indent(out, inner);
                writeln!(out, "{} += graft::hsum256_ps(_vred);", rvar).unwrap();
            }
            emit_scalar_tail(self, out, "_vm_vec", inner)?;
        }
        indent(out, inner);
        writeln!(out, "#else").unwrap();
        emit_scalar_tail(self, out, "0", inner)?;
        indent(out, inner);
        writeln!(out, "#endif").unwrap();

        indent(out, level);
        writeln!(out, "}}").unwrap();
        Ok(())
    }

    fn emit_edge_map(
        &mut self,
        out: &mut String,
        em: &EdgeMapOp,
        st_info: &crate::ir::StageInfo,
        ss: &StageSchedule,
        level: usize,
    ) -> Result<(), CompileError> {
        let StageKindInfo::EdgeMap {
            one_shot_cond,
            dst_reduce,
            ..
        } = &st_info.kind
        else {
            unreachable!()
        };

        if let Some(red) = dst_reduce {
            return self.emit_edge_map_reduce(out, em, red, ss, level);
        }

        if let (Some(oneshot), Some(src_set), Some(dst_set)) =
            (one_shot_cond, &em.src_set, &em.dst_set)
        {
            return self.emit_edge_map_oneshot(out, em, oneshot, src_set, dst_set, ss, level);
        }

        self.emit_edge_map_generic_push(out, em, level)
    }

    fn emit_edge_map_reduce(
        &mut self,
        out: &mut String,
        em: &EdgeMapOp,
        red: &crate::ir::EdgeReducePattern,
        ss: &StageSchedule,
        level: usize,
    ) -> Result<(), CompileError> {
        let dst_elem = self.analysis.props[&red.dst_prop].elem;
        let cty = cpp_scalar(dst_elem);
        let grain = parallel_min_grain(ss.parallel);

        match ss.direction {
            DirectionPolicy::Pull => {
                indent(out, level);
                writeln!(out, "{{").unwrap();
                indent(out, level + 1);
                writeln!(
                    out,
                    "const int64_t _n = static_cast<int64_t>({}.num_vertices);",
                    em.graph
                )
                .unwrap();

                // Si `tile = src_range(...)` está configurado y el grafo trae SegmentedCSC, usar L2 blocking!
                if let TilePolicy::SrcRange { block_kb } = ss.tile {
                    indent(out, level + 1);
                    writeln!(
                        out,
                        "// [L2 Cache Blocking: tile = src_range(block_kb = {})]",
                        block_kb
                    )
                    .unwrap();
                    indent(out, level + 1);
                    writeln!(
                        out,
                        "if ({}.seg_csc != nullptr && {}.seg_csc->valid()) {{",
                        em.graph, em.graph
                    )
                    .unwrap();
                    let t_lvl = level + 2;
                    indent(out, t_lvl);
                    writeln!(out, "const graft::SegmentedCSC* _sc = {}.seg_csc;", em.graph).unwrap();
                    indent(out, t_lvl);
                    writeln!(out, "const size_t _stride = static_cast<size_t>(_n) + 1u;").unwrap();
                    indent(out, t_lvl);
                    writeln!(out, "const uint32_t* GRAFT_RESTRICT _scol = _sc->seg_col_idx;").unwrap();

                    let is_par = !matches!(ss.parallel, ParallelPolicy::Serial);
                    let chunk = match ss.parallel {
                        ParallelPolicy::OmpDynamic { chunk, .. } => chunk.max(64),
                        _ => 256,
                    };

                    let emit_seg_kernel = |out: &mut String, par: bool, l: usize| -> Result<(), CompileError> {
                        if par {
                            indent(out, l);
                            writeln!(out, "#pragma omp parallel").unwrap();
                            indent(out, l);
                            writeln!(out, "{{").unwrap();
                        }
                        let b = if par { l + 1 } else { l };
                        indent(out, b);
                        writeln!(out, "for (uint32_t _seg = 0; _seg < _sc->num_segments; ++_seg) {{").unwrap();
                        indent(out, b + 1);
                        writeln!(
                            out,
                            "const uint32_t* GRAFT_RESTRICT _srp = _sc->seg_row_ptr + static_cast<size_t>(_seg) * _stride;"
                        )
                        .unwrap();
                        if par {
                            indent(out, b + 1);
                            writeln!(out, "#pragma omp for schedule(dynamic, {})", chunk).unwrap();
                        }
                        indent(out, b + 1);
                        writeln!(out, "for (int64_t _vi = 0; _vi < _n; ++_vi) {{").unwrap();
                        indent(out, b + 2);
                        writeln!(out, "const uint32_t {} = static_cast<uint32_t>(_vi);", em.dst_var).unwrap();
                        indent(out, b + 2);
                        writeln!(out, "const uint32_t _es = _srp[{}]; const uint32_t _ee = _srp[{} + 1];", em.dst_var, em.dst_var).unwrap();
                        if red.op == AssignOp::AddEq && ss.unroll >= 4 && ss.assoc_fp {
                            indent(out, b + 2);
                            writeln!(
                                out,
                                "{} _a0 = (_seg == 0u) ? static_cast<{}>(0) : {}[{}], _a1 = 0, _a2 = 0, _a3 = 0;",
                                cty, cty, red.dst_prop, em.dst_var
                            )
                            .unwrap();
                            indent(out, b + 2);
                            writeln!(out, "uint32_t _e = _es;").unwrap();
                            indent(out, b + 2);
                            writeln!(out, "for (; _e + 3 < _ee; _e += 4) {{").unwrap();
                            for k in 0..4 {
                                indent(out, b + 3);
                                writeln!(
                                    out,
                                    "{{ const uint32_t {} = _scol[_e + {}]; _a{} += {}; }}",
                                    em.src_var,
                                    k,
                                    k,
                                    emit_expr(&red.rhs)?
                                )
                                .unwrap();
                            }
                            indent(out, b + 2);
                            writeln!(out, "}}").unwrap();
                            indent(out, b + 2);
                            writeln!(out, "{} _acc = (_a0 + _a1) + (_a2 + _a3);", cty).unwrap();
                            indent(out, b + 2);
                            writeln!(out, "for (; _e < _ee; ++_e) {{").unwrap();
                            indent(out, b + 3);
                            writeln!(out, "const uint32_t {} = _scol[_e]; _acc += {};", em.src_var, emit_expr(&red.rhs)?).unwrap();
                            indent(out, b + 2);
                            writeln!(out, "}}").unwrap();
                            indent(out, b + 2);
                            writeln!(out, "{}[{}] = _acc;", red.dst_prop, em.dst_var).unwrap();
                        } else {
                            indent(out, b + 2);
                            writeln!(
                                out,
                                "{} _acc = (_seg == 0u) ? static_cast<{}>(0) : {}[{}];",
                                cty, cty, red.dst_prop, em.dst_var
                            )
                            .unwrap();
                            indent(out, b + 2);
                            writeln!(out, "for (uint32_t _e = _es; _e < _ee; ++_e) {{").unwrap();
                            indent(out, b + 3);
                            writeln!(out, "const uint32_t {} = _scol[_e]; _acc += {};", em.src_var, emit_expr(&red.rhs)?).unwrap();
                            indent(out, b + 2);
                            writeln!(out, "}}").unwrap();
                            indent(out, b + 2);
                            writeln!(out, "{}[{}] = _acc;", red.dst_prop, em.dst_var).unwrap();
                        }
                        indent(out, b + 1);
                        writeln!(out, "}}").unwrap();
                        indent(out, b);
                        writeln!(out, "}}").unwrap();
                        if par {
                            indent(out, l);
                            writeln!(out, "}}").unwrap();
                        }
                        Ok(())
                    };

                    if is_par {
                        indent(out, t_lvl);
                        writeln!(
                            out,
                            "if (static_cast<int64_t>({}.num_edges) >= {}) {{",
                            em.graph, grain
                        )
                        .unwrap();
                        emit_seg_kernel(out, true, t_lvl + 1)?;
                        indent(out, t_lvl);
                        writeln!(out, "}} else {{").unwrap();
                        emit_seg_kernel(out, false, t_lvl + 1)?;
                        indent(out, t_lvl);
                        writeln!(out, "}}").unwrap();
                    } else {
                        emit_seg_kernel(out, false, t_lvl)?;
                    }
                    indent(out, level + 1);
                    writeln!(out, "}} else {{").unwrap();
                    self.emit_standard_pull_reduce(out, em, red, ss, cty, grain, level + 2)?;
                    indent(out, level + 1);
                    writeln!(out, "}}").unwrap();
                } else {
                    self.emit_standard_pull_reduce(out, em, red, ss, cty, grain, level + 1)?;
                }

                indent(out, level);
                writeln!(out, "}}").unwrap();
                Ok(())
            }
            DirectionPolicy::Push | DirectionPolicy::Hybrid { .. } => {
                if red.op == AssignOp::MinEq && build_omp_for_pragma(ss.parallel, &[]).is_some() {
                    let pragma = build_omp_for_pragma(ss.parallel, &[]).unwrap();
                    let wty = self.analysis.graphs.get(&em.graph).and_then(|g| g.weight);
                    let rhs_s = emit_expr(&red.rhs)?;
                    indent(out, level);
                    writeln!(out, "{{").unwrap();
                    if let Some(src_set) = &em.src_set {
                        indent(out, level + 1);
                        writeln!(out, "{}.to_sparse();", src_set).unwrap();
                        indent(out, level + 1);
                        writeln!(out, "const int64_t _fn = static_cast<int64_t>({}.size());", src_set).unwrap();
                        indent(out, level + 1);
                        writeln!(out, "{}", pragma).unwrap();
                        indent(out, level + 1);
                        writeln!(out, "for (int64_t _fi = 0; _fi < _fn; ++_fi) {{").unwrap();
                        indent(out, level + 2);
                        writeln!(out, "const uint32_t {} = {}.sparse[_fi];", em.src_var, src_set).unwrap();
                    } else {
                        indent(out, level + 1);
                        writeln!(out, "const int64_t _fn = static_cast<int64_t>({}.num_vertices);", em.graph).unwrap();
                        indent(out, level + 1);
                        writeln!(out, "{}", pragma).unwrap();
                        indent(out, level + 1);
                        writeln!(out, "for (int64_t _fi = 0; _fi < _fn; ++_fi) {{").unwrap();
                        indent(out, level + 2);
                        writeln!(out, "const uint32_t {} = static_cast<uint32_t>(_fi);", em.src_var).unwrap();
                    }
                    indent(out, level + 2);
                    writeln!(
                        out,
                        "for (uint32_t _e = {}.out_row_ptr[{}]; _e < {}.out_row_ptr[{} + 1]; ++_e) {{",
                        em.graph, em.src_var, em.graph, em.src_var
                    )
                    .unwrap();
                    indent(out, level + 3);
                    writeln!(out, "const uint32_t {} = {}.out_col_idx[_e];", em.dst_var, em.graph).unwrap();
                    if let (Some(wvar), Some(wt)) = (&em.weight_var, wty) {
                        indent(out, level + 3);
                        writeln!(
                            out,
                            "const {} {} = {}.out_weight<{}>(_e);",
                            cpp_scalar(wt),
                            wvar,
                            em.graph,
                            cpp_scalar(wt)
                        )
                        .unwrap();
                    }
                    indent(out, level + 3);
                    writeln!(
                        out,
                        "graft::atomic_min(&{}[{}], static_cast<{}>({}));",
                        red.dst_prop, em.dst_var, cty, rhs_s
                    )
                    .unwrap();
                    indent(out, level + 2);
                    writeln!(out, "}}").unwrap();
                    indent(out, level + 1);
                    writeln!(out, "}}").unwrap();
                    indent(out, level);
                    writeln!(out, "}}").unwrap();
                    Ok(())
                } else {
                    self.emit_edge_map_generic_push(out, em, level)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_standard_pull_reduce(
        &self,
        out: &mut String,
        em: &EdgeMapOp,
        red: &crate::ir::EdgeReducePattern,
        ss: &StageSchedule,
        cty: &str,
        grain: i64,
        level: usize,
    ) -> Result<(), CompileError> {
        indent(out, level);
        writeln!(
            out,
            "const uint32_t* GRAFT_RESTRICT _in_row = {}.in_row_ptr;",
            em.graph
        )
        .unwrap();
        indent(out, level);
        writeln!(
            out,
            "const uint32_t* GRAFT_RESTRICT _in_col = {}.in_col_idx;",
            em.graph
        )
        .unwrap();

        let emit_pull_loop = |out: &mut String, pragma: Option<&str>, lvl: usize| -> Result<(), CompileError> {
            if let Some(p) = pragma {
                indent(out, lvl);
                writeln!(out, "{}", p).unwrap();
            }
            indent(out, lvl);
            writeln!(out, "for (int64_t _vi = 0; _vi < _n; ++_vi) {{").unwrap();
            indent(out, lvl + 1);
            writeln!(out, "const uint32_t {} = static_cast<uint32_t>(_vi);", em.dst_var).unwrap();
            indent(out, lvl + 1);
            writeln!(
                out,
                "const uint32_t _e_start = _in_row[{}]; const uint32_t _e_end = _in_row[{} + 1];",
                em.dst_var, em.dst_var
            )
            .unwrap();

            if red.op == AssignOp::AddEq && ss.unroll >= 4 && ss.assoc_fp {
                indent(out, lvl + 1);
                writeln!(
                    out,
                    "{} _a0 = {}[{}], _a1 = static_cast<{}>(0), _a2 = static_cast<{}>(0), _a3 = static_cast<{}>(0);",
                    cty, red.dst_prop, em.dst_var, cty, cty, cty
                )
                .unwrap();
                indent(out, lvl + 1);
                writeln!(out, "uint32_t _e = _e_start;").unwrap();
                if let Some(pf) = ss.prefetch_dist {
                    if let Some(src_prop) = find_indexed_prop_by_var(&red.rhs, &em.src_var) {
                        indent(out, lvl + 1);
                        writeln!(out, "if (_n > 8192 && _e_end - _e_start >= {}) {{", pf + 8).unwrap();
                        indent(out, lvl + 2);
                        writeln!(out, "for (; _e + {} < _e_end; _e += 4) {{", pf + 3).unwrap();
                        indent(out, lvl + 3);
                        writeln!(out, "GRAFT_PREFETCH_R(&{}[_in_col[_e + {}]]);", src_prop, pf).unwrap();
                        for k in 0..4 {
                            indent(out, lvl + 3);
                            writeln!(
                                out,
                                "{{ const uint32_t {} = _in_col[_e + {}]; _a{} += {}; }}",
                                em.src_var,
                                k,
                                k,
                                emit_expr(&red.rhs)?
                            )
                            .unwrap();
                        }
                        indent(out, lvl + 2);
                        writeln!(out, "}}").unwrap();
                        indent(out, lvl + 1);
                        writeln!(out, "}}").unwrap();
                    }
                }
                indent(out, lvl + 1);
                writeln!(out, "for (; _e + 3 < _e_end; _e += 4) {{").unwrap();
                for k in 0..4 {
                    indent(out, lvl + 2);
                    writeln!(
                        out,
                        "{{ const uint32_t {} = _in_col[_e + {}]; _a{} += {}; }}",
                        em.src_var,
                        k,
                        k,
                        emit_expr(&red.rhs)?
                    )
                    .unwrap();
                }
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{} _acc = (_a0 + _a1) + (_a2 + _a3);", cty).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "for (; _e < _e_end; ++_e) {{").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "const uint32_t {} = _in_col[_e];", em.src_var).unwrap();
                indent(out, lvl + 2);
                writeln!(out, "_acc += {};", emit_expr(&red.rhs)?).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{}[{}] = _acc;", red.dst_prop, em.dst_var).unwrap();
            } else {
                indent(out, lvl + 1);
                writeln!(out, "{} _acc = {}[{}];", cty, red.dst_prop, em.dst_var).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "for (uint32_t _e = _e_start; _e < _e_end; ++_e) {{").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "const uint32_t {} = _in_col[_e];", em.src_var).unwrap();
                if let Some(wvar) = &em.weight_var {
                    if let Some(wty) = self.analysis.graphs.get(&em.graph).and_then(|g| g.weight) {
                        indent(out, lvl + 2);
                        writeln!(
                            out,
                            "const {} {} = {}.in_weight<{}>(_e);",
                            cpp_scalar(wty),
                            wvar,
                            em.graph,
                            cpp_scalar(wty)
                        )
                        .unwrap();
                    }
                }
                indent(out, lvl + 2);
                let rhs_s = emit_expr(&red.rhs)?;
                match red.op {
                    AssignOp::AddEq => writeln!(out, "_acc += {};", rhs_s).unwrap(),
                    AssignOp::MinEq => writeln!(out, "_acc = std::min(_acc, static_cast<{}>({}));", cty, rhs_s).unwrap(),
                    AssignOp::MaxEq => writeln!(out, "_acc = std::max(_acc, static_cast<{}>({}));", cty, rhs_s).unwrap(),
                    AssignOp::BitOrEq => writeln!(out, "_acc |= {};", rhs_s).unwrap(),
                    AssignOp::BitAndEq => writeln!(out, "_acc &= {};", rhs_s).unwrap(),
                    AssignOp::Assign | AssignOp::SubEq | AssignOp::MulEq => unreachable!(),
                }
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{}[{}] = _acc;", red.dst_prop, em.dst_var).unwrap();
            }
            indent(out, lvl);
            writeln!(out, "}}").unwrap();
            Ok(())
        };

        if let Some(pragma) = build_omp_for_pragma(ss.parallel, &[]) {
            indent(out, level);
            writeln!(
                out,
                "if (static_cast<int64_t>({}.num_edges) >= {}) {{",
                em.graph, grain
            )
            .unwrap();
            emit_pull_loop(out, Some(pragma.as_str()), level + 1)?;
            indent(out, level);
            writeln!(out, "}} else {{").unwrap();
            emit_pull_loop(out, None, level + 1)?;
            indent(out, level);
            writeln!(out, "}}").unwrap();
        } else {
            emit_pull_loop(out, None, level)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_edge_map_oneshot(
        &mut self,
        out: &mut String,
        em: &EdgeMapOp,
        oneshot: &crate::ir::OneShotCondPattern,
        src_set: &str,
        dst_set: &str,
        ss: &StageSchedule,
        level: usize,
    ) -> Result<(), CompileError> {
        let assigned_val = em
            .body
            .stmts
            .iter()
            .find_map(|s| match &s.kind {
                StmtKind::Assign {
                    target,
                    op: AssignOp::Assign,
                    value,
                } => match &target.kind {
                    ExprKind::Index { base, .. }
                        if matches!(&base.kind, ExprKind::Ident(p) if p == &oneshot.prop_name) =>
                    {
                        Some(value.clone())
                    }
                    _ => None,
                },
                _ => None,
            })
            .ok_or_else(|| {
                CompileError("no se encontró asignación one-shot en update".to_string())
            })?;

        let exp_cpp = emit_expr(&oneshot.expected_val)?;
        let new_cpp = emit_expr(&assigned_val)?;
        let grain = parallel_min_grain(ss.parallel);
        let chunk = match ss.parallel {
            ParallelPolicy::OmpDynamic { chunk, .. } => chunk,
            _ => 256,
        };
        let is_par = !matches!(ss.parallel, ParallelPolicy::Serial);
        let g_layout = self
            .sched
            .layouts
            .get(&em.graph)
            .copied()
            .unwrap_or(LayoutPolicy::Auto);
        let allow_bitmatrix = matches!(g_layout, LayoutPolicy::Auto | LayoutPolicy::BitMatrix);

        let emit_bitmatrix_pull = |out: &mut String, lvl: usize| {
            indent(out, lvl);
            writeln!(
                out,
                "// --- Auto-Layout BITMATRIX + AVX2 (256 vecinos/instrucción, cero atómicos) ---"
            )
            .unwrap();
            indent(out, lvl);
            writeln!(out, "{}.to_dense();", src_set).unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint32_t _nv = {}.num_vertices; const int64_t _nw = static_cast<int64_t>({}.dense.num_words);",
                em.graph, dst_set
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint64_t* GRAFT_RESTRICT _bm = {}.in_bitmatrix; const uint32_t _rw = {}.bit_row_words;",
                em.graph, em.graph
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint64_t* GRAFT_RESTRICT _src_bits = {}.dense.words;",
                src_set
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "uint64_t* GRAFT_RESTRICT _dst_bits = {}.dense.words;",
                dst_set
            )
            .unwrap();
            indent(out, lvl);
            writeln!(out, "const int32_t _exp = {}; const int32_t _val = {};", exp_cpp, new_cpp).unwrap();
            indent(out, lvl);
            writeln!(out, "uint32_t _next_cnt = 0;").unwrap();

            let emit_bm_loop = |out: &mut String, par: bool, l: usize| {
                if par {
                    indent(out, l);
                    writeln!(
                        out,
                        "#pragma omp parallel for schedule(dynamic, 4) reduction(+:_next_cnt)"
                    )
                    .unwrap();
                }
                indent(out, l);
                writeln!(out, "for (int64_t _w = 0; _w < _nw; ++_w) {{").unwrap();
                indent(out, l + 1);
                writeln!(
                    out,
                    "const uint32_t _v_base = static_cast<uint32_t>(_w << 6); const uint32_t _v_end = (_v_base + 64u < _nv) ? (_v_base + 64u) : _nv;"
                )
                .unwrap();
                indent(out, l + 1);
                writeln!(out, "uint64_t _out_word = 0;").unwrap();
                indent(out, l + 1);
                writeln!(out, "for (uint32_t {} = _v_base; {} < _v_end; ++{}) {{", em.dst_var, em.dst_var, em.dst_var).unwrap();
                indent(out, l + 2);
                writeln!(out, "if ({}[{}] == _exp) {{", oneshot.prop_name, em.dst_var).unwrap();
                indent(out, l + 3);
                writeln!(out, "const uint64_t* _row = _bm + static_cast<size_t>({}) * _rw;", em.dst_var).unwrap();
                indent(out, l + 3);
                writeln!(out, "#if defined(__AVX2__)").unwrap();
                indent(out, l + 3);
                writeln!(out, "if (graft::bitrow_intersects_avx2(_row, _src_bits, _rw)) {{").unwrap();
                indent(out, l + 3);
                writeln!(out, "#else").unwrap();
                indent(out, l + 3);
                writeln!(out, "bool _hit = false; for (uint32_t _k = 0; _k < _rw; ++_k) {{ if (_row[_k] & _src_bits[_k]) {{ _hit = true; break; }} }} if (_hit) {{").unwrap();
                indent(out, l + 3);
                writeln!(out, "#endif").unwrap();
                indent(out, l + 4);
                writeln!(out, "{}[{}] = _val; _out_word |= (1ull << ({} & 63u));", oneshot.prop_name, em.dst_var, em.dst_var).unwrap();
                indent(out, l + 3);
                writeln!(out, "}}").unwrap();
                indent(out, l + 2);
                writeln!(out, "}}").unwrap();
                indent(out, l + 1);
                writeln!(out, "}}").unwrap();
                indent(out, l + 1);
                writeln!(out, "_dst_bits[_w] = _out_word; _next_cnt += graft::popcnt64(_out_word);").unwrap();
                indent(out, l);
                writeln!(out, "}}").unwrap();
            };

            if is_par {
                indent(out, lvl);
                writeln!(out, "if (static_cast<int64_t>(_nv) >= {}) {{", grain).unwrap();
                emit_bm_loop(out, true, lvl + 1);
                indent(out, lvl);
                writeln!(out, "}} else {{").unwrap();
                emit_bm_loop(out, false, lvl + 1);
                indent(out, lvl);
                writeln!(out, "}}").unwrap();
            } else {
                emit_bm_loop(out, false, lvl);
            }
            indent(out, lvl);
            writeln!(out, "{}.count = _next_cnt; {}.is_dense = true;", dst_set, dst_set).unwrap();
        };

        let emit_push_block = |out: &mut String, lvl: usize| {
            indent(out, lvl);
            writeln!(out, "// --- Modo PUSH (CSR top-down) ---").unwrap();
            indent(out, lvl);
            writeln!(out, "{}.to_sparse();", src_set).unwrap();
            indent(out, lvl);
            writeln!(out, "const uint32_t _fsize = {}.size();", src_set).unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint32_t* GRAFT_RESTRICT _out_row = {}.out_row_ptr;",
                em.graph
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint32_t* GRAFT_RESTRICT _out_col = {}.out_col_idx;",
                em.graph
            )
            .unwrap();
            indent(out, lvl);
            writeln!(out, "const int32_t _exp = {}; const int32_t _val = {};", exp_cpp, new_cpp).unwrap();

            if is_par {
                // Corte por trabajo en frontera (evita barreras OpenMP en mallas 2D de frontera estrecha)
                indent(out, lvl);
                writeln!(out, "if (static_cast<int64_t>(_fsize) < {}) {{", grain).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "uint32_t _nc = 0; uint32_t* GRAFT_RESTRICT _dst_sp = {}.sparse;", dst_set).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "for (uint32_t _fi = 0; _fi < _fsize; ++_fi) {{").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "const uint32_t {} = {}.sparse[_fi];", em.src_var, src_set).unwrap();
                indent(out, lvl + 2);
                writeln!(
                    out,
                    "for (uint32_t _e = _out_row[{}]; _e < _out_row[{} + 1]; ++_e) {{",
                    em.src_var, em.src_var
                )
                .unwrap();
                indent(out, lvl + 3);
                writeln!(out, "const uint32_t {} = _out_col[_e];", em.dst_var).unwrap();
                indent(out, lvl + 3);
                writeln!(
                    out,
                    "if ({}[{}] == _exp) {{ {}[{}] = _val; _dst_sp[_nc++] = {}; }}",
                    oneshot.prop_name, em.dst_var, oneshot.prop_name, em.dst_var, em.dst_var
                )
                .unwrap();
                indent(out, lvl + 2);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{}.count = _nc; {}.is_dense = false;", dst_set, dst_set).unwrap();
                indent(out, lvl);
                writeln!(out, "}} else {{").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{}.count = 0; {}.is_dense = false;", dst_set, dst_set).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "uint32_t* GRAFT_RESTRICT _dst_sp = {}.sparse;", dst_set).unwrap();
                indent(out, lvl + 1);
                writeln!(out, "#pragma omp parallel").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "{{").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "uint32_t _lbuf[256]; uint32_t _ln = 0;").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "#pragma omp for schedule(dynamic, {}) nowait", chunk.max(16)).unwrap();
                indent(out, lvl + 2);
                writeln!(out, "for (int64_t _fi = 0; _fi < static_cast<int64_t>(_fsize); ++_fi) {{").unwrap();
                indent(out, lvl + 3);
                writeln!(out, "const uint32_t {} = {}.sparse[_fi];", em.src_var, src_set).unwrap();
                indent(out, lvl + 3);
                writeln!(
                    out,
                    "for (uint32_t _e = _out_row[{}]; _e < _out_row[{} + 1]; ++_e) {{",
                    em.src_var, em.src_var
                )
                .unwrap();
                indent(out, lvl + 4);
                writeln!(out, "const uint32_t {} = _out_col[_e];", em.dst_var).unwrap();
                indent(out, lvl + 4);
                writeln!(
                    out,
                    "if ({}[{}] == _exp && graft::cas_i32(&{}[{}], _exp, _val)) {{",
                    oneshot.prop_name, em.dst_var, oneshot.prop_name, em.dst_var
                )
                .unwrap();
                indent(out, lvl + 5);
                writeln!(out, "_lbuf[_ln++] = {};", em.dst_var).unwrap();
                indent(out, lvl + 5);
                writeln!(out, "if (_ln == 256u) {{").unwrap();
                indent(out, lvl + 6);
                writeln!(out, "uint32_t _base = graft::atomic_fetch_add_u32(&{}.count, 256u);", dst_set).unwrap();
                indent(out, lvl + 6);
                writeln!(out, "std::memcpy(_dst_sp + _base, _lbuf, 256u * sizeof(uint32_t)); _ln = 0;").unwrap();
                indent(out, lvl + 5);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 4);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 3);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "if (_ln > 0u) {{").unwrap();
                indent(out, lvl + 3);
                writeln!(out, "uint32_t _base = graft::atomic_fetch_add_u32(&{}.count, _ln);", dst_set).unwrap();
                indent(out, lvl + 3);
                writeln!(out, "std::memcpy(_dst_sp + _base, _lbuf, _ln * sizeof(uint32_t));").unwrap();
                indent(out, lvl + 2);
                writeln!(out, "}}").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl);
                writeln!(out, "}}").unwrap();
            } else {
                indent(out, lvl);
                writeln!(out, "uint32_t _nc = 0; uint32_t* GRAFT_RESTRICT _dst_sp = {}.sparse;", dst_set).unwrap();
                indent(out, lvl);
                writeln!(out, "for (uint32_t _fi = 0; _fi < _fsize; ++_fi) {{").unwrap();
                indent(out, lvl + 1);
                writeln!(out, "const uint32_t {} = {}.sparse[_fi];", em.src_var, src_set).unwrap();
                indent(out, lvl + 1);
                writeln!(
                    out,
                    "for (uint32_t _e = _out_row[{}]; _e < _out_row[{} + 1]; ++_e) {{",
                    em.src_var, em.src_var
                )
                .unwrap();
                indent(out, lvl + 2);
                writeln!(out, "const uint32_t {} = _out_col[_e];", em.dst_var).unwrap();
                indent(out, lvl + 2);
                writeln!(
                    out,
                    "if ({}[{}] == _exp) {{ {}[{}] = _val; _dst_sp[_nc++] = {}; }}",
                    oneshot.prop_name, em.dst_var, oneshot.prop_name, em.dst_var, em.dst_var
                )
                .unwrap();
                indent(out, lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, lvl);
                writeln!(out, "}}").unwrap();
                indent(out, lvl);
                writeln!(out, "{}.count = _nc; {}.is_dense = false;", dst_set, dst_set).unwrap();
            }
        };

        let emit_pull_block = |out: &mut String, lvl: usize| {
            indent(out, lvl);
            writeln!(
                out,
                "// --- Modo PULL (CSC 64b + AVX2 8-wide skip de visitados, cero atómicos + early-exit) ---"
            )
            .unwrap();
            indent(out, lvl);
            writeln!(out, "{}.to_dense();", src_set).unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint32_t _nv = {}.num_vertices; const int64_t _nw = static_cast<int64_t>({}.dense.num_words);",
                em.graph, dst_set
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint32_t* GRAFT_RESTRICT _in_row = {}.in_row_ptr;",
                em.graph
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint32_t* GRAFT_RESTRICT _in_col = {}.in_col_idx;",
                em.graph
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "const uint64_t* GRAFT_RESTRICT _src_bits = {}.dense.words;",
                src_set
            )
            .unwrap();
            indent(out, lvl);
            writeln!(
                out,
                "uint64_t* GRAFT_RESTRICT _dst_bits = {}.dense.words;",
                dst_set
            )
            .unwrap();
            indent(out, lvl);
            writeln!(out, "const int32_t _exp = {}; const int32_t _val = {};", exp_cpp, new_cpp).unwrap();
            indent(out, lvl);
            writeln!(out, "uint32_t _next_cnt = 0;").unwrap();

            let emit_pull_words = |out: &mut String, par: bool, l: usize| {
                if par {
                    indent(out, l);
                    writeln!(
                        out,
                        "#pragma omp parallel for schedule(dynamic, {}) reduction(+:_next_cnt)",
                        (chunk / 64).max(4)
                    )
                    .unwrap();
                }
                indent(out, l);
                writeln!(out, "for (int64_t _w = 0; _w < _nw; ++_w) {{").unwrap();
                indent(out, l + 1);
                writeln!(
                    out,
                    "const uint32_t _v_base = static_cast<uint32_t>(_w << 6); const uint32_t _v_end = (_v_base + 64u < _nv) ? (_v_base + 64u) : _nv;"
                )
                .unwrap();
                indent(out, l + 1);
                writeln!(out, "uint64_t _out_word = 0;").unwrap();
                indent(out, l + 1);
                writeln!(out, "uint32_t _vg = _v_base;").unwrap();
                // AVX2 8-wide unvisited-skip: descarta 8 vértices ya visitados en 2 instrucciones
                indent(out, l + 1);
                writeln!(out, "#if defined(__AVX2__)").unwrap();
                indent(out, l + 1);
                writeln!(out, "const __m256i _vexp = _mm256_set1_epi32(_exp);").unwrap();
                indent(out, l + 1);
                writeln!(out, "for (; _vg + 8u <= _v_end; _vg += 8u) {{").unwrap();
                indent(out, l + 2);
                writeln!(
                    out,
                    "__m256i _vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>({} + _vg));",
                    oneshot.prop_name
                )
                .unwrap();
                indent(out, l + 2);
                writeln!(
                    out,
                    "uint32_t _mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_vd, _vexp))));"
                )
                .unwrap();
                indent(out, l + 2);
                writeln!(out, "while (_mask != 0u) {{").unwrap();
                indent(out, l + 3);
                writeln!(out, "uint32_t _lane = graft::ctz32(_mask); _mask &= (_mask - 1u);").unwrap();
                indent(out, l + 3);
                writeln!(out, "const uint32_t {} = _vg + _lane;", em.dst_var).unwrap();
                indent(out, l + 3);
                writeln!(
                    out,
                    "const uint32_t _es = _in_row[{}]; const uint32_t _ee = _in_row[{} + 1];",
                    em.dst_var, em.dst_var
                )
                .unwrap();
                indent(out, l + 3);
                writeln!(out, "for (uint32_t _e = _es; _e < _ee; ++_e) {{").unwrap();
                indent(out, l + 4);
                writeln!(out, "const uint32_t {} = _in_col[_e];", em.src_var).unwrap();
                indent(out, l + 4);
                writeln!(
                    out,
                    "if ((_src_bits[{} >> 6] >> ({} & 63u)) & 1ull) {{ {}[{}] = _val; _out_word |= (1ull << ({} & 63u)); break; }}",
                    em.src_var, em.src_var, oneshot.prop_name, em.dst_var, em.dst_var
                )
                .unwrap();
                indent(out, l + 3);
                writeln!(out, "}}").unwrap();
                indent(out, l + 2);
                writeln!(out, "}}").unwrap();
                indent(out, l + 1);
                writeln!(out, "}}").unwrap();
                indent(out, l + 1);
                writeln!(out, "#endif").unwrap();

                // Epílogo escalar para el resto de la palabra
                indent(out, l + 1);
                writeln!(out, "for (uint32_t {} = _vg; {} < _v_end; ++{}) {{", em.dst_var, em.dst_var, em.dst_var).unwrap();
                indent(out, l + 2);
                writeln!(out, "if ({}[{}] == _exp) {{", oneshot.prop_name, em.dst_var).unwrap();
                indent(out, l + 3);
                writeln!(
                    out,
                    "const uint32_t _es = _in_row[{}]; const uint32_t _ee = _in_row[{} + 1];",
                    em.dst_var, em.dst_var
                )
                .unwrap();
                indent(out, l + 3);
                writeln!(out, "for (uint32_t _e = _es; _e < _ee; ++_e) {{").unwrap();
                indent(out, l + 4);
                writeln!(out, "const uint32_t {} = _in_col[_e];", em.src_var).unwrap();
                indent(out, l + 4);
                writeln!(
                    out,
                    "if ((_src_bits[{} >> 6] >> ({} & 63u)) & 1ull) {{ {}[{}] = _val; _out_word |= (1ull << ({} & 63u)); break; }}",
                    em.src_var, em.src_var, oneshot.prop_name, em.dst_var, em.dst_var
                )
                .unwrap();
                indent(out, l + 3);
                writeln!(out, "}}").unwrap();
                indent(out, l + 2);
                writeln!(out, "}}").unwrap();
                indent(out, l + 1);
                writeln!(out, "}}").unwrap();
                indent(out, l + 1);
                writeln!(out, "_dst_bits[_w] = _out_word; _next_cnt += graft::popcnt64(_out_word);").unwrap();
                indent(out, l);
                writeln!(out, "}}").unwrap();
            };

            if is_par {
                indent(out, lvl);
                writeln!(out, "if (static_cast<int64_t>(_nv) >= {}) {{", grain).unwrap();
                emit_pull_words(out, true, lvl + 1);
                indent(out, lvl);
                writeln!(out, "}} else {{").unwrap();
                emit_pull_words(out, false, lvl + 1);
                indent(out, lvl);
                writeln!(out, "}}").unwrap();
            } else {
                emit_pull_words(out, false, lvl);
            }
            indent(out, lvl);
            writeln!(out, "{}.count = _next_cnt; {}.is_dense = true;", dst_set, dst_set).unwrap();
        };

        indent(out, level);
        writeln!(out, "{{").unwrap();
        let inner = level + 1;

        if allow_bitmatrix {
            indent(out, inner);
            writeln!(
                out,
                "if ({}.layout_kind == graft::LayoutKind::DenseBitMatrix && {}.has_bitmatrix()) {{",
                em.graph, em.graph
            )
            .unwrap();
            emit_bitmatrix_pull(out, inner + 1);
            indent(out, inner);
            writeln!(out, "}} else {{").unwrap();
        }

        let sp_lvl = if allow_bitmatrix { inner + 1 } else { inner };
        match ss.direction {
            DirectionPolicy::Push => emit_push_block(out, sp_lvl),
            DirectionPolicy::Pull => emit_pull_block(out, sp_lvl),
            DirectionPolicy::Hybrid {
                push_to_pull,
                pull_to_push,
            } => {
                indent(out, sp_lvl);
                writeln!(out, "if (!_hybrid_in_pull) {{").unwrap();
                indent(out, sp_lvl + 1);
                writeln!(out, "uint64_t _mf = 0;").unwrap();
                indent(out, sp_lvl + 1);
                writeln!(
                    out,
                    "if ({}.size() * 8u >= {}.num_vertices / {}u) {{",
                    src_set,
                    em.graph,
                    push_to_pull.max(1)
                )
                .unwrap();
                indent(out, sp_lvl + 2);
                writeln!(
                    out,
                    "for (uint32_t _si = 0; _si < {}.size(); ++_si) _mf += {}.out_degree({}.sparse[_si]);",
                    src_set, em.graph, src_set
                )
                .unwrap();
                indent(out, sp_lvl + 1);
                writeln!(out, "}}").unwrap();
                indent(out, sp_lvl + 1);
                writeln!(
                    out,
                    "if (_mf * {}ull > static_cast<uint64_t>({}.num_edges) && {}.num_vertices >= 256u) {{ _hybrid_in_pull = true; }}",
                    push_to_pull.max(1),
                    em.graph,
                    em.graph
                )
                .unwrap();
                indent(out, sp_lvl);
                writeln!(out, "}} else {{").unwrap();
                indent(out, sp_lvl + 1);
                writeln!(
                    out,
                    "if (static_cast<uint64_t>({}.size()) * {}ull < static_cast<uint64_t>({}.num_vertices)) {{ _hybrid_in_pull = false; }}",
                    src_set,
                    pull_to_push.max(1),
                    em.graph
                )
                .unwrap();
                indent(out, sp_lvl);
                writeln!(out, "}}").unwrap();

                indent(out, sp_lvl);
                writeln!(out, "if (!_hybrid_in_pull) {{").unwrap();
                emit_push_block(out, sp_lvl + 1);
                indent(out, sp_lvl);
                writeln!(out, "}} else {{").unwrap();
                emit_pull_block(out, sp_lvl + 1);
                indent(out, sp_lvl);
                writeln!(out, "}}").unwrap();
            }
        }

        if allow_bitmatrix {
            indent(out, inner);
            writeln!(out, "}}").unwrap();
        }
        indent(out, level);
        writeln!(out, "}}").unwrap();
        Ok(())
    }

    fn emit_edge_map_generic_push(
        &mut self,
        out: &mut String,
        em: &EdgeMapOp,
        level: usize,
    ) -> Result<(), CompileError> {
        indent(out, level);
        if let Some(src_set) = &em.src_set {
            writeln!(out, "{}.to_sparse();", src_set).unwrap();
            indent(out, level);
            writeln!(out, "for (uint32_t _fi = 0; _fi < {}.size(); ++_fi) {{", src_set).unwrap();
            indent(out, level + 1);
            writeln!(out, "const uint32_t {} = {}.sparse[_fi];", em.src_var, src_set).unwrap();
        } else {
            writeln!(
                out,
                "for (uint32_t {} = 0; {} < {}.num_vertices; ++{}) {{",
                em.src_var, em.src_var, em.graph, em.src_var
            )
            .unwrap();
        }
        indent(out, level + 1);
        writeln!(
            out,
            "for (uint32_t _e = {}.out_row_ptr[{}]; _e < {}.out_row_ptr[{} + 1]; ++_e) {{",
            em.graph, em.src_var, em.graph, em.src_var
        )
        .unwrap();
        indent(out, level + 2);
        writeln!(out, "const uint32_t {} = {}.out_col_idx[_e];", em.dst_var, em.graph).unwrap();
        if let Some(wvar) = &em.weight_var {
            if let Some(wty) = self.analysis.graphs.get(&em.graph).and_then(|g| g.weight) {
                indent(out, level + 2);
                writeln!(
                    out,
                    "const {} {} = {}.out_weight<{}>(_e);",
                    cpp_scalar(wty),
                    wvar,
                    em.graph,
                    cpp_scalar(wty)
                )
                .unwrap();
            }
        }

        let body_lvl = if let Some(c) = &em.cond {
            indent(out, level + 2);
            if c.dst_var != em.dst_var {
                writeln!(out, "const uint32_t {} = {};", c.dst_var, em.dst_var).unwrap();
                indent(out, level + 2);
            }
            writeln!(out, "if ({}) {{", emit_expr(&c.expr)?).unwrap();
            level + 3
        } else {
            level + 2
        };

        for s in &em.body.stmts {
            self.emit_stmt(out, s, body_lvl, em.dst_set.as_deref())?;
        }

        if em.cond.is_some() {
            indent(out, level + 2);
            writeln!(out, "}}").unwrap();
        }
        indent(out, level + 1);
        writeln!(out, "}}").unwrap();
        indent(out, level);
        writeln!(out, "}}").unwrap();
        Ok(())
    }

    /// Detecta `simd_for j in start..end` calculando distancias euclídeas redondeadas:
    ///   var dx: f64 = xi - xs[j];
    ///   var dy: f64 = yi - ys[j];
    ///   var d: i32 = i32(sqrt(dx * dx + dy * dy) + 0.5);
    ///   W[i, j] = d;
    ///   W[j, i] = d;
    /// y lo baja a AVX2 4-wide `_mm256_fmadd_pd` + `_mm256_sqrt_pd` + `_mm256_cvttpd_epi32`.
    fn try_emit_simd_euclid_row(
        &self,
        out: &mut String,
        var: &str,
        start: &Expr,
        end: &Expr,
        body: &Block,
        level: usize,
    ) -> Result<bool, CompileError> {
        if body.stmts.len() != 5 {
            return Ok(false);
        }
        // S0: var dx: f64 = xi - xs[j];
        let StmtKind::VarDecl { init: init0, .. } = &body.stmts[0].kind else { return Ok(false) };
        let ExprKind::Binary { op: BinOp::Sub, lhs: xi_e, rhs: xs_idx } = &init0.kind else { return Ok(false) };
        let ExprKind::Index { base: xs_b, index: j0 } = &xs_idx.kind else { return Ok(false) };
        let (ExprKind::Ident(xs_name), ExprKind::Ident(j0_s)) = (&xs_b.kind, &j0.kind) else { return Ok(false) };
        if j0_s != var { return Ok(false); }

        // S1: var dy: f64 = yi - ys[j];
        let StmtKind::VarDecl { init: init1, .. } = &body.stmts[1].kind else { return Ok(false) };
        let ExprKind::Binary { op: BinOp::Sub, lhs: yi_e, rhs: ys_idx } = &init1.kind else { return Ok(false) };
        let ExprKind::Index { base: ys_b, index: j1 } = &ys_idx.kind else { return Ok(false) };
        let (ExprKind::Ident(ys_name), ExprKind::Ident(j1_s)) = (&ys_b.kind, &j1.kind) else { return Ok(false) };
        if j1_s != var { return Ok(false); }

        // S2: var d: i32 = i32(sqrt(...) + 0.5);
        let StmtKind::VarDecl { ty: ValueType::Scalar(ScalarType::I32), .. } = &body.stmts[2].kind else { return Ok(false) };

        // S3: W[i, j] = d;
        let StmtKind::Assign { target: t3, op: AssignOp::Assign, .. } = &body.stmts[3].kind else { return Ok(false) };
        let ExprKind::Index2D { base: w_b, row: row_e, col: col_e } = &t3.kind else { return Ok(false) };
        let ExprKind::Ident(w_name) = &w_b.kind else { return Ok(false) };
        if !matches!(&col_e.kind, ExprKind::Ident(s) if s == var) { return Ok(false); }

        // S4: W[j, i] = d;
        let StmtKind::Assign { target: t4, op: AssignOp::Assign, .. } = &body.stmts[4].kind else { return Ok(false) };
        let ExprKind::Index2D { base: w_b2, row: row_e2, .. } = &t4.kind else { return Ok(false) };
        if !matches!(&w_b2.kind, ExprKind::Ident(s) if s == w_name) { return Ok(false) };
        if !matches!(&row_e2.kind, ExprKind::Ident(s) if s == var) { return Ok(false) };

        let s_cpp = emit_expr(start)?;
        let e_cpp = emit_expr(end)?;
        let xi_cpp = emit_expr(xi_e)?;
        let yi_cpp = emit_expr(yi_e)?;
        let row_cpp = emit_expr(row_e)?;

        indent(out, level);
        writeln!(out, "// [AVX2 4-wide f64 Euclidean distance row: _mm256_fmadd_pd + _mm256_sqrt_pd]").unwrap();
        indent(out, level);
        writeln!(out, "{{").unwrap();
        let l = level + 1;
        indent(out, l);
        writeln!(out, "int32_t _j = static_cast<int32_t>({}); const int32_t _jend = static_cast<int32_t>({});", s_cpp, e_cpp).unwrap();
        indent(out, l);
        writeln!(out, "const int32_t _ri = static_cast<int32_t>({}); int32_t* GRAFT_RESTRICT _wrow = {}.row(_ri);", row_cpp, w_name).unwrap();
        indent(out, l);
        writeln!(out, "#if defined(__AVX2__)").unwrap();
        indent(out, l);
        writeln!(out, "const __m256d _vxi = _mm256_set1_pd({}); const __m256d _vyi = _mm256_set1_pd({}); const __m256d _vhalf = _mm256_set1_pd(0.5);", xi_cpp, yi_cpp).unwrap();
        indent(out, l);
        writeln!(out, "for (; _j + 3 < _jend; _j += 4) {{").unwrap();
        indent(out, l + 1);
        writeln!(out, "__m256d _dx = _mm256_sub_pd(_vxi, _mm256_loadu_pd({} + _j));", xs_name).unwrap();
        indent(out, l + 1);
        writeln!(out, "__m256d _dy = _mm256_sub_pd(_vyi, _mm256_loadu_pd({} + _j));", ys_name).unwrap();
        indent(out, l + 1);
        writeln!(out, "__m256d _d2 = _mm256_fmadd_pd(_dx, _dx, _mm256_mul_pd(_dy, _dy));").unwrap();
        indent(out, l + 1);
        writeln!(out, "__m128i _di = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_sqrt_pd(_d2), _vhalf));").unwrap();
        indent(out, l + 1);
        writeln!(out, "_mm_storeu_si128(reinterpret_cast<__m128i*>(_wrow + _j), _di);").unwrap();
        indent(out, l + 1);
        writeln!(out, "{}(_j + 0, _ri) = _wrow[_j + 0]; {}(_j + 1, _ri) = _wrow[_j + 1];", w_name, w_name).unwrap();
        indent(out, l + 1);
        writeln!(out, "{}(_j + 2, _ri) = _wrow[_j + 2]; {}(_j + 3, _ri) = _wrow[_j + 3];", w_name, w_name).unwrap();
        indent(out, l);
        writeln!(out, "}}").unwrap();
        indent(out, l);
        writeln!(out, "#endif").unwrap();
        indent(out, l);
        writeln!(out, "for (; _j < _jend; ++_j) {{").unwrap();
        indent(out, l + 1);
        writeln!(out, "double _dx = {} - {}[_j]; double _dy = {} - {}[_j];", xi_cpp, xs_name, yi_cpp, ys_name).unwrap();
        indent(out, l + 1);
        writeln!(out, "int32_t _d = static_cast<int32_t>(std::sqrt(_dx * _dx + _dy * _dy) + 0.5);").unwrap();
        indent(out, l + 1);
        writeln!(out, "_wrow[_j] = _d; {}(_j, _ri) = _d;", w_name).unwrap();
        indent(out, l);
        writeln!(out, "}}").unwrap();
        indent(out, level);
        writeln!(out, "}}").unwrap();
        Ok(true)
    }
}

// ============================================================================
// Vectorizador AVX2 dirigido por AST para `vertex_map` sobre propiedades `f32`
// ============================================================================

struct Avx2VmPlan {
    vec_inits: Vec<String>,
    vec_lines: Vec<String>,
    red_scalar: Option<String>,
}

fn try_build_avx2_vm_plan(
    vm: &VertexMapOp,
    analysis: &AlgoAnalysis,
    eliminated_props: &HashSet<String>,
    scalar_reds: &[(String, AssignOp, ScalarType)],
) -> Option<Avx2VmPlan> {
    // Solo soportamos como máximo 1 reducción escalar f32 `+` por vertex_map en esta pasada
    if scalar_reds.len() > 1 {
        return None;
    }
    let red_scalar = if let Some((name, op, ty)) = scalar_reds.first() {
        if *op != AssignOp::AddEq || *ty != ScalarType::F32 {
            return None;
        }
        Some(name.clone())
    } else {
        None
    };

    let mut vec_inits = Vec::new();
    let mut vec_lines = Vec::new();
    let mut local_vecs: HashSet<String> = HashSet::new();
    let mut need_sign_mask = false;
    let mut need_zero = false;
    let vvar = vm.vertex_var.as_str();

    for stmt in &vm.body.stmts {
        match &stmt.kind {
            StmtKind::VarDecl { name, ty, init } => {
                if *ty != ValueType::Scalar(ScalarType::F32) {
                    return None;
                }
                let vx = lower_expr_avx2(init, vvar, analysis, &local_vecs, &mut need_sign_mask)?;
                vec_lines.push(format!("__m256 _v_{} = {};", name, vx));
                local_vecs.insert(name.clone());
            }
            StmtKind::Assign { target, op, value } => {
                match (&target.kind, *op) {
                    (ExprKind::Index { base, index }, AssignOp::Assign) => {
                        let ExprKind::Ident(pname) = &base.kind else { return None };
                        let ExprKind::Ident(idx) = &index.kind else { return None };
                        if idx != vvar {
                            return None;
                        }
                        if eliminated_props.contains(pname) {
                            continue; // Dead store eliminado!
                        }
                        if analysis.props.get(pname)?.elem != ScalarType::F32 {
                            return None;
                        }
                        let vx = lower_expr_avx2(value, vvar, analysis, &local_vecs, &mut need_sign_mask)?;
                        vec_lines.push(format!("_mm256_store_ps({} + _vi, {});", pname, vx));
                    }
                    (ExprKind::Ident(svar), AssignOp::AddEq) => {
                        if red_scalar.as_deref() != Some(svar.as_str()) {
                            return None;
                        }
                        let vx = lower_expr_avx2(value, vvar, analysis, &local_vecs, &mut need_sign_mask)?;
                        vec_lines.push(format!("_vred = _mm256_add_ps(_vred, {});", vx));
                    }
                    _ => return None,
                }
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch: None,
            } => {
                // Patrón branchless SIMD: `if expr_a == expr_b { red_scalar += val; }`
                if then_block.stmts.len() != 1 {
                    return None;
                }
                let ExprKind::Binary {
                    op: BinOp::Eq,
                    lhs,
                    rhs,
                } = &cond.kind
                else {
                    return None;
                };
                let vl = lower_expr_avx2(lhs, vvar, analysis, &local_vecs, &mut need_sign_mask)?;
                let vr = lower_expr_avx2(rhs, vvar, analysis, &local_vecs, &mut need_sign_mask)?;
                let StmtKind::Assign {
                    target,
                    op: AssignOp::AddEq,
                    value,
                } = &then_block.stmts[0].kind
                else {
                    return None;
                };
                let ExprKind::Ident(svar) = &target.kind else { return None };
                if red_scalar.as_deref() != Some(svar.as_str()) {
                    return None;
                }
                let vval = lower_expr_avx2(value, vvar, analysis, &local_vecs, &mut need_sign_mask)?;
                need_zero = true;
                vec_lines.push(format!(
                    "__m256 _vmask = _mm256_cmp_ps({}, {}, _CMP_EQ_OQ);",
                    vl, vr
                ));
                vec_lines.push(format!(
                    "_vred = _mm256_add_ps(_vred, _mm256_and_ps({}, _vmask));",
                    vval
                ));
            }
            _ => return None,
        }
    }

    if need_sign_mask {
        vec_inits.push("const __m256 _vsign = _mm256_set1_ps(-0.0f);".to_string());
    }
    if need_zero {
        vec_inits.push("const __m256 _vzero = _mm256_setzero_ps(); (void)_vzero;".to_string());
    }

    if vec_lines.is_empty() {
        return None;
    }

    Some(Avx2VmPlan {
        vec_inits,
        vec_lines,
        red_scalar,
    })
}

fn lower_expr_avx2(
    expr: &Expr,
    vvar: &str,
    analysis: &AlgoAnalysis,
    local_vecs: &HashSet<String>,
    need_sign_mask: &mut bool,
) -> Option<String> {
    match &expr.kind {
        ExprKind::Float(v) => {
            let s = format!("{}", v);
            let lit = if s.contains('.') || s.contains('e') || s.contains('E') {
                format!("{}f", s)
            } else {
                format!("{}.0f", s)
            };
            Some(format!("_mm256_set1_ps({})", lit))
        }
        ExprKind::Int(v) => Some(format!("_mm256_set1_ps({}.0f)", v)),
        ExprKind::Ident(name) => {
            if local_vecs.contains(name) {
                Some(format!("_v_{}", name))
            } else if analysis.scalars.get(name) == Some(&ScalarType::F32) {
                Some(format!("_mm256_set1_ps({})", name))
            } else {
                None
            }
        }
        ExprKind::Index { base, index } => {
            let ExprKind::Ident(pname) = &base.kind else { return None };
            let ExprKind::Ident(idx) = &index.kind else { return None };
            if idx != vvar || analysis.props.get(pname)?.elem != ScalarType::F32 {
                return None;
            }
            Some(format!("_mm256_load_ps({} + _vi)", pname))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            // Reconocer FMA: `a + (b * c)` -> `_mm256_fmadd_ps(b, c, a)`
            if *op == BinOp::Add {
                if let ExprKind::Binary {
                    op: BinOp::Mul,
                    lhs: ml,
                    rhs: mr,
                } = &rhs.kind
                {
                    let va = lower_expr_avx2(lhs, vvar, analysis, local_vecs, need_sign_mask)?;
                    let vb = lower_expr_avx2(ml, vvar, analysis, local_vecs, need_sign_mask)?;
                    let vc = lower_expr_avx2(mr, vvar, analysis, local_vecs, need_sign_mask)?;
                    return Some(format!("_mm256_fmadd_ps({}, {}, {})", vb, vc, va));
                }
            }
            let vl = lower_expr_avx2(lhs, vvar, analysis, local_vecs, need_sign_mask)?;
            let vr = lower_expr_avx2(rhs, vvar, analysis, local_vecs, need_sign_mask)?;
            let intrinsic = match op {
                BinOp::Add => "_mm256_add_ps",
                BinOp::Sub => "_mm256_sub_ps",
                BinOp::Mul => "_mm256_mul_ps",
                BinOp::Div => "_mm256_div_ps",
                _ => return None,
            };
            Some(format!("{}({}, {})", intrinsic, vl, vr))
        }
        ExprKind::Call { callee, args } if callee == "abs" && args.len() == 1 => {
            *need_sign_mask = true;
            let va = lower_expr_avx2(&args[0], vvar, analysis, local_vecs, need_sign_mask)?;
            Some(format!("_mm256_andnot_ps(_vsign, {})", va))
        }
        _ => None,
    }
}

// ============================================================================
// Helpers de sustitución (para fusión) y análisis auxiliar
// ============================================================================

fn stmt_mentions_ident(stmt: &Stmt, target: &str) -> bool {
    match &stmt.kind {
        StmtKind::VarDecl { name, init, .. } => name == target || expr_mentions_ident(init, target),
        StmtKind::Assign {
            target: lhs, value, ..
        } => expr_mentions_ident(lhs, target) || expr_mentions_ident(value, target),
        StmtKind::Expr(e) => expr_mentions_ident(e, target),
        StmtKind::Return(Some(e)) => expr_mentions_ident(e, target),
        _ => true,
    }
}

fn expr_mentions_ident(expr: &Expr, target: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s == target,
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
            expr_mentions_ident(expr, target)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_ident(lhs, target) || expr_mentions_ident(rhs, target)
        }
        ExprKind::Index { base, index } => {
            expr_mentions_ident(base, target) || expr_mentions_ident(index, target)
        }
        ExprKind::Call { args, .. } => args.iter().any(|a| expr_mentions_ident(a, target)),
        _ => false,
    }
}

fn emit_stmt_with_prop_subst(
    out: &mut String,
    stmt: &Stmt,
    level: usize,
    prop_name: &str,
    vvar: &str,
    replacement: &str,
) -> Result<(), CompileError> {
    match &stmt.kind {
        StmtKind::VarDecl { name, ty, init } => {
            indent(out, level);
            let rhs = emit_expr_subst(init, prop_name, vvar, replacement)?;
            match ty {
                ValueType::Scalar(s) => {
                    writeln!(
                        out,
                        "{} {} = static_cast<{}>({});",
                        cpp_scalar(*s),
                        name,
                        cpp_scalar(*s),
                        rhs
                    )
                    .unwrap();
                }
                ValueType::Struct(sn) => {
                    writeln!(out, "{} {} = {};", sn, name, rhs).unwrap();
                }
            }
        }
        StmtKind::Assign { target, op, value } => {
            indent(out, level);
            let t = emit_expr_subst(target, prop_name, vvar, replacement)?;
            let v = emit_expr_subst(value, prop_name, vvar, replacement)?;
            match op {
                AssignOp::Assign => writeln!(out, "{} = {};", t, v).unwrap(),
                AssignOp::AddEq => writeln!(out, "{} += {};", t, v).unwrap(),
                AssignOp::SubEq => writeln!(out, "{} -= {};", t, v).unwrap(),
                AssignOp::MulEq => writeln!(out, "{} *= {};", t, v).unwrap(),
                AssignOp::BitOrEq => writeln!(out, "{} |= {};", t, v).unwrap(),
                AssignOp::BitAndEq => writeln!(out, "{} &= {};", t, v).unwrap(),
                AssignOp::MinEq => writeln!(out, "{} = std::min({}, {});", t, t, v).unwrap(),
                AssignOp::MaxEq => writeln!(out, "{} = std::max({}, {});", t, t, v).unwrap(),
            }
        }
        StmtKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            indent(out, level);
            writeln!(
                out,
                "if ({}) {{",
                emit_expr_subst(cond, prop_name, vvar, replacement)?
            )
            .unwrap();
            for s in &then_block.stmts {
                emit_stmt_with_prop_subst(out, s, level + 1, prop_name, vvar, replacement)?;
            }
            indent(out, level);
            out.push('}');
            if let Some(ElseBranch::ElseBlock(blk)) = else_branch {
                writeln!(out, " else {{").unwrap();
                for s in &blk.stmts {
                    emit_stmt_with_prop_subst(out, s, level + 1, prop_name, vvar, replacement)?;
                }
                indent(out, level);
                writeln!(out, "}}").unwrap();
            } else {
                out.push('\n');
            }
        }
        _ => {
            return Err(CompileError(
                "sentencia no soportada dentro de vertex_map fusionado".to_string(),
            ));
        }
    }
    Ok(())
}

fn emit_expr_subst(
    expr: &Expr,
    prop_name: &str,
    vvar: &str,
    replacement: &str,
) -> Result<String, CompileError> {
    if let ExprKind::Index { base, index } = &expr.kind {
        if matches!(&base.kind, ExprKind::Ident(p) if p == prop_name)
            && matches!(&index.kind, ExprKind::Ident(iv) if iv == vvar)
        {
            return Ok(replacement.to_string());
        }
    }
    match &expr.kind {
        ExprKind::Unary { op, expr } => {
            let op_s = match op {
                UnaryOp::Neg => "-",
                UnaryOp::Not => "!",
            };
            Ok(format!(
                "({}{})",
                op_s,
                emit_expr_subst(expr, prop_name, vvar, replacement)?
            ))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let op_s = binop_str(*op);
            Ok(format!(
                "({} {} {})",
                emit_expr_subst(lhs, prop_name, vvar, replacement)?,
                op_s,
                emit_expr_subst(rhs, prop_name, vvar, replacement)?
            ))
        }
        ExprKind::Index { base, index } => Ok(format!(
            "{}[{}]",
            emit_expr_subst(base, prop_name, vvar, replacement)?,
            emit_expr_subst(index, prop_name, vvar, replacement)?
        )),
        ExprKind::Cast { ty, expr } => Ok(format!(
            "static_cast<{}>({})",
            cpp_scalar(*ty),
            emit_expr_subst(expr, prop_name, vvar, replacement)?
        )),
        ExprKind::Call { callee, args } => {
            let mut r = Vec::with_capacity(args.len());
            for a in args {
                r.push(emit_expr_subst(a, prop_name, vvar, replacement)?);
            }
            if callee == "abs" && r.len() == 1 {
                Ok(format!("std::fabs({})", r[0]))
            } else {
                Ok(format!("{}({})", callee, r.join(", ")))
            }
        }
        _ => emit_expr(expr),
    }
}

fn find_indexed_prop_by_var(expr: &Expr, var: &str) -> Option<String> {
    match &expr.kind {
        ExprKind::Index { base, index } => {
            if let (ExprKind::Ident(p), ExprKind::Ident(v)) = (&base.kind, &index.kind) {
                if v == var {
                    return Some(p.clone());
                }
            }
            find_indexed_prop_by_var(base, var).or_else(|| find_indexed_prop_by_var(index, var))
        }
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
            find_indexed_prop_by_var(expr, var)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            find_indexed_prop_by_var(lhs, var).or_else(|| find_indexed_prop_by_var(rhs, var))
        }
        ExprKind::Call { args, .. } => args.iter().find_map(|a| find_indexed_prop_by_var(a, var)),
        _ => None,
    }
}

fn parallel_min_grain(pol: ParallelPolicy) -> i64 {
    match pol {
        ParallelPolicy::Serial => i64::MAX,
        ParallelPolicy::OmpStatic { min_grain } => min_grain.max(1),
        ParallelPolicy::OmpDynamic { min_grain, .. } => min_grain.max(1),
    }
}

fn build_omp_for_pragma(
    pol: ParallelPolicy,
    scalar_reds: &[(String, AssignOp, ScalarType)],
) -> Option<String> {
    let base = match pol {
        ParallelPolicy::Serial => return None,
        ParallelPolicy::OmpStatic { .. } => "#pragma omp parallel for schedule(static)".to_string(),
        ParallelPolicy::OmpDynamic { chunk, .. } => {
            format!("#pragma omp parallel for schedule(dynamic, {})", chunk.max(16))
        }
    };
    if scalar_reds.is_empty() {
        return Some(base);
    }
    let mut s = base;
    for (name, op, _) in scalar_reds {
        let omp_op = match op {
            AssignOp::AddEq => "+",
            AssignOp::BitOrEq => "|",
            AssignOp::BitAndEq => "&",
            AssignOp::MinEq => "min",
            AssignOp::MaxEq => "max",
            AssignOp::Assign | AssignOp::SubEq | AssignOp::MulEq => continue,
        };
        write!(s, " reduction({}:{})", omp_op, name).unwrap();
    }
    Some(s)
}

/// Reconoce `(f64(W[u, v]) + piu) + pi[v]` para bajarlo a AVX2 `relax_min_mat_pi_f64_avx2`.
fn match_mat_pi_relax(expr: &Expr, var: &str) -> Option<(String, Expr, Expr, String)> {
    let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
    } = &expr.kind
    else {
        return None;
    };
    let ExprKind::Index {
        base: pi_b,
        index: pi_i,
    } = &rhs.kind
    else {
        return None;
    };
    let (ExprKind::Ident(pi_name), ExprKind::Ident(iv)) = (&pi_b.kind, &pi_i.kind) else {
        return None;
    };
    if iv != var {
        return None;
    }
    let ExprKind::Binary {
        op: BinOp::Add,
        lhs: w_cast,
        rhs: scalar_e,
    } = &lhs.kind
    else {
        return None;
    };
    let ExprKind::Cast {
        ty: ScalarType::F64,
        expr: w_inner,
    } = &w_cast.kind
    else {
        return None;
    };
    let ExprKind::Index2D { base: wb, row, col } = &w_inner.kind else {
        return None;
    };
    let ExprKind::Ident(mat_name) = &wb.kind else {
        return None;
    };
    if !matches!(&col.kind, ExprKind::Ident(c) if c == var) {
        return None;
    }
    Some((
        mat_name.clone(),
        (**row).clone(),
        (**scalar_e).clone(),
        pi_name.clone(),
    ))
}

fn indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("    ");
    }
}

fn binop_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
    }
}

fn emit_expr(expr: &Expr) -> Result<String, CompileError> {
    emit_expr_with_structs(expr, None)
}

fn emit_expr_with_structs(
    expr: &Expr,
    structs: Option<&HashMap<String, StructDecl>>,
) -> Result<String, CompileError> {
    match &expr.kind {
        ExprKind::Int(v) => Ok(v.to_string()),
        ExprKind::Float(v) => {
            let s = format!("{}", v);
            if s.contains('.') || s.contains('e') || s.contains('E') {
                Ok(s)
            } else {
                Ok(format!("{}.0", s))
            }
        }
        ExprKind::Bool(b) => Ok(if *b { "true" } else { "false" }.to_string()),
        ExprKind::Ident(s) => Ok(s.clone()),
        ExprKind::Unary { op, expr } => {
            let op_s = match op {
                UnaryOp::Neg => "-",
                UnaryOp::Not => "!",
            };
            Ok(format!("({}{})", op_s, emit_expr_with_structs(expr, structs)?))
        }
        ExprKind::Binary { op, lhs, rhs } => Ok(format!(
            "({} {} {})",
            emit_expr_with_structs(lhs, structs)?,
            binop_str(*op),
            emit_expr_with_structs(rhs, structs)?
        )),
        ExprKind::Index { base, index } => Ok(format!(
            "{}[{}]",
            emit_expr_with_structs(base, structs)?,
            emit_expr_with_structs(index, structs)?
        )),
        ExprKind::Index2D { base, row, col } => Ok(format!(
            "{}({}, {})",
            emit_expr_with_structs(base, structs)?,
            emit_expr_with_structs(row, structs)?,
            emit_expr_with_structs(col, structs)?
        )),
        ExprKind::Field { base, field } => {
            Ok(format!("{}.{}", emit_expr_with_structs(base, structs)?, field))
        }
        ExprKind::StructLit { name, fields } => {
            if let Some(smap) = structs {
                if let Some(decl) = smap.get(name) {
                    let mut ordered = Vec::with_capacity(decl.fields.len());
                    for df in &decl.fields {
                        let (_, fexpr) = fields
                            .iter()
                            .find(|(fnm, _)| fnm == &df.name)
                            .ok_or_else(|| {
                                CompileError(format!(
                                    "literal de struct '{}' no inicializa el campo '{}'",
                                    name, df.name
                                ))
                            })?;
                        ordered.push(emit_expr_with_structs(fexpr, structs)?);
                    }
                    return Ok(format!("{}{{{}}}", name, ordered.join(", ")));
                }
            }
            let mut vals = Vec::with_capacity(fields.len());
            for (_, fexpr) in fields {
                vals.push(emit_expr_with_structs(fexpr, structs)?);
            }
            Ok(format!("{}{{{}}}", name, vals.join(", ")))
        }
        ExprKind::Cast { ty, expr } => Ok(format!(
            "static_cast<{}>({})",
            cpp_scalar(*ty),
            emit_expr_with_structs(expr, structs)?
        )),
        ExprKind::Call { callee, args } => match callee.as_str() {
            "empty" if args.len() == 1 => {
                Ok(format!("{}.empty()", emit_expr_with_structs(&args[0], structs)?))
            }
            "size" if args.len() == 1 => {
                Ok(format!("{}.size()", emit_expr_with_structs(&args[0], structs)?))
            }
            "top_key" if args.len() == 1 => {
                Ok(format!("{}.top_key()", emit_expr_with_structs(&args[0], structs)?))
            }
            "top_val" if args.len() == 1 => {
                Ok(format!("{}.top_val()", emit_expr_with_structs(&args[0], structs)?))
            }
            "num_vertices" if args.len() == 1 => Ok(format!(
                "{}.num_vertices",
                emit_expr_with_structs(&args[0], structs)?
            )),
            "num_edges" if args.len() == 1 => Ok(format!(
                "{}.num_edges",
                emit_expr_with_structs(&args[0], structs)?
            )),
            "degree" if args.len() == 2 => Ok(format!(
                "{}.degree({})",
                emit_expr_with_structs(&args[0], structs)?,
                emit_expr_with_structs(&args[1], structs)?
            )),
            "out_degree" if args.len() == 2 => Ok(format!(
                "{}.out_degree({})",
                emit_expr_with_structs(&args[0], structs)?,
                emit_expr_with_structs(&args[1], structs)?
            )),
            "in_degree" if args.len() == 2 => Ok(format!(
                "{}.in_degree({})",
                emit_expr_with_structs(&args[0], structs)?,
                emit_expr_with_structs(&args[1], structs)?
            )),
            "intersect_count" if args.len() == 3 => Ok(format!(
                "graft::intersect_count({}, {}, {})",
                emit_expr_with_structs(&args[0], structs)?,
                emit_expr_with_structs(&args[1], structs)?,
                emit_expr_with_structs(&args[2], structs)?
            )),
            "abs" if args.len() == 1 => {
                Ok(format!("std::abs({})", emit_expr_with_structs(&args[0], structs)?))
            }
            "sqrt" if args.len() == 1 => {
                Ok(format!("std::sqrt({})", emit_expr_with_structs(&args[0], structs)?))
            }
            "min" if args.len() == 2 => Ok(format!(
                "std::min({}, {})",
                emit_expr_with_structs(&args[0], structs)?,
                emit_expr_with_structs(&args[1], structs)?
            )),
            "max" if args.len() == 2 => Ok(format!(
                "std::max({}, {})",
                emit_expr_with_structs(&args[0], structs)?,
                emit_expr_with_structs(&args[1], structs)?
            )),
            other => {
                let mut rendered = Vec::with_capacity(args.len());
                for a in args {
                    rendered.push(emit_expr_with_structs(a, structs)?);
                }
                Ok(format!("{}({})", other, rendered.join(", ")))
            }
        },
    }
}
