//! Graft-IR y análisis semántico de dominio (Fase 2).
//! Extrae metadatos de grafos, propiedades, vsets, reducciones escalares,
//! condiciones de transición idempotente y reducciones sobre vértice destino.

use crate::ast::*;
use crate::span::Span;
use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for SemanticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error semántico en {}: {}", self.span, self.message)
    }
}

impl std::error::Error for SemanticError {}

#[derive(Debug, Clone)]
pub struct GraphInfo {
    pub directed: bool,
    pub weight: Option<ScalarType>,
}

#[derive(Debug, Clone)]
pub struct PropInfo {
    pub elem: ScalarType,
    pub graph: String,
    pub is_returned: bool,
}

#[derive(Debug, Clone)]
pub struct EdgeReducePattern {
    pub dst_prop: String,
    pub op: AssignOp,
    pub rhs: Expr,
}

#[derive(Debug, Clone)]
pub struct OneShotCondPattern {
    pub prop_name: String,
    pub expected_val: Expr,
}

#[derive(Debug, Clone)]
pub enum StageKindInfo {
    VertexMap {
        graph: String,
        subset: Option<String>,
        scalar_reductions: Vec<(String, AssignOp, ScalarType)>,
    },
    EdgeMap {
        graph: String,
        src_set: Option<String>,
        dst_set: Option<String>,
        body_kind: EdgeBodyKind,
        one_shot_cond: Option<OneShotCondPattern>,
        dst_reduce: Option<EdgeReducePattern>,
    },
    ForLoop {
        simd: bool,
    },
}

#[derive(Debug, Clone)]
pub struct StageInfo {
    pub name: String,
    pub span: Span,
    pub kind: StageKindInfo,
    pub reads_props: HashSet<String>,
    pub writes_props: HashSet<String>,
    pub has_fp_reduction: bool,
}

#[derive(Debug, Clone)]
pub struct AlgoAnalysis {
    pub algo_name: String,
    pub graphs: HashMap<String, GraphInfo>,
    pub props: HashMap<String, PropInfo>,
    pub vsets: HashMap<String, String>,
    pub scalars: HashMap<String, ScalarType>,
    pub stages: HashMap<String, StageInfo>,
    pub stage_order: Vec<String>,
    pub returned_prop: Option<String>,
}

pub fn analyze_algo(algo: &AlgoDecl) -> Result<AlgoAnalysis, SemanticError> {
    let mut graphs = HashMap::new();
    let mut props = HashMap::new();
    let mut vsets = HashMap::new();
    let mut scalars = HashMap::new();
    let mut stages = HashMap::new();
    let mut stage_order = Vec::new();
    let mut returned_prop = None;

    for p in &algo.params {
        match &p.ty {
            TypeExpr::Graph { directed, weight } => {
                graphs.insert(
                    p.name.clone(),
                    GraphInfo {
                        directed: *directed,
                        weight: *weight,
                    },
                );
            }
            TypeExpr::Scalar(s) => {
                scalars.insert(p.name.clone(), *s);
            }
            TypeExpr::Prop { elem, graph } => {
                props.insert(
                    p.name.clone(),
                    PropInfo {
                        elem: *elem,
                        graph: graph.clone(),
                        is_returned: false,
                    },
                );
            }
            TypeExpr::VSet { graph } => {
                vsets.insert(p.name.clone(), graph.clone());
            }
            TypeExpr::Buf { .. }
            | TypeExpr::Arr { .. }
            | TypeExpr::Mat { .. }
            | TypeExpr::Struct(_)
            | TypeExpr::Heap { .. }
            | TypeExpr::Void => {}
        }
    }

    collect_block(
        &algo.body,
        &graphs,
        &mut props,
        &mut vsets,
        &mut scalars,
        &mut stages,
        &mut stage_order,
        &mut returned_prop,
    )?;

    if let Some(ref rname) = returned_prop {
        if let Some(pi) = props.get_mut(rname) {
            pi.is_returned = true;
        }
    }

    Ok(AlgoAnalysis {
        algo_name: algo.name.clone(),
        graphs,
        props,
        vsets,
        scalars,
        stages,
        stage_order,
        returned_prop,
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_block(
    block: &Block,
    graphs: &HashMap<String, GraphInfo>,
    props: &mut HashMap<String, PropInfo>,
    vsets: &mut HashMap<String, String>,
    scalars: &mut HashMap<String, ScalarType>,
    stages: &mut HashMap<String, StageInfo>,
    stage_order: &mut Vec<String>,
    returned_prop: &mut Option<String>,
) -> Result<(), SemanticError> {
    for stmt in &block.stmts {
        match &stmt.kind {
            StmtKind::VarDecl { name, ty, .. } => {
                if let ValueType::Scalar(s) = ty {
                    scalars.insert(name.clone(), *s);
                }
            }
            StmtKind::PropDecl {
                name, elem, graph, ..
            } => {
                if !graphs.contains_key(graph) {
                    return Err(SemanticError {
                        message: format!("grafo desconocido '{}' en prop '{}'", graph, name),
                        span: stmt.span,
                    });
                }
                props.insert(
                    name.clone(),
                    PropInfo {
                        elem: *elem,
                        graph: graph.clone(),
                        is_returned: false,
                    },
                );
            }
            StmtKind::VSetDecl { name, graph, .. } => {
                if !graphs.contains_key(graph) {
                    return Err(SemanticError {
                        message: format!("grafo desconocido '{}' en vset '{}'", graph, name),
                        span: stmt.span,
                    });
                }
                vsets.insert(name.clone(), graph.clone());
            }
            StmtKind::If {
                then_block,
                else_branch,
                ..
            } => {
                collect_block(
                    then_block,
                    graphs,
                    props,
                    vsets,
                    scalars,
                    stages,
                    stage_order,
                    returned_prop,
                )?;
                if let Some(eb) = else_branch {
                    match eb {
                        ElseBranch::ElseBlock(b) => collect_block(
                            b,
                            graphs,
                            props,
                            vsets,
                            scalars,
                            stages,
                            stage_order,
                            returned_prop,
                        )?,
                        ElseBranch::ElseIf(elif) => {
                            let tmp = Block {
                                stmts: vec![(**elif).clone()],
                                span: elif.span,
                            };
                            collect_block(
                                &tmp,
                                graphs,
                                props,
                                vsets,
                                scalars,
                                stages,
                                stage_order,
                                returned_prop,
                            )?;
                        }
                    }
                }
            }
            StmtKind::While { body, .. } => {
                collect_block(
                    body,
                    graphs,
                    props,
                    vsets,
                    scalars,
                    stages,
                    stage_order,
                    returned_prop,
                )?;
            }
            StmtKind::For { label, simd, body, .. } => {
                if let Some(lbl) = label {
                    stage_order.push(lbl.clone());
                    stages.insert(
                        lbl.clone(),
                        StageInfo {
                            name: lbl.clone(),
                            span: stmt.span,
                            kind: StageKindInfo::ForLoop { simd: *simd },
                            reads_props: HashSet::new(),
                            writes_props: HashSet::new(),
                            has_fp_reduction: false,
                        },
                    );
                }
                collect_block(
                    body,
                    graphs,
                    props,
                    vsets,
                    scalars,
                    stages,
                    stage_order,
                    returned_prop,
                )?;
            }
            StmtKind::Return(Some(expr)) => {
                if let ExprKind::Ident(id) = &expr.kind {
                    if props.contains_key(id) {
                        *returned_prop = Some(id.clone());
                    }
                }
            }
            StmtKind::DomainOp { label, op } => {
                let stage_name = label
                    .clone()
                    .unwrap_or_else(|| format!("__anon_{}", stage_order.len()));
                if stages.contains_key(&stage_name) {
                    return Err(SemanticError {
                        message: format!("etiqueta de etapa duplicada '@{}'", stage_name),
                        span: stmt.span,
                    });
                }

                let mut reads_props = HashSet::new();
                let mut writes_props = HashSet::new();
                let mut has_fp_reduction = false;

                let kind_info = match op {
                    DomainOp::VertexMap(vm) => {
                        if !graphs.contains_key(&vm.graph) {
                            return Err(SemanticError {
                                message: format!("grafo desconocido '{}' en vertex_map", vm.graph),
                                span: stmt.span,
                            });
                        }
                        let mut scalar_reductions = Vec::new();
                        scan_vertex_map_body(
                            &vm.body,
                            props,
                            scalars,
                            &mut reads_props,
                            &mut writes_props,
                            &mut scalar_reductions,
                        );
                        for (_, _, ty) in &scalar_reductions {
                            if matches!(ty, ScalarType::F32 | ScalarType::F64) {
                                has_fp_reduction = true;
                            }
                        }
                        StageKindInfo::VertexMap {
                            graph: vm.graph.clone(),
                            subset: vm.subset.clone(),
                            scalar_reductions,
                        }
                    }
                    DomainOp::EdgeMap(em) => {
                        if !graphs.contains_key(&em.graph) {
                            return Err(SemanticError {
                                message: format!("grafo desconocido '{}' en edge_map", em.graph),
                                span: stmt.span,
                            });
                        }
                        let one_shot_cond = detect_one_shot_cond(em, props);
                        let dst_reduce = detect_dst_reduce(em, props);
                        if let Some(ref dr) = dst_reduce {
                            if let Some(pi) = props.get(&dr.dst_prop) {
                                if matches!(pi.elem, ScalarType::F32 | ScalarType::F64) {
                                    has_fp_reduction = true;
                                }
                            }
                        }
                        scan_block_props(&em.body, props, &mut reads_props, &mut writes_props);
                        if let Some(ref c) = em.cond {
                            scan_expr_props(&c.expr, props, &mut reads_props);
                        }
                        StageKindInfo::EdgeMap {
                            graph: em.graph.clone(),
                            src_set: em.src_set.clone(),
                            dst_set: em.dst_set.clone(),
                            body_kind: em.body_kind,
                            one_shot_cond,
                            dst_reduce,
                        }
                    }
                };

                stage_order.push(stage_name.clone());
                stages.insert(
                    stage_name.clone(),
                    StageInfo {
                        name: stage_name,
                        span: stmt.span,
                        kind: kind_info,
                        reads_props,
                        writes_props,
                        has_fp_reduction,
                    },
                );
            }
            _ => {}
        }
    }
    Ok(())
}

fn detect_one_shot_cond(
    em: &EdgeMapOp,
    props: &HashMap<String, PropInfo>,
) -> Option<OneShotCondPattern> {
    if em.body_kind != EdgeBodyKind::Update {
        return None;
    }
    let cond = em.cond.as_ref()?;
    // Patrón: `prop[v] == const_expr` donde `v` es cond.dst_var
    let ExprKind::Binary {
        op: BinOp::Eq,
        lhs,
        rhs,
    } = &cond.expr.kind
    else {
        return None;
    };
    let ExprKind::Index { base, index } = &lhs.kind else {
        return None;
    };
    let ExprKind::Ident(prop_name) = &base.kind else {
        return None;
    };
    let ExprKind::Ident(idx_var) = &index.kind else {
        return None;
    };
    if idx_var != &cond.dst_var || !props.contains_key(prop_name) {
        return None;
    }
    // Verificar que el cuerpo sobrescribe prop[em.dst_var]
    let writes_prop = em.body.stmts.iter().any(|s| match &s.kind {
        StmtKind::Assign {
            target,
            op: AssignOp::Assign,
            ..
        } => matches!(
            &target.kind,
            ExprKind::Index { base, index }
            if matches!(&base.kind, ExprKind::Ident(p) if p == prop_name)
                && matches!(&index.kind, ExprKind::Ident(iv) if iv == &em.dst_var)
        ),
        _ => false,
    });
    if writes_prop {
        Some(OneShotCondPattern {
            prop_name: prop_name.clone(),
            expected_val: (**rhs).clone(),
        })
    } else {
        None
    }
}

fn detect_dst_reduce(
    em: &EdgeMapOp,
    props: &HashMap<String, PropInfo>,
) -> Option<EdgeReducePattern> {
    if em.body_kind != EdgeBodyKind::Reduce || em.body.stmts.len() != 1 {
        return None;
    }
    let StmtKind::Assign { target, op, value } = &em.body.stmts[0].kind else {
        return None;
    };
    if *op == AssignOp::Assign {
        return None;
    }
    let ExprKind::Index { base, index } = &target.kind else {
        return None;
    };
    let ExprKind::Ident(dst_prop) = &base.kind else {
        return None;
    };
    let ExprKind::Ident(idx_var) = &index.kind else {
        return None;
    };
    if idx_var != &em.dst_var || !props.contains_key(dst_prop) {
        return None;
    }
    Some(EdgeReducePattern {
        dst_prop: dst_prop.clone(),
        op: *op,
        rhs: value.clone(),
    })
}

fn scan_vertex_map_body(
    block: &Block,
    props: &HashMap<String, PropInfo>,
    outer_scalars: &HashMap<String, ScalarType>,
    reads: &mut HashSet<String>,
    writes: &mut HashSet<String>,
    scalar_reductions: &mut Vec<(String, AssignOp, ScalarType)>,
) {
    let mut local_vars = HashSet::new();
    scan_vm_block_inner(
        block,
        props,
        outer_scalars,
        &mut local_vars,
        reads,
        writes,
        scalar_reductions,
    );
}

fn scan_vm_block_inner(
    block: &Block,
    props: &HashMap<String, PropInfo>,
    outer_scalars: &HashMap<String, ScalarType>,
    local_vars: &mut HashSet<String>,
    reads: &mut HashSet<String>,
    writes: &mut HashSet<String>,
    scalar_reductions: &mut Vec<(String, AssignOp, ScalarType)>,
) {
    for stmt in &block.stmts {
        match &stmt.kind {
            StmtKind::VarDecl { name, init, .. } => {
                scan_expr_props(init, props, reads);
                local_vars.insert(name.clone());
            }
            StmtKind::Assign { target, op, value } => {
                scan_expr_props(value, props, reads);
                match &target.kind {
                    ExprKind::Index { base, index } => {
                        scan_expr_props(index, props, reads);
                        if let ExprKind::Ident(p) = &base.kind {
                            if props.contains_key(p) {
                                writes.insert(p.clone());
                            }
                        }
                    }
                    ExprKind::Ident(v) => {
                        if *op != AssignOp::Assign && !local_vars.contains(v) {
                            if let Some(&ty) = outer_scalars.get(v) {
                                if !scalar_reductions.iter().any(|(n, _, _)| n == v) {
                                    scalar_reductions.push((v.clone(), *op, ty));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                scan_expr_props(cond, props, reads);
                scan_vm_block_inner(
                    then_block,
                    props,
                    outer_scalars,
                    local_vars,
                    reads,
                    writes,
                    scalar_reductions,
                );
                if let Some(eb) = else_branch {
                    match eb {
                        ElseBranch::ElseBlock(b) => scan_vm_block_inner(
                            b,
                            props,
                            outer_scalars,
                            local_vars,
                            reads,
                            writes,
                            scalar_reductions,
                        ),
                        ElseBranch::ElseIf(elif) => {
                            let tmp = Block {
                                stmts: vec![(**elif).clone()],
                                span: elif.span,
                            };
                            scan_vm_block_inner(
                                &tmp,
                                props,
                                outer_scalars,
                                local_vars,
                                reads,
                                writes,
                                scalar_reductions,
                            );
                        }
                    }
                }
            }
            StmtKind::Expr(e) => scan_expr_props(e, props, reads),
            _ => {}
        }
    }
}

fn scan_block_props(
    block: &Block,
    props: &HashMap<String, PropInfo>,
    reads: &mut HashSet<String>,
    writes: &mut HashSet<String>,
) {
    for stmt in &block.stmts {
        match &stmt.kind {
            StmtKind::VarDecl { init, .. } => scan_expr_props(init, props, reads),
            StmtKind::Assign { target, value, .. } => {
                scan_expr_props(value, props, reads);
                if let ExprKind::Index { base, index } = &target.kind {
                    scan_expr_props(index, props, reads);
                    if let ExprKind::Ident(p) = &base.kind {
                        if props.contains_key(p) {
                            writes.insert(p.clone());
                        }
                    }
                }
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                scan_expr_props(cond, props, reads);
                scan_block_props(then_block, props, reads, writes);
                if let Some(ElseBranch::ElseBlock(b)) = else_branch {
                    scan_block_props(b, props, reads, writes);
                }
            }
            StmtKind::Expr(e) => scan_expr_props(e, props, reads),
            _ => {}
        }
    }
}

fn scan_expr_props(expr: &Expr, props: &HashMap<String, PropInfo>, reads: &mut HashSet<String>) {
    match &expr.kind {
        ExprKind::Index { base, index } => {
            if let ExprKind::Ident(p) = &base.kind {
                if props.contains_key(p) {
                    reads.insert(p.clone());
                }
            } else {
                scan_expr_props(base, props, reads);
            }
            scan_expr_props(index, props, reads);
        }
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
            scan_expr_props(expr, props, reads);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            scan_expr_props(lhs, props, reads);
            scan_expr_props(rhs, props, reads);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                scan_expr_props(a, props, reads);
            }
        }
        _ => {}
    }
}
