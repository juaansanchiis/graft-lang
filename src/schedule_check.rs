//! Verificador de Legalidad de Schedules (Safety Checker).
//! Valida cada directiva de `schedule` frente al análisis semántico de `algo`
//! y rechaza transformaciones ilegales en tiempo de compilación.

use crate::ast::*;
use crate::ir::{AlgoAnalysis, SemanticError, StageKindInfo};
use crate::span::Span;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutPolicy {
    Auto,
    Csr,
    Csc,
    CsrCsc,
    BitMatrix,
    EdgeList,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrontierRepPolicy {
    Sparse,
    Bitset,
    Adaptive { dense_ratio: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectionPolicy {
    Push,
    Pull,
    Hybrid { push_to_pull: i64, pull_to_push: i64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelPolicy {
    Serial,
    OmpStatic { min_grain: i64 },
    OmpDynamic { chunk: i64, min_grain: i64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupPolicy {
    None,
    AtomicCas,
    Bitmap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePolicy {
    None,
    SrcRange { block_kb: usize },
    DstRange { block_kb: usize },
}

#[derive(Debug, Clone)]
pub struct StageSchedule {
    pub direction: DirectionPolicy,
    pub parallel: ParallelPolicy,
    pub dedup: DedupPolicy,
    pub order_unordered: bool,
    pub prefetch_dist: Option<usize>,
    pub unroll: usize,
    pub vectorize_avx2: bool,
    pub assoc_fp: bool,
    pub tile: TilePolicy,
}

impl Default for StageSchedule {
    fn default() -> Self {
        Self {
            direction: DirectionPolicy::Push,
            parallel: ParallelPolicy::Serial,
            dedup: DedupPolicy::None,
            order_unordered: false,
            prefetch_dist: None,
            unroll: 1,
            vectorize_avx2: false,
            assoc_fp: false,
            tile: TilePolicy::None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedSchedule {
    pub name: String,
    pub layouts: HashMap<String, LayoutPolicy>,
    pub frontiers: HashMap<String, FrontierRepPolicy>,
    pub stages: HashMap<String, StageSchedule>,
    pub fusions: Vec<(String, String)>,
}

impl ResolvedSchedule {
    pub fn default_for(analysis: &AlgoAnalysis) -> Self {
        let mut layouts = HashMap::new();
        for g in analysis.graphs.keys() {
            layouts.insert(g.clone(), LayoutPolicy::Auto);
        }
        let mut frontiers = HashMap::new();
        for vs in analysis.vsets.keys() {
            frontiers.insert(vs.clone(), FrontierRepPolicy::Sparse);
        }
        let mut stages = HashMap::new();
        for st in analysis.stages.keys() {
            stages.insert(st.clone(), StageSchedule::default());
        }
        Self {
            name: format!("Default_{}", analysis.algo_name),
            layouts,
            frontiers,
            stages,
            fusions: Vec::new(),
        }
    }
}

pub fn check_and_resolve_schedule(
    analysis: &AlgoAnalysis,
    sched: &ScheduleDecl,
) -> Result<ResolvedSchedule, SemanticError> {
    if sched.target_algo != analysis.algo_name {
        return Err(SemanticError {
            message: format!(
                "el schedule '{}' apunta al algoritmo '{}', pero se está compilando '{}'",
                sched.name, sched.target_algo, analysis.algo_name
            ),
            span: sched.span,
        });
    }

    let mut res = ResolvedSchedule::default_for(analysis);
    res.name = sched.name.clone();

    // Pasada 1: layouts y frontier_rep
    for dir in &sched.directives {
        match dir {
            SchedDirective::Layout { graph, value, span } => {
                if !analysis.graphs.contains_key(graph) {
                    return Err(SemanticError {
                        message: format!("grafo desconocido '{}' en directiva layout", graph),
                        span: *span,
                    });
                }
                let pol = parse_layout(value, *span)?;
                res.layouts.insert(graph.clone(), pol);
            }
            SchedDirective::FrontierRep { vset, value, span } => {
                if !analysis.vsets.contains_key(vset) {
                    return Err(SemanticError {
                        message: format!("vset desconocido '{}' en directiva frontier_rep", vset),
                        span: *span,
                    });
                }
                let pol = parse_frontier_rep(value, *span)?;
                res.frontiers.insert(vset.clone(), pol);
            }
            _ => {}
        }
    }

    // Pasada 2: opciones por etapa + verificación de legalidad
    for dir in &sched.directives {
        if let SchedDirective::OnStage {
            stage,
            options,
            span,
        } = dir
        {
            let Some(st_info) = analysis.stages.get(stage) else {
                return Err(SemanticError {
                    message: format!("etapa desconocida '@{}' en schedule '{}'", stage, sched.name),
                    span: *span,
                });
            };
            let mut ss = res.stages.get(stage).cloned().unwrap_or_default();
            for opt in options {
                apply_stage_option(&mut ss, opt)?;
            }

            // Reglas del Safety Checker sobre la etapa
            match &st_info.kind {
                StageKindInfo::EdgeMap {
                    graph,
                    one_shot_cond,
                    dst_reduce,
                    ..
                } => {
                    let g_info = &analysis.graphs[graph];
                    let g_layout = res.layouts[graph];

                    if matches!(ss.direction, DirectionPolicy::Pull | DirectionPolicy::Hybrid { .. }) {
                        // 1. Verificar contrato semántico del cuerpo
                        if one_shot_cond.is_none() && dst_reduce.is_none() {
                            return Err(SemanticError {
                                message: format!(
                                    "direction=pull/hybrid ilegal en '@{}': el edge_map debe ser una reducción sobre destino o una actualización condicional idempotente `cond(v)`",
                                    stage
                                ),
                                span: *span,
                            });
                        }
                        // 2. Verificar disponibilidad de aristas entrantes (CSC) en grafos dirigidos
                        if g_info.directed && matches!(g_layout, LayoutPolicy::Csr | LayoutPolicy::EdgeList) {
                            return Err(SemanticError {
                                message: format!(
                                    "direction=pull/hybrid ilegal en '@{}': el DiGraph '{}' usa layout CSR/edgelist sin aristas entrantes (usa csc, csr_csc o auto)",
                                    stage, graph
                                ),
                                span: *span,
                            });
                        }
                    }

                    // 3. Reordenación flotante explícita
                    if st_info.has_fp_reduction && (ss.vectorize_avx2 || ss.unroll > 1) && !ss.assoc_fp {
                        return Err(SemanticError {
                            message: format!(
                                "vectorize/unroll sobre reducción flotante en '@{}' requiere declarar explícitamente `assoc_fp = true;`",
                                stage
                            ),
                            span: *span,
                        });
                    }
                }
                StageKindInfo::VertexMap { .. } => {
                    if ss.direction != DirectionPolicy::Push {
                        return Err(SemanticError {
                            message: format!(
                                "la directiva `direction` no aplica a vertex_map '@{}'",
                                stage
                            ),
                            span: *span,
                        });
                    }
                    if st_info.has_fp_reduction && ss.vectorize_avx2 && !ss.assoc_fp {
                        return Err(SemanticError {
                            message: format!(
                                "vectorize=avx2 sobre reducción flotante en vertex_map '@{}' requiere `assoc_fp = true;`",
                                stage
                            ),
                            span: *span,
                        });
                    }
                }
                StageKindInfo::ForLoop { .. } => {}
            }

            res.stages.insert(stage.clone(), ss);
        }
    }

    // Pasada 3: verificación de fuse(@A, @B)
    for dir in &sched.directives {
        if let SchedDirective::Fuse {
            first_stage,
            second_stage,
            span,
        } = dir
        {
            let Some(st_a) = analysis.stages.get(first_stage) else {
                return Err(SemanticError {
                    message: format!("fuse: etapa desconocida '@{}'", first_stage),
                    span: *span,
                });
            };
            let Some(st_b) = analysis.stages.get(second_stage) else {
                return Err(SemanticError {
                    message: format!("fuse: etapa desconocida '@{}'", second_stage),
                    span: *span,
                });
            };

            let ss_a = &res.stages[first_stage];
            if matches!(st_a.kind, StageKindInfo::EdgeMap { .. }) {
                if ss_a.direction != DirectionPolicy::Pull {
                    return Err(SemanticError {
                        message: format!(
                            "fuse(@{}, @{}) ilegal: fusionar un edge_map con un vertex_map exige direction=pull en '@{}' para eliminar dependencias cruzadas entre vértices",
                            first_stage, second_stage, first_stage
                        ),
                        span: *span,
                    });
                }
                if matches!(ss_a.tile, TilePolicy::SrcRange { .. }) {
                    return Err(SemanticError {
                        message: format!(
                            "fuse(@{}, @{}) incompatible con tile=src_range en '@{}': el tiling por origen produce sumas parciales en memoria",
                            first_stage, second_stage, first_stage
                        ),
                        span: *span,
                    });
                }
            }
            if !matches!(st_b.kind, StageKindInfo::VertexMap { .. }) {
                return Err(SemanticError {
                    message: format!(
                        "fuse(@{}, @{}) ilegal: la segunda etapa '@{}' debe ser un vertex_map sin dependencias cruzadas",
                        first_stage, second_stage, second_stage
                    ),
                    span: *span,
                });
            }
            res.fusions.push((first_stage.clone(), second_stage.clone()));
        }
    }

    Ok(res)
}

fn parse_layout(val: &SchedValue, span: Span) -> Result<LayoutPolicy, SemanticError> {
    match val {
        SchedValue::Ident(s) => match s.as_str() {
            "auto" => Ok(LayoutPolicy::Auto),
            "csr" => Ok(LayoutPolicy::Csr),
            "csc" => Ok(LayoutPolicy::Csc),
            "csr_csc" => Ok(LayoutPolicy::CsrCsc),
            "bitmatrix" => Ok(LayoutPolicy::BitMatrix),
            "edgelist" => Ok(LayoutPolicy::EdgeList),
            other => Err(SemanticError {
                message: format!("layout desconocido '{}'", other),
                span,
            }),
        },
        _ => Err(SemanticError {
            message: "layout debe ser un identificador (auto, csr, csc, csr_csc, bitmatrix, edgelist)".to_string(),
            span,
        }),
    }
}

fn parse_frontier_rep(val: &SchedValue, span: Span) -> Result<FrontierRepPolicy, SemanticError> {
    match val {
        SchedValue::Ident(s) if s == "sparse" => Ok(FrontierRepPolicy::Sparse),
        SchedValue::Ident(s) if s == "bitset" => Ok(FrontierRepPolicy::Bitset),
        SchedValue::Call { name, args } if name == "adaptive" => {
            let mut ratio = 0.05;
            for (k, v) in args {
                if k == "dense_ratio" {
                    ratio = expect_f64(v, span, "dense_ratio")?;
                } else {
                    return Err(SemanticError {
                        message: format!("parámetro desconocido '{}' en adaptive(...)", k),
                        span,
                    });
                }
            }
            Ok(FrontierRepPolicy::Adaptive { dense_ratio: ratio })
        }
        _ => Err(SemanticError {
            message: "frontier_rep debe ser sparse, bitset o adaptive(dense_ratio=...)".to_string(),
            span,
        }),
    }
}

fn apply_stage_option(ss: &mut StageSchedule, opt: &SchedOption) -> Result<(), SemanticError> {
    match opt.key.as_str() {
        "direction" => match &opt.value {
            SchedValue::Ident(s) if s == "push" => ss.direction = DirectionPolicy::Push,
            SchedValue::Ident(s) if s == "pull" => ss.direction = DirectionPolicy::Pull,
            SchedValue::Call { name, args } if name == "hybrid" => {
                let mut p2p = 15;
                let mut pl2p = 24;
                for (k, v) in args {
                    match k.as_str() {
                        "push_to_pull" => p2p = expect_i64(v, opt.span, "push_to_pull")?,
                        "pull_to_push" => pl2p = expect_i64(v, opt.span, "pull_to_push")?,
                        other => {
                            return Err(SemanticError {
                                message: format!("parámetro desconocido '{}' en hybrid(...)", other),
                                span: opt.span,
                            });
                        }
                    }
                }
                ss.direction = DirectionPolicy::Hybrid {
                    push_to_pull: p2p,
                    pull_to_push: pl2p,
                };
            }
            _ => {
                return Err(SemanticError {
                    message: "direction debe ser push, pull o hybrid(...)".to_string(),
                    span: opt.span,
                });
            }
        },
        "parallel" => match &opt.value {
            SchedValue::Ident(s) if s == "serial" => ss.parallel = ParallelPolicy::Serial,
            SchedValue::Ident(s) if s == "omp_static" => {
                ss.parallel = ParallelPolicy::OmpStatic { min_grain: 2048 };
            }
            SchedValue::Call { name, args } if name == "omp_static" => {
                let mut grain = 2048;
                for (k, v) in args {
                    if k == "min_grain" {
                        grain = expect_i64(v, opt.span, "min_grain")?;
                    } else {
                        return Err(SemanticError {
                            message: format!("parámetro desconocido '{}' en omp_static", k),
                            span: opt.span,
                        });
                    }
                }
                ss.parallel = ParallelPolicy::OmpStatic { min_grain: grain };
            }
            SchedValue::Call { name, args } if name == "omp_dynamic" => {
                let mut chunk = 256;
                let mut grain = 1024;
                for (k, v) in args {
                    match k.as_str() {
                        "chunk" => chunk = expect_i64(v, opt.span, "chunk")?,
                        "min_grain" => grain = expect_i64(v, opt.span, "min_grain")?,
                        other => {
                            return Err(SemanticError {
                                message: format!("parámetro desconocido '{}' en omp_dynamic", other),
                                span: opt.span,
                            });
                        }
                    }
                }
                ss.parallel = ParallelPolicy::OmpDynamic {
                    chunk,
                    min_grain: grain,
                };
            }
            _ => {
                return Err(SemanticError {
                    message: "parallel debe ser serial, omp_static o omp_dynamic(...)".to_string(),
                    span: opt.span,
                });
            }
        },
        "dedup" => match &opt.value {
            SchedValue::Ident(s) if s == "none" => ss.dedup = DedupPolicy::None,
            SchedValue::Ident(s) if s == "atomic_cas" => ss.dedup = DedupPolicy::AtomicCas,
            SchedValue::Ident(s) if s == "bitmap" => ss.dedup = DedupPolicy::Bitmap,
            _ => {
                return Err(SemanticError {
                    message: "dedup debe ser none, atomic_cas o bitmap".to_string(),
                    span: opt.span,
                });
            }
        },
        "order" => match &opt.value {
            SchedValue::Ident(s) if s == "ordered" => ss.order_unordered = false,
            SchedValue::Ident(s) if s == "unordered" => ss.order_unordered = true,
            _ => {
                return Err(SemanticError {
                    message: "order debe ser ordered o unordered".to_string(),
                    span: opt.span,
                });
            }
        },
        "prefetch" => match &opt.value {
            SchedValue::Ident(s) if s == "none" => ss.prefetch_dist = None,
            SchedValue::Call { name, args } if name == "source" => {
                let mut dist = 16usize;
                for (k, v) in args {
                    if k == "dist" {
                        dist = expect_i64(v, opt.span, "dist")?.max(1) as usize;
                    } else {
                        return Err(SemanticError {
                            message: format!("parámetro desconocido '{}' en prefetch source", k),
                            span: opt.span,
                        });
                    }
                }
                ss.prefetch_dist = Some(dist);
            }
            _ => {
                return Err(SemanticError {
                    message: "prefetch debe ser none o source(dist=...)".to_string(),
                    span: opt.span,
                });
            }
        },
        "unroll" => {
            let u = expect_i64(&opt.value, opt.span, "unroll")?;
            if !(1..=8).contains(&u) {
                return Err(SemanticError {
                    message: "unroll debe estar entre 1 y 8".to_string(),
                    span: opt.span,
                });
            }
            ss.unroll = u as usize;
        }
        "vectorize" => match &opt.value {
            SchedValue::Ident(s) if s == "none" => ss.vectorize_avx2 = false,
            SchedValue::Ident(s) if s == "avx2" => ss.vectorize_avx2 = true,
            _ => {
                return Err(SemanticError {
                    message: "vectorize debe ser none o avx2".to_string(),
                    span: opt.span,
                });
            }
        },
        "assoc_fp" => match opt.value {
            SchedValue::Bool(b) => ss.assoc_fp = b,
            _ => {
                return Err(SemanticError {
                    message: "assoc_fp debe ser true o false".to_string(),
                    span: opt.span,
                });
            }
        },
        "tile" => match &opt.value {
            SchedValue::Ident(s) if s == "none" => ss.tile = TilePolicy::None,
            SchedValue::Call { name, args } if name == "src_range" || name == "dst_range" => {
                let mut kb = 256usize;
                for (k, v) in args {
                    if k == "block_kb" {
                        kb = expect_i64(v, opt.span, "block_kb")?.max(16) as usize;
                    } else {
                        return Err(SemanticError {
                            message: format!("parámetro desconocido '{}' en tile", k),
                            span: opt.span,
                        });
                    }
                }
                ss.tile = if name == "src_range" {
                    TilePolicy::SrcRange { block_kb: kb }
                } else {
                    TilePolicy::DstRange { block_kb: kb }
                };
            }
            _ => {
                return Err(SemanticError {
                    message: "tile debe ser none, src_range(block_kb=...) o dst_range(block_kb=...)".to_string(),
                    span: opt.span,
                });
            }
        },
        other => {
            return Err(SemanticError {
                message: format!("opción de etapa desconocida '{}'", other),
                span: opt.span,
            });
        }
    }
    Ok(())
}

fn expect_i64(val: &SchedValue, span: Span, name: &str) -> Result<i64, SemanticError> {
    match val {
        SchedValue::Int(v) => Ok(*v),
        _ => Err(SemanticError {
            message: format!("'{}' debe ser un entero", name),
            span,
        }),
    }
}

fn expect_f64(val: &SchedValue, span: Span, name: &str) -> Result<f64, SemanticError> {
    match val {
        SchedValue::Float(v) => Ok(*v),
        SchedValue::Int(v) => Ok(*v as f64),
        _ => Err(SemanticError {
            message: format!("'{}' debe ser un número", name),
            span,
        }),
    }
}
