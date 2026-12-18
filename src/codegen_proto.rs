//! Prototipo mínimo de generación C++17 para Fase 1 ("hello world" BFS).
//! Traduce el AST de Graft a un header/código C++17 autocontenido con CSR y Arena
//! pre-alocada (cero allocaciones dentro del bucle principal).
//! En Fase 2 este módulo será reemplazado por Graft-IR + Safety Checker + OpenMP/CSR/CSC.

use crate::ast::*;
use std::fmt::Write;

#[derive(Debug)]
pub struct CodegenError(pub String);

impl std::fmt::Display for CodegenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "error de generación de código: {}", self.0)
    }
}

impl std::error::Error for CodegenError {}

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

pub fn emit_proto_cpp(program: &Program) -> Result<String, CodegenError> {
    let mut out = String::new();
    writeln!(out, "// Código generado por graftc 0.1 (Prototipo Fase 1)").unwrap();
    writeln!(out, "#pragma once").unwrap();
    writeln!(out, "#include <cstdint>").unwrap();
    writeln!(out, "#include <cstdlib>").unwrap();
    writeln!(out, "#include <cstring>").unwrap();
    writeln!(out, "#include <cmath>").unwrap();
    writeln!(out, "#include <algorithm>").unwrap();
    writeln!(out, "#include <vector>\n").unwrap();

    // Runtime mínimo de prototipo Fase 1 (CSR + VSet con buffer acotado)
    out.push_str(
r#"namespace graft {

struct CSRGraph {
    uint32_t num_vertices = 0;
    uint32_t num_edges = 0;
    const uint32_t* row_ptr = nullptr;
    const uint32_t* col_idx = nullptr;

    inline uint32_t degree(uint32_t v) const {
        return row_ptr[v + 1] - row_ptr[v];
    }
};

struct VSet {
    uint32_t* data = nullptr;
    uint32_t count = 0;
    uint32_t capacity = 0;

    explicit VSet(uint32_t cap) : capacity(cap) {
        data = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(cap) * sizeof(uint32_t)));
    }
    ~VSet() { std::free(data); }
    VSet(const VSet&) = delete;
    VSet& operator=(const VSet&) = delete;

    inline void clear() { count = 0; }
    inline bool empty() const { return count == 0; }
    inline uint32_t size() const { return count; }
    inline void push(uint32_t v) { data[count++] = v; }
    inline void swap_with(VSet& other) {
        std::swap(data, other.data);
        std::swap(count, other.count);
        std::swap(capacity, other.capacity);
    }
};

} // namespace graft

"#
    );

    for item in &program.items {
        if let TopItem::Algo(algo) = item {
            emit_algo(&mut out, algo)?;
        }
    }

    Ok(out)
}

fn emit_algo(out: &mut String, algo: &AlgoDecl) -> Result<(), CodegenError> {
    let ret_cpp = match &algo.ret_ty {
        TypeExpr::Scalar(s) => cpp_scalar(*s).to_string(),
        TypeExpr::Prop { elem, .. } => format!("std::vector<{}>", cpp_scalar(*elem)),
        other => {
            return Err(CodegenError(format!(
                "tipo de retorno {:?} aún no soportado en prototipo Fase 1",
                other
            )));
        }
    };

    write!(out, "inline {} {}(", ret_cpp, algo.name).unwrap();
    for (i, p) in algo.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let pty = match &p.ty {
            TypeExpr::Graph { .. } => "const graft::CSRGraph&".to_string(),
            TypeExpr::Scalar(s) => cpp_scalar(*s).to_string(),
            other => {
                return Err(CodegenError(format!(
                    "tipo de parámetro {:?} aún no soportado en prototipo Fase 1",
                    other
                )));
            }
        };
        write!(out, "{} {}", pty, p.name).unwrap();
    }
    writeln!(out, ") {{").unwrap();

    for stmt in &algo.body.stmts {
        emit_stmt(out, stmt, 1, None)?;
    }

    writeln!(out, "}}\n").unwrap();
    Ok(())
}

fn indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("    ");
    }
}

fn emit_stmt(
    out: &mut String,
    stmt: &Stmt,
    level: usize,
    emit_dst: Option<&str>,
) -> Result<(), CodegenError> {
    match &stmt.kind {
        StmtKind::VarDecl { name, ty, init } => {
            indent(out, level);
            let cty = match ty {
                ValueType::Scalar(s) => cpp_scalar(*s),
                ValueType::Struct(n) => n.as_str(),
            };
            writeln!(out, "{} {} = {};", cty, name, emit_expr(init)?).unwrap();
        }
        StmtKind::PropDecl {
            name,
            elem,
            graph,
            init,
        } => {
            indent(out, level);
            writeln!(
                out,
                "std::vector<{}> {}({}.num_vertices, static_cast<{}>({}));",
                cpp_scalar(*elem),
                name,
                graph,
                cpp_scalar(*elem),
                emit_expr(init)?
            )
            .unwrap();
        }
        StmtKind::VSetDecl { name, graph, init } => {
            indent(out, level);
            writeln!(out, "graft::VSet {}({}.num_vertices);", name, graph).unwrap();
            match init {
                VSetInit::List(elems) => {
                    for e in elems {
                        indent(out, level);
                        writeln!(out, "{}.push({});", name, emit_expr(e)?).unwrap();
                    }
                }
                VSetInit::All => {
                    indent(out, level);
                    writeln!(
                        out,
                        "for (uint32_t _v = 0; _v < {}.num_vertices; ++_v) {}.push(_v);",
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
            indent(out, level);
            let cty = match elem {
                ValueType::Scalar(s) => cpp_scalar(*s),
                ValueType::Struct(n) => n.as_str(),
            };
            writeln!(
                out,
                "std::vector<{}> {}; {}.reserve({});",
                cty,
                name,
                name,
                emit_expr(capacity)?
            )
            .unwrap();
        }
        StmtKind::Assign { target, op, value } => {
            indent(out, level);
            let t = emit_expr(target)?;
            let v = emit_expr(value)?;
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
                            CodegenError("emit() usado fuera de un edge_map con dst".to_string())
                        })?;
                        indent(out, level);
                        writeln!(out, "{}.push({});", dst, emit_expr(&args[0])?).unwrap();
                        return Ok(());
                    }
                    "swap" if args.len() == 2 => {
                        indent(out, level);
                        writeln!(
                            out,
                            "{}.swap_with({});",
                            emit_expr(&args[0])?,
                            emit_expr(&args[1])?
                        )
                        .unwrap();
                        return Ok(());
                    }
                    "clear" if args.len() == 1 => {
                        indent(out, level);
                        writeln!(out, "{}.clear();", emit_expr(&args[0])?).unwrap();
                        return Ok(());
                    }
                    _ => {}
                }
            }
            indent(out, level);
            writeln!(out, "{};", emit_expr(expr)?).unwrap();
        }
        StmtKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            indent(out, level);
            writeln!(out, "if ({}) {{", emit_expr(cond)?).unwrap();
            for s in &then_block.stmts {
                emit_stmt(out, s, level + 1, emit_dst)?;
            }
            indent(out, level);
            out.push('}');
            if let Some(eb) = else_branch {
                match eb {
                    ElseBranch::ElseBlock(blk) => {
                        writeln!(out, " else {{").unwrap();
                        for s in &blk.stmts {
                            emit_stmt(out, s, level + 1, emit_dst)?;
                        }
                        indent(out, level);
                        writeln!(out, "}}").unwrap();
                    }
                    ElseBranch::ElseIf(elif) => {
                        out.push_str(" else ");
                        emit_stmt(out, elif, level, emit_dst)?;
                    }
                }
            } else {
                out.push('\n');
            }
        }
        StmtKind::While { cond, body } => {
            indent(out, level);
            writeln!(out, "while ({}) {{", emit_expr(cond)?).unwrap();
            for s in &body.stmts {
                emit_stmt(out, s, level + 1, emit_dst)?;
            }
            indent(out, level);
            writeln!(out, "}}").unwrap();
        }
        StmtKind::For { var, source, body, .. } => {
            indent(out, level);
            match source {
                ForSource::Range { start, end } => {
                    writeln!(
                        out,
                        "for (int64_t {} = {}; {} < {}; ++{}) {{",
                        var,
                        emit_expr(start)?,
                        var,
                        emit_expr(end)?,
                        var
                    )
                    .unwrap();
                }
                ForSource::Iter(e) => {
                    return Err(CodegenError(format!(
                        "for iter {:?} se implementará en Fase 2",
                        e
                    )));
                }
            }
            for s in &body.stmts {
                emit_stmt(out, s, level + 1, emit_dst)?;
            }
            indent(out, level);
            writeln!(out, "}}").unwrap();
        }
        StmtKind::DomainOp { label, op } => {
            if let Some(lbl) = label {
                indent(out, level);
                writeln!(out, "// @{}", lbl).unwrap();
            }
            match op {
                DomainOp::VertexMap(vm) => {
                    indent(out, level);
                    if let Some(sub) = &vm.subset {
                        writeln!(
                            out,
                            "for (uint32_t _i = 0; _i < {}.size(); ++_i) {{",
                            sub
                        )
                        .unwrap();
                        indent(out, level + 1);
                        writeln!(out, "uint32_t {} = {}.data[_i];", vm.vertex_var, sub).unwrap();
                    } else {
                        writeln!(
                            out,
                            "for (uint32_t {} = 0; {} < {}.num_vertices; ++{}) {{",
                            vm.vertex_var, vm.vertex_var, vm.graph, vm.vertex_var
                        )
                        .unwrap();
                    }
                    for s in &vm.body.stmts {
                        emit_stmt(out, s, level + 1, None)?;
                    }
                    indent(out, level);
                    writeln!(out, "}}").unwrap();
                }
                DomainOp::EdgeMap(em) => {
                    indent(out, level);
                    if let Some(src_set) = &em.src_set {
                        writeln!(
                            out,
                            "for (uint32_t _fi = 0; _fi < {}.size(); ++_fi) {{",
                            src_set
                        )
                        .unwrap();
                        indent(out, level + 1);
                        writeln!(out, "uint32_t {} = {}.data[_fi];", em.src_var, src_set).unwrap();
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
                        "for (uint32_t _e = {}.row_ptr[{}]; _e < {}.row_ptr[{} + 1]; ++_e) {{",
                        em.graph, em.src_var, em.graph, em.src_var
                    )
                    .unwrap();
                    indent(out, level + 2);
                    writeln!(out, "uint32_t {} = {}.col_idx[_e];", em.dst_var, em.graph).unwrap();

                    let body_level = if let Some(c) = &em.cond {
                        indent(out, level + 2);
                        // Si el nombre de variable en cond difiere del dst_var, alias local
                        if c.dst_var != em.dst_var {
                            writeln!(out, "uint32_t {} = {};", c.dst_var, em.dst_var).unwrap();
                            indent(out, level + 2);
                        }
                        writeln!(out, "if ({}) {{", emit_expr(&c.expr)?).unwrap();
                        level + 3
                    } else {
                        level + 2
                    };

                    for s in &em.body.stmts {
                        emit_stmt(out, s, body_level, em.dst_set.as_deref())?;
                    }

                    if em.cond.is_some() {
                        indent(out, level + 2);
                        writeln!(out, "}}").unwrap();
                    }
                    indent(out, level + 1);
                    writeln!(out, "}}").unwrap();
                    indent(out, level);
                    writeln!(out, "}}").unwrap();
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
        StmtKind::ArrDecl { .. }
        | StmtKind::MatDecl { .. }
        | StmtKind::HeapDecl { .. }
        | StmtKind::ArgMin { .. }
        | StmtKind::RelaxMin { .. } => {
            return Err(CodegenError("usa el backend principal `codegen_cpp` para primitivas v0.4/v0.5".into()));
        }
        StmtKind::Return(opt) => {
            indent(out, level);
            if let Some(e) = opt {
                writeln!(out, "return {};", emit_expr(e)?).unwrap();
            } else {
                writeln!(out, "return;").unwrap();
            }
        }
    }
    Ok(())
}

fn emit_expr(expr: &Expr) -> Result<String, CodegenError> {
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
            Ok(format!("({}{})", op_s, emit_expr(expr)?))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let op_s = match op {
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
            };
            Ok(format!("({} {} {})", emit_expr(lhs)?, op_s, emit_expr(rhs)?))
        }
        ExprKind::Index { base, index } => Ok(format!("{}[{}]", emit_expr(base)?, emit_expr(index)?)),
        ExprKind::Index2D { base, row, col } => Ok(format!("{}({}, {})", emit_expr(base)?, emit_expr(row)?, emit_expr(col)?)),
        ExprKind::Field { base, field } => Ok(format!("{}.{}", emit_expr(base)?, field)),
        ExprKind::StructLit { name, fields } => {
            let mut vals = Vec::with_capacity(fields.len());
            for (_, v) in fields {
                vals.push(emit_expr(v)?);
            }
            Ok(format!("{}{{{}}}", name, vals.join(", ")))
        }
        ExprKind::Cast { ty, expr } => Ok(format!("static_cast<{}>({})", cpp_scalar(*ty), emit_expr(expr)?)),
        ExprKind::Call { callee, args } => match callee.as_str() {
            "empty" if args.len() == 1 => Ok(format!("{}.empty()", emit_expr(&args[0])?)),
            "size" if args.len() == 1 => Ok(format!("{}.size()", emit_expr(&args[0])?)),
            "num_vertices" if args.len() == 1 => {
                Ok(format!("{}.num_vertices", emit_expr(&args[0])?))
            }
            "num_edges" if args.len() == 1 => Ok(format!("{}.num_edges", emit_expr(&args[0])?)),
            "degree" | "out_degree" if args.len() == 2 => Ok(format!(
                "{}.degree({})",
                emit_expr(&args[0])?,
                emit_expr(&args[1])?
            )),
            "abs" if args.len() == 1 => Ok(format!("std::abs({})", emit_expr(&args[0])?)),
            "min" if args.len() == 2 => Ok(format!(
                "std::min({}, {})",
                emit_expr(&args[0])?,
                emit_expr(&args[1])?
            )),
            "max" if args.len() == 2 => Ok(format!(
                "std::max({}, {})",
                emit_expr(&args[0])?,
                emit_expr(&args[1])?
            )),
            other => {
                let mut rendered = Vec::with_capacity(args.len());
                for a in args {
                    rendered.push(emit_expr(a)?);
                }
                Ok(format!("{}({})", other, rendered.join(", ")))
            }
        },
    }
}
