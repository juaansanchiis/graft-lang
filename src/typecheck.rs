//! Typechecker estático completo de expresiones, structs y heaps para Graft (v0.5).
//! Se ejecuta antes del backend C++ para detectar errores de tipos, aridad,
//! campos inexistentes, mutabilidad básica y control de flujo con ubicación exacta.

use crate::ast::*;
use crate::span::Span;
use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for TypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error de tipos en {}: {}", self.span, self.message)
    }
}

impl std::error::Error for TypeError {}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ty {
    AnyInt,
    AnyFloat,
    Scalar(ScalarType),
    Struct(String),
    Graph { directed: bool, weight: Option<ScalarType> },
    Prop { elem: ScalarType, graph: String },
    VSet { graph: String },
    Buf { elem: ValueType },
    Arr { elem: ValueType },
    Mat { elem: ScalarType },
    Heap { key: ScalarType, val: ValueType, is_max: bool },
    Void,
}

impl Ty {
    fn from_value(v: &ValueType) -> Self {
        match v {
            ValueType::Scalar(s) => Ty::Scalar(*s),
            ValueType::Struct(n) => Ty::Struct(n.clone()),
        }
    }

    fn from_type_expr(t: &TypeExpr) -> Self {
        match t {
            TypeExpr::Scalar(s) => Ty::Scalar(*s),
            TypeExpr::Struct(n) => Ty::Struct(n.clone()),
            TypeExpr::Graph { directed, weight } => Ty::Graph {
                directed: *directed,
                weight: *weight,
            },
            TypeExpr::Prop { elem, graph } => Ty::Prop {
                elem: *elem,
                graph: graph.clone(),
            },
            TypeExpr::VSet { graph } => Ty::VSet {
                graph: graph.clone(),
            },
            TypeExpr::Buf { elem } => Ty::Buf { elem: elem.clone() },
            TypeExpr::Arr { elem } => Ty::Arr { elem: elem.clone() },
            TypeExpr::Mat { elem } => Ty::Mat { elem: *elem },
            TypeExpr::Heap { key, val, is_max } => Ty::Heap {
                key: *key,
                val: val.clone(),
                is_max: *is_max,
            },
            TypeExpr::Void => Ty::Void,
        }
    }

    fn is_int(&self) -> bool {
        matches!(
            self,
            Ty::AnyInt
                | Ty::Scalar(
                    ScalarType::U8
                        | ScalarType::I32
                        | ScalarType::I64
                        | ScalarType::U32
                        | ScalarType::U64
                        | ScalarType::Vertex
                )
        )
    }

    fn is_float(&self) -> bool {
        matches!(
            self,
            Ty::AnyFloat | Ty::Scalar(ScalarType::F32 | ScalarType::F64)
        )
    }

    fn is_numeric(&self) -> bool {
        self.is_int() || self.is_float()
    }

    fn is_bool(&self) -> bool {
        matches!(self, Ty::Scalar(ScalarType::Bool))
    }

    fn describe(&self) -> String {
        match self {
            Ty::AnyInt => "entero".to_string(),
            Ty::AnyFloat => "flotante".to_string(),
            Ty::Scalar(s) => s.as_str().to_string(),
            Ty::Struct(n) => format!("struct {}", n),
            Ty::Graph { directed, weight } => {
                let base = if *directed { "DiGraph" } else { "Graph" };
                match weight {
                    Some(w) => format!("{}<{}>", base, w.as_str()),
                    None => base.to_string(),
                }
            }
            Ty::Prop { elem, graph } => format!("prop<{}>({})", elem.as_str(), graph),
            Ty::VSet { graph } => format!("vset({})", graph),
            Ty::Buf { elem } => format!("buf<{}>", describe_value_type(elem)),
            Ty::Arr { elem } => format!("arr<{}>", describe_value_type(elem)),
            Ty::Mat { elem } => format!("mat<{}>", elem.as_str()),
            Ty::Heap { key, val, is_max } => {
                let kw = if *is_max { "max_heap" } else { "heap" };
                format!("{}<{}, {}>", kw, key.as_str(), describe_value_type(val))
            }
            Ty::Void => "void".to_string(),
        }
    }
}

fn describe_value_type(v: &ValueType) -> String {
    match v {
        ValueType::Scalar(s) => s.as_str().to_string(),
        ValueType::Struct(n) => n.clone(),
    }
}

#[derive(Debug, Clone)]
struct FnSig {
    params: Vec<(Ty, bool)>,
    ret: Ty,
}

struct TypeChecker {
    structs: HashMap<String, StructDecl>,
    fns: HashMap<String, FnSig>,
    scopes: Vec<HashMap<String, (Ty, bool)>>,
    current_ret: Ty,
    loop_depth: usize,
    in_edge_map_with_dst: bool,
}

pub fn check_program(program: &Program) -> Result<(), TypeError> {
    let mut tc = TypeChecker {
        structs: HashMap::new(),
        fns: HashMap::new(),
        scopes: Vec::new(),
        current_ret: Ty::Void,
        loop_depth: 0,
        in_edge_map_with_dst: false,
    };

    // 1. Registrar todos los structs
    for item in &program.items {
        if let TopItem::Struct(s) = item {
            if tc.structs.contains_key(&s.name) {
                return Err(TypeError {
                    message: format!("struct '{}' declarado más de una vez", s.name),
                    span: s.span,
                });
            }
            if s.fields.is_empty() {
                return Err(TypeError {
                    message: format!("struct '{}' debe tener al menos un campo", s.name),
                    span: s.span,
                });
            }
            let mut seen_fields = HashSet::new();
            for f in &s.fields {
                if !seen_fields.insert(f.name.clone()) {
                    return Err(TypeError {
                        message: format!(
                            "campo duplicado '{}' en struct '{}'",
                            f.name, s.name
                        ),
                        span: f.span,
                    });
                }
            }
            tc.structs.insert(s.name.clone(), s.clone());
        }
    }

    // 2. Validar tipos de campos de struct y detectar ciclos (POD no recursivo)
    let struct_names: Vec<String> = tc.structs.keys().cloned().collect();
    for sname in &struct_names {
        let s = tc.structs[sname].clone();
        for f in &s.fields {
            tc.validate_value_type(&f.ty, f.span)?;
        }
        let mut visiting = HashSet::new();
        tc.check_struct_acyclic(sname, &mut visiting, s.span)?;
    }

    // 3. Registrar firmas de funciones `fn`
    for item in &program.items {
        if let TopItem::Fn(f) = item {
            if tc.fns.contains_key(&f.name) {
                return Err(TypeError {
                    message: format!("función '{}' declarada más de una vez", f.name),
                    span: f.span,
                });
            }
            for p in &f.params {
                tc.validate_type_expr(&p.ty, p.span)?;
            }
            tc.validate_type_expr(&f.ret_ty, f.span)?;
            let sig = FnSig {
                params: f
                    .params
                    .iter()
                    .map(|p| (Ty::from_type_expr(&p.ty), p.is_mut))
                    .collect(),
                ret: Ty::from_type_expr(&f.ret_ty),
            };
            tc.fns.insert(f.name.clone(), sig);
        }
    }

    // 4. Verificar cuerpos de `fn` y `algo`
    for item in &program.items {
        match item {
            TopItem::Fn(f) => tc.check_fn(f)?,
            TopItem::Algo(a) => tc.check_algo(a)?,
            TopItem::Struct(_) | TopItem::Schedule(_) => {}
        }
    }

    Ok(())
}

impl TypeChecker {
    fn check_struct_acyclic(
        &self,
        name: &str,
        visiting: &mut HashSet<String>,
        span: Span,
    ) -> Result<(), TypeError> {
        if !visiting.insert(name.to_string()) {
            return Err(TypeError {
                message: format!(
                    "struct '{}' es recursivo; Graft solo soporta structs POD de tamaño fijo",
                    name
                ),
                span,
            });
        }
        if let Some(decl) = self.structs.get(name) {
            for f in &decl.fields {
                if let ValueType::Struct(sub) = &f.ty {
                    self.check_struct_acyclic(sub, visiting, f.span)?;
                }
            }
        }
        visiting.remove(name);
        Ok(())
    }

    fn validate_value_type(&self, ty: &ValueType, span: Span) -> Result<(), TypeError> {
        if let ValueType::Struct(name) = ty {
            if !self.structs.contains_key(name) {
                return Err(TypeError {
                    message: format!("tipo struct desconocido '{}'", name),
                    span,
                });
            }
        }
        Ok(())
    }

    fn validate_type_expr(&self, ty: &TypeExpr, span: Span) -> Result<(), TypeError> {
        match ty {
            TypeExpr::Struct(name) => {
                if !self.structs.contains_key(name) {
                    return Err(TypeError {
                        message: format!("tipo struct desconocido '{}'", name),
                        span,
                    });
                }
            }
            TypeExpr::Arr { elem } | TypeExpr::Buf { elem } => {
                self.validate_value_type(elem, span)?;
            }
            TypeExpr::Heap { val, .. } => {
                self.validate_value_type(val, span)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn define(&mut self, name: String, ty: Ty, is_mut: bool) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, (ty, is_mut));
        }
    }

    fn lookup(&self, name: &str) -> Option<&(Ty, bool)> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn check_fn(&mut self, f: &FnDecl) -> Result<(), TypeError> {
        self.current_ret = Ty::from_type_expr(&f.ret_ty);
        self.loop_depth = 0;
        self.in_edge_map_with_dst = false;
        self.push_scope();
        for p in &f.params {
            self.define(p.name.clone(), Ty::from_type_expr(&p.ty), p.is_mut);
        }
        self.check_block(&f.body)?;
        self.pop_scope();
        Ok(())
    }

    fn check_algo(&mut self, a: &AlgoDecl) -> Result<(), TypeError> {
        for p in &a.params {
            self.validate_type_expr(&p.ty, p.span)?;
        }
        self.validate_type_expr(&a.ret_ty, a.span)?;
        self.current_ret = Ty::from_type_expr(&a.ret_ty);
        self.loop_depth = 0;
        self.in_edge_map_with_dst = false;
        self.push_scope();
        for p in &a.params {
            self.define(p.name.clone(), Ty::from_type_expr(&p.ty), true);
        }
        self.check_block(&a.body)?;
        self.pop_scope();
        Ok(())
    }

    fn check_block(&mut self, block: &Block) -> Result<(), TypeError> {
        self.push_scope();
        for stmt in &block.stmts {
            self.check_stmt(stmt)?;
        }
        self.pop_scope();
        Ok(())
    }

    fn is_assignable(expected: &Ty, actual: &Ty) -> bool {
        if expected == actual {
            return true;
        }
        match (expected, actual) {
            (e, Ty::AnyInt) if e.is_int() => true,
            (e, Ty::AnyFloat) if e.is_float() => true,
            // En Graft/C++17 se permite promoción implícita entre enteros y entre flotantes
            // (ej. `i32` <-> `i64`/`u32`/`Vertex` en bucles e índices, `f32` <-> `f64`).
            (e, a) if e.is_int() && a.is_int() => true,
            (e, a) if e.is_float() && a.is_float() => true,
            (Ty::Prop { elem: e1, .. }, Ty::Prop { elem: e2, .. }) => e1 == e2,
            (Ty::VSet { .. }, Ty::VSet { .. }) => true,
            _ => false,
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> Result<(), TypeError> {
        match &stmt.kind {
            StmtKind::VarDecl { name, ty, init } => {
                self.validate_value_type(ty, stmt.span)?;
                let expected = Ty::from_value(ty);
                let got = self.check_expr(init)?;
                if !Self::is_assignable(&expected, &got) {
                    return Err(TypeError {
                        message: format!(
                            "no se puede inicializar '{}' de tipo {} con expresión de tipo {}",
                            name,
                            expected.describe(),
                            got.describe()
                        ),
                        span: init.span,
                    });
                }
                self.define(name.clone(), expected, true);
            }
            StmtKind::PropDecl {
                name,
                elem,
                graph,
                init,
            } => {
                match self.lookup(graph) {
                    Some((Ty::Graph { .. }, _)) => {}
                    _ => {
                        return Err(TypeError {
                            message: format!("grafo desconocido '{}' en prop '{}'", graph, name),
                            span: stmt.span,
                        });
                    }
                }
                let expected = Ty::Scalar(*elem);
                let got = self.check_expr(init)?;
                if !Self::is_assignable(&expected, &got) {
                    return Err(TypeError {
                        message: format!(
                            "valor inicial de prop '{}' tiene tipo {}, esperado {}",
                            name,
                            got.describe(),
                            expected.describe()
                        ),
                        span: init.span,
                    });
                }
                self.define(
                    name.clone(),
                    Ty::Prop {
                        elem: *elem,
                        graph: graph.clone(),
                    },
                    true,
                );
            }
            StmtKind::VSetDecl { name, graph, init } => {
                match self.lookup(graph) {
                    Some((Ty::Graph { .. }, _)) => {}
                    _ => {
                        return Err(TypeError {
                            message: format!("grafo desconocido '{}' en vset '{}'", graph, name),
                            span: stmt.span,
                        });
                    }
                }
                if let VSetInit::List(elems) = init {
                    for e in elems {
                        let t = self.check_expr(e)?;
                        if !t.is_int() {
                            return Err(TypeError {
                                message: format!(
                                    "elemento de vset '{}' debe ser vértice/entero, pero es {}",
                                    name,
                                    t.describe()
                                ),
                                span: e.span,
                            });
                        }
                    }
                }
                self.define(
                    name.clone(),
                    Ty::VSet {
                        graph: graph.clone(),
                    },
                    true,
                );
            }
            StmtKind::BufDecl {
                name,
                elem,
                capacity,
            } => {
                self.validate_value_type(elem, stmt.span)?;
                let cap_ty = self.check_expr(capacity)?;
                if !cap_ty.is_int() {
                    return Err(TypeError {
                        message: format!(
                            "capacidad de buf '{}' debe ser entera, pero es {}",
                            name,
                            cap_ty.describe()
                        ),
                        span: capacity.span,
                    });
                }
                self.define(name.clone(), Ty::Buf { elem: elem.clone() }, true);
            }
            StmtKind::ArrDecl {
                name,
                elem,
                len,
                init,
            } => {
                self.validate_value_type(elem, stmt.span)?;
                let len_ty = self.check_expr(len)?;
                if !len_ty.is_int() {
                    return Err(TypeError {
                        message: format!(
                            "longitud de arr '{}' debe ser entera, pero es {}",
                            name,
                            len_ty.describe()
                        ),
                        span: len.span,
                    });
                }
                if let Some(ie) = init {
                    let expected = Ty::from_value(elem);
                    let got = self.check_expr(ie)?;
                    if !Self::is_assignable(&expected, &got) {
                        return Err(TypeError {
                            message: format!(
                                "valor inicial de arr '{}' tiene tipo {}, esperado {}",
                                name,
                                got.describe(),
                                expected.describe()
                            ),
                            span: ie.span,
                        });
                    }
                }
                self.define(name.clone(), Ty::Arr { elem: elem.clone() }, true);
            }
            StmtKind::MatDecl {
                name,
                elem,
                rows,
                cols,
                init,
            } => {
                let rt = self.check_expr(rows)?;
                let ct = self.check_expr(cols)?;
                if !rt.is_int() || !ct.is_int() {
                    return Err(TypeError {
                        message: format!(
                            "dimensiones de mat '{}' deben ser enteras (recibido {}, {})",
                            name,
                            rt.describe(),
                            ct.describe()
                        ),
                        span: stmt.span,
                    });
                }
                if let Some(ie) = init {
                    let expected = Ty::Scalar(*elem);
                    let got = self.check_expr(ie)?;
                    if !Self::is_assignable(&expected, &got) {
                        return Err(TypeError {
                            message: format!(
                                "valor inicial de mat '{}' tiene tipo {}, esperado {}",
                                name,
                                got.describe(),
                                expected.describe()
                            ),
                            span: ie.span,
                        });
                    }
                }
                self.define(name.clone(), Ty::Mat { elem: *elem }, true);
            }
            StmtKind::HeapDecl {
                name,
                key_ty,
                val_ty,
                is_max,
                capacity,
            } => {
                if !Ty::Scalar(*key_ty).is_numeric() {
                    return Err(TypeError {
                        message: format!(
                            "clave de heap '{}' debe ser numérica, pero es {}",
                            name,
                            key_ty.as_str()
                        ),
                        span: stmt.span,
                    });
                }
                self.validate_value_type(val_ty, stmt.span)?;
                let cap_ty = self.check_expr(capacity)?;
                if !cap_ty.is_int() {
                    return Err(TypeError {
                        message: format!(
                            "capacidad de heap '{}' debe ser entera, pero es {}",
                            name,
                            cap_ty.describe()
                        ),
                        span: capacity.span,
                    });
                }
                self.define(
                    name.clone(),
                    Ty::Heap {
                        key: *key_ty,
                        val: val_ty.clone(),
                        is_max: *is_max,
                    },
                    true,
                );
            }
            StmtKind::Assign { target, op, value } => {
                let lhs_ty = self.check_expr(target)?;
                let rhs_ty = self.check_expr(value)?;
                match op {
                    AssignOp::Assign => {
                        if !Self::is_assignable(&lhs_ty, &rhs_ty) {
                            return Err(TypeError {
                                message: format!(
                                    "asignación incompatible: no se puede asignar {} a {}",
                                    rhs_ty.describe(),
                                    lhs_ty.describe()
                                ),
                                span: stmt.span,
                            });
                        }
                    }
                    AssignOp::AddEq
                    | AssignOp::SubEq
                    | AssignOp::MulEq
                    | AssignOp::MinEq
                    | AssignOp::MaxEq => {
                        if !lhs_ty.is_numeric() || !Self::is_assignable(&lhs_ty, &rhs_ty) {
                            return Err(TypeError {
                                message: format!(
                                    "operador compuesto requiere tipos numéricos compatibles (lhs: {}, rhs: {})",
                                    lhs_ty.describe(),
                                    rhs_ty.describe()
                                ),
                                span: stmt.span,
                            });
                        }
                    }
                    AssignOp::BitOrEq | AssignOp::BitAndEq => {
                        if !lhs_ty.is_int() || !rhs_ty.is_int() {
                            return Err(TypeError {
                                message: format!(
                                    "operador bit a bit requiere operandos enteros (lhs: {}, rhs: {})",
                                    lhs_ty.describe(),
                                    rhs_ty.describe()
                                ),
                                span: stmt.span,
                            });
                        }
                    }
                }
            }
            StmtKind::Expr(e) => {
                let _ = self.check_expr(e)?;
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let ct = self.check_expr(cond)?;
                if !ct.is_bool() {
                    return Err(TypeError {
                        message: format!(
                            "condición de `if` debe ser `bool`, pero es {}",
                            ct.describe()
                        ),
                        span: cond.span,
                    });
                }
                self.check_block(then_block)?;
                if let Some(eb) = else_branch {
                    match eb {
                        ElseBranch::ElseBlock(b) => self.check_block(b)?,
                        ElseBranch::ElseIf(elif) => self.check_stmt(elif)?,
                    }
                }
            }
            StmtKind::While { cond, body } => {
                let ct = self.check_expr(cond)?;
                if !ct.is_bool() {
                    return Err(TypeError {
                        message: format!(
                            "condición de `while` debe ser `bool`, pero es {}",
                            ct.describe()
                        ),
                        span: cond.span,
                    });
                }
                self.loop_depth += 1;
                let res = self.check_block(body);
                self.loop_depth -= 1;
                res?;
            }
            StmtKind::For {
                var, source, body, ..
            } => {
                let var_ty = match source {
                    ForSource::Range { start, end } => {
                        let st = self.check_expr(start)?;
                        let et = self.check_expr(end)?;
                        if !st.is_int() || !et.is_int() {
                            return Err(TypeError {
                                message: format!(
                                    "rango de `for` requiere extremos enteros ({}, {})",
                                    st.describe(),
                                    et.describe()
                                ),
                                span: stmt.span,
                            });
                        }
                        Ty::Scalar(ScalarType::I32)
                    }
                    ForSource::Iter(expr) => {
                        if let ExprKind::Call { callee, args } = &expr.kind {
                            if callee == "neighbors" && args.len() == 2 {
                                let gty = self.check_expr(&args[0])?;
                                let uty = self.check_expr(&args[1])?;
                                if !matches!(gty, Ty::Graph { .. }) {
                                    return Err(TypeError {
                                        message: format!(
                                            "primer argumento de `neighbors` debe ser grafo, pero es {}",
                                            gty.describe()
                                        ),
                                        span: args[0].span,
                                    });
                                }
                                if !uty.is_int() {
                                    return Err(TypeError {
                                        message: format!(
                                            "segundo argumento de `neighbors` debe ser vértice/entero, pero es {}",
                                            uty.describe()
                                        ),
                                        span: args[1].span,
                                    });
                                }
                                Ty::Scalar(ScalarType::Vertex)
                            } else {
                                let _ = self.check_expr(expr)?;
                                Ty::Scalar(ScalarType::Vertex)
                            }
                        } else {
                            let _ = self.check_expr(expr)?;
                            Ty::Scalar(ScalarType::Vertex)
                        }
                    }
                };
                self.push_scope();
                self.define(var.clone(), var_ty, false);
                self.loop_depth += 1;
                let res = self.check_block(body);
                self.loop_depth -= 1;
                self.pop_scope();
                res?;
            }
            StmtKind::ArgMin {
                var,
                start,
                end,
                mask_arr,
                val_arr,
                out_idx,
                out_val,
                ..
            } => {
                let st = self.check_expr(start)?;
                let et = self.check_expr(end)?;
                if !st.is_int() || !et.is_int() {
                    return Err(TypeError {
                        message: "rango de `argmin` debe ser entero".to_string(),
                        span: stmt.span,
                    });
                }
                if let Some(m) = mask_arr {
                    if self.lookup(m).is_none() {
                        return Err(TypeError {
                            message: format!("array máscara desconocido '{}' en `argmin`", m),
                            span: stmt.span,
                        });
                    }
                }
                if self.lookup(val_arr).is_none() {
                    return Err(TypeError {
                        message: format!("array de valores desconocido '{}' en `argmin`", val_arr),
                        span: stmt.span,
                    });
                }
                if self.lookup(out_idx).is_none() || self.lookup(out_val).is_none() {
                    return Err(TypeError {
                        message: format!(
                            "variables de salida desconocidas '({}, {})' en `argmin`",
                            out_idx, out_val
                        ),
                        span: stmt.span,
                    });
                }
                let _ = var;
            }
            StmtKind::RelaxMin {
                var,
                start,
                end,
                mask_arr,
                key_arr,
                val_expr,
                tag_arr,
                tag_expr,
                ..
            } => {
                let st = self.check_expr(start)?;
                let et = self.check_expr(end)?;
                if !st.is_int() || !et.is_int() {
                    return Err(TypeError {
                        message: "rango de `relax_min` debe ser entero".to_string(),
                        span: stmt.span,
                    });
                }
                if let Some(m) = mask_arr {
                    if self.lookup(m).is_none() {
                        return Err(TypeError {
                            message: format!("array máscara desconocido '{}' en `relax_min`", m),
                            span: stmt.span,
                        });
                    }
                }
                if self.lookup(key_arr).is_none() {
                    return Err(TypeError {
                        message: format!("array key desconocido '{}' en `relax_min`", key_arr),
                        span: stmt.span,
                    });
                }
                if let Some(ta) = tag_arr {
                    if self.lookup(ta).is_none() {
                        return Err(TypeError {
                            message: format!("array tag desconocido '{}' en `relax_min`", ta),
                            span: stmt.span,
                        });
                    }
                }
                self.push_scope();
                self.define(var.clone(), Ty::Scalar(ScalarType::I32), false);
                let _ = self.check_expr(val_expr)?;
                if let Some(te) = tag_expr {
                    let _ = self.check_expr(te)?;
                }
                self.pop_scope();
            }
            StmtKind::DomainOp { op, .. } => match op {
                DomainOp::VertexMap(vm) => {
                    if !matches!(self.lookup(&vm.graph), Some((Ty::Graph { .. }, _))) {
                        return Err(TypeError {
                            message: format!("grafo desconocido '{}' en `vertex_map`", vm.graph),
                            span: stmt.span,
                        });
                    }
                    if let Some(sub) = &vm.subset {
                        if !matches!(self.lookup(sub), Some((Ty::VSet { .. }, _))) {
                            return Err(TypeError {
                                message: format!("vset desconocido '{}' en `vertex_map`", sub),
                                span: stmt.span,
                            });
                        }
                    }
                    self.push_scope();
                    self.define(vm.vertex_var.clone(), Ty::Scalar(ScalarType::Vertex), false);
                    let res = self.check_block(&vm.body);
                    self.pop_scope();
                    res?;
                }
                DomainOp::EdgeMap(em) => {
                    let weight_ty = match self.lookup(&em.graph) {
                        Some((Ty::Graph { weight, .. }, _)) => *weight,
                        _ => {
                            return Err(TypeError {
                                message: format!("grafo desconocido '{}' en `edge_map`", em.graph),
                                span: stmt.span,
                            });
                        }
                    };
                    if let Some(s) = &em.src_set {
                        if !matches!(self.lookup(s), Some((Ty::VSet { .. }, _))) {
                            return Err(TypeError {
                                message: format!("vset src desconocido '{}' en `edge_map`", s),
                                span: stmt.span,
                            });
                        }
                    }
                    if let Some(d) = &em.dst_set {
                        if !matches!(self.lookup(d), Some((Ty::VSet { .. }, _))) {
                            return Err(TypeError {
                                message: format!("vset dst desconocido '{}' en `edge_map`", d),
                                span: stmt.span,
                            });
                        }
                    }
                    if let Some(cond) = &em.cond {
                        self.push_scope();
                        self.define(cond.dst_var.clone(), Ty::Scalar(ScalarType::Vertex), false);
                        let ct = self.check_expr(&cond.expr)?;
                        self.pop_scope();
                        if !ct.is_bool() {
                            return Err(TypeError {
                                message: format!(
                                    "cláusula `cond` de `edge_map` debe ser `bool`, pero es {}",
                                    ct.describe()
                                ),
                                span: cond.expr.span,
                            });
                        }
                    }
                    self.push_scope();
                    self.define(em.src_var.clone(), Ty::Scalar(ScalarType::Vertex), false);
                    self.define(em.dst_var.clone(), Ty::Scalar(ScalarType::Vertex), false);
                    if let Some(wvar) = &em.weight_var {
                        let wt = weight_ty.ok_or_else(|| TypeError {
                            message: format!(
                                "edge_map usa peso '{}' pero el grafo '{}' no es ponderado",
                                wvar, em.graph
                            ),
                            span: stmt.span,
                        })?;
                        self.define(wvar.clone(), Ty::Scalar(wt), false);
                    }
                    let prev_emit = self.in_edge_map_with_dst;
                    self.in_edge_map_with_dst = em.dst_set.is_some();
                    let res = self.check_block(&em.body);
                    self.in_edge_map_with_dst = prev_emit;
                    self.pop_scope();
                    res?;
                }
            },
            StmtKind::Break | StmtKind::Continue => {
                if self.loop_depth == 0 {
                    return Err(TypeError {
                        message: "`break`/`continue` fuera de un bucle".to_string(),
                        span: stmt.span,
                    });
                }
            }
            StmtKind::Return(opt) => match (&self.current_ret, opt) {
                (Ty::Void, Some(e)) => {
                    return Err(TypeError {
                        message: "función `void` no puede devolver un valor".to_string(),
                        span: e.span,
                    });
                }
                (Ty::Void, None) => {}
                (expected, None) => {
                    return Err(TypeError {
                        message: format!(
                            "se esperaba un valor de retorno de tipo {}",
                            expected.describe()
                        ),
                        span: stmt.span,
                    });
                }
                (expected, Some(e)) => {
                    let expected = expected.clone();
                    let got = self.check_expr(e)?;
                    if !Self::is_assignable(&expected, &got) {
                        return Err(TypeError {
                            message: format!(
                                "tipo de retorno incompatible: se esperaba {}, pero se encontró {}",
                                expected.describe(),
                                got.describe()
                            ),
                            span: e.span,
                        });
                    }
                }
            },
        }
        Ok(())
    }

    fn check_expr(&self, expr: &Expr) -> Result<Ty, TypeError> {
        match &expr.kind {
            ExprKind::Int(_) => Ok(Ty::AnyInt),
            ExprKind::Float(_) => Ok(Ty::AnyFloat),
            ExprKind::Bool(_) => Ok(Ty::Scalar(ScalarType::Bool)),
            ExprKind::Ident(name) => {
                let Some((ty, _)) = self.lookup(name) else {
                    return Err(TypeError {
                        message: format!("identificador no declarado '{}'", name),
                        span: expr.span,
                    });
                };
                Ok(ty.clone())
            }
            ExprKind::Unary { op, expr: inner } => {
                let it = self.check_expr(inner)?;
                match op {
                    UnaryOp::Neg => {
                        if !it.is_numeric() {
                            return Err(TypeError {
                                message: format!(
                                    "operador unario '-' requiere tipo numérico, pero recibió {}",
                                    it.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(it)
                    }
                    UnaryOp::Not => {
                        if !it.is_bool() {
                            return Err(TypeError {
                                message: format!(
                                    "operador lógico '!' requiere `bool`, pero recibió {}",
                                    it.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(Ty::Scalar(ScalarType::Bool))
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lt = self.check_expr(lhs)?;
                let rt = self.check_expr(rhs)?;
                match op {
                    BinOp::And | BinOp::Or => {
                        if !lt.is_bool() || !rt.is_bool() {
                            return Err(TypeError {
                                message: format!(
                                    "operador lógico requiere operandos `bool` ({}, {})",
                                    lt.describe(),
                                    rt.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(Ty::Scalar(ScalarType::Bool))
                    }
                    BinOp::Eq | BinOp::Ne => {
                        let compat = (lt.is_bool() && rt.is_bool())
                            || (lt.is_numeric() && rt.is_numeric());
                        if !compat {
                            return Err(TypeError {
                                message: format!(
                                    "no se pueden comparar tipos incompatibles {} y {}",
                                    lt.describe(),
                                    rt.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(Ty::Scalar(ScalarType::Bool))
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if !lt.is_numeric() || !rt.is_numeric() {
                            return Err(TypeError {
                                message: format!(
                                    "comparación relacional requiere tipos numéricos ({}, {})",
                                    lt.describe(),
                                    rt.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(Ty::Scalar(ScalarType::Bool))
                    }
                    BinOp::Rem => {
                        if !lt.is_int() || !rt.is_int() {
                            return Err(TypeError {
                                message: format!(
                                    "operador '%' requiere operandos enteros ({}, {})",
                                    lt.describe(),
                                    rt.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(promote_numeric(&lt, &rt))
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        if !lt.is_numeric() || !rt.is_numeric() {
                            return Err(TypeError {
                                message: format!(
                                    "operador aritmético requiere operandos numéricos ({}, {})",
                                    lt.describe(),
                                    rt.describe()
                                ),
                                span: expr.span,
                            });
                        }
                        Ok(promote_numeric(&lt, &rt))
                    }
                }
            }
            ExprKind::Index { base, index } => {
                let bt = self.check_expr(base)?;
                let it = self.check_expr(index)?;
                if !it.is_int() {
                    return Err(TypeError {
                        message: format!(
                            "índice debe ser entero, pero es {}",
                            it.describe()
                        ),
                        span: index.span,
                    });
                }
                match bt {
                    Ty::Arr { elem } | Ty::Buf { elem } => Ok(Ty::from_value(&elem)),
                    Ty::Prop { elem, .. } => Ok(Ty::Scalar(elem)),
                    other => Err(TypeError {
                        message: format!(
                            "no se puede indexar con `[i]` un valor de tipo {}",
                            other.describe()
                        ),
                        span: expr.span,
                    }),
                }
            }
            ExprKind::Index2D { base, row, col } => {
                let bt = self.check_expr(base)?;
                let rt = self.check_expr(row)?;
                let ct = self.check_expr(col)?;
                if !rt.is_int() || !ct.is_int() {
                    return Err(TypeError {
                        message: format!(
                            "índices de matriz deben ser enteros ({}, {})",
                            rt.describe(),
                            ct.describe()
                        ),
                        span: expr.span,
                    });
                }
                match bt {
                    Ty::Mat { elem } => Ok(Ty::Scalar(elem)),
                    other => Err(TypeError {
                        message: format!(
                            "indexación 2D `[r, c]` solo aplica a `mat<T>`, pero se encontró {}",
                            other.describe()
                        ),
                        span: expr.span,
                    }),
                }
            }
            ExprKind::Field { base, field } => {
                let bt = self.check_expr(base)?;
                let Ty::Struct(sname) = bt else {
                    return Err(TypeError {
                        message: format!(
                            "acceso a campo '.{}' sobre tipo no-struct ({})",
                            field,
                            bt.describe()
                        ),
                        span: expr.span,
                    });
                };
                let decl = self.structs.get(&sname).ok_or_else(|| TypeError {
                    message: format!("struct desconocido '{}'", sname),
                    span: expr.span,
                })?;
                let f = decl
                    .fields
                    .iter()
                    .find(|f| f.name == *field)
                    .ok_or_else(|| TypeError {
                        message: format!("struct '{}' no tiene el campo '{}'", sname, field),
                        span: expr.span,
                    })?;
                Ok(Ty::from_value(&f.ty))
            }
            ExprKind::StructLit { name, fields } => {
                let decl = self.structs.get(name).ok_or_else(|| TypeError {
                    message: format!("struct desconocido '{}' en literal", name),
                    span: expr.span,
                })?;
                let mut seen = HashSet::new();
                for (fname, fval) in fields {
                    if !seen.insert(fname.as_str()) {
                        return Err(TypeError {
                            message: format!(
                                "campo duplicado '{}' en literal de struct '{}'",
                                fname, name
                            ),
                            span: fval.span,
                        });
                    }
                    let df = decl
                        .fields
                        .iter()
                        .find(|f| f.name == *fname)
                        .ok_or_else(|| TypeError {
                            message: format!("struct '{}' no tiene el campo '{}'", name, fname),
                            span: fval.span,
                        })?;
                    let expected = Ty::from_value(&df.ty);
                    let got = self.check_expr(fval)?;
                    if !Self::is_assignable(&expected, &got) {
                        return Err(TypeError {
                            message: format!(
                                "campo '{}.{}' espera {}, pero recibió {}",
                                name,
                                fname,
                                expected.describe(),
                                got.describe()
                            ),
                            span: fval.span,
                        });
                    }
                }
                for df in &decl.fields {
                    if !seen.contains(df.name.as_str()) {
                        return Err(TypeError {
                            message: format!(
                                "falta inicializar el campo '{}' en literal de struct '{}'",
                                df.name, name
                            ),
                            span: expr.span,
                        });
                    }
                }
                Ok(Ty::Struct(name.clone()))
            }
            ExprKind::Cast { ty, expr: inner } => {
                let it = self.check_expr(inner)?;
                if !it.is_numeric() && !it.is_bool() {
                    return Err(TypeError {
                        message: format!(
                            "no se puede convertir {} a {}",
                            it.describe(),
                            ty.as_str()
                        ),
                        span: expr.span,
                    });
                }
                Ok(Ty::Scalar(*ty))
            }
            ExprKind::Call { callee, args } => self.check_call(callee, args, expr.span),
        }
    }

    fn check_call(&self, callee: &str, args: &[Expr], span: Span) -> Result<Ty, TypeError> {
        let mut arg_tys = Vec::with_capacity(args.len());
        for a in args {
            arg_tys.push(self.check_expr(a)?);
        }

        match callee {
            "empty" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                match &arg_tys[0] {
                    Ty::VSet { .. } | Ty::Heap { .. } | Ty::Buf { .. } => {
                        Ok(Ty::Scalar(ScalarType::Bool))
                    }
                    other => Err(TypeError {
                        message: format!("`empty()` espera vset/heap/buf, recibió {}", other.describe()),
                        span,
                    }),
                }
            }
            "size" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                match &arg_tys[0] {
                    Ty::VSet { .. } | Ty::Heap { .. } | Ty::Buf { .. } => {
                        Ok(Ty::Scalar(ScalarType::U32))
                    }
                    other => Err(TypeError {
                        message: format!("`size()` espera vset/heap/buf, recibió {}", other.describe()),
                        span,
                    }),
                }
            }
            "clear" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                match &arg_tys[0] {
                    Ty::VSet { .. } | Ty::Heap { .. } | Ty::Buf { .. } => Ok(Ty::Void),
                    other => Err(TypeError {
                        message: format!("`clear()` espera vset/heap/buf, recibió {}", other.describe()),
                        span,
                    }),
                }
            }
            "push" => {
                if arg_tys.len() == 3 {
                    let Ty::Heap { key, val, .. } = &arg_tys[0] else {
                        return Err(TypeError {
                            message: format!(
                                "`push(h, k, v)` espera un heap como primer argumento, recibió {}",
                                arg_tys[0].describe()
                            ),
                            span,
                        });
                    };
                    if !Self::is_assignable(&Ty::Scalar(*key), &arg_tys[1]) {
                        return Err(TypeError {
                            message: format!(
                                "clave de `push` incompatible: esperaba {}, recibió {}",
                                key.as_str(),
                                arg_tys[1].describe()
                            ),
                            span: args[1].span,
                        });
                    }
                    let expected_v = Ty::from_value(val);
                    if !Self::is_assignable(&expected_v, &arg_tys[2]) {
                        return Err(TypeError {
                            message: format!(
                                "valor de `push` incompatible: esperaba {}, recibió {}",
                                expected_v.describe(),
                                arg_tys[2].describe()
                            ),
                            span: args[2].span,
                        });
                    }
                    Ok(Ty::Void)
                } else if arg_tys.len() == 2 {
                    match &arg_tys[0] {
                        Ty::Buf { elem } => {
                            let expected = Ty::from_value(elem);
                            if !Self::is_assignable(&expected, &arg_tys[1]) {
                                return Err(TypeError {
                                    message: format!(
                                        "`push(buf, x)` esperaba {}, recibió {}",
                                        expected.describe(),
                                        arg_tys[1].describe()
                                    ),
                                    span: args[1].span,
                                });
                            }
                            Ok(Ty::Void)
                        }
                        Ty::Heap { key, val, .. } => {
                            if !Self::is_assignable(&Ty::Scalar(*key), &arg_tys[1])
                                || !Self::is_assignable(&Ty::from_value(val), &arg_tys[1])
                            {
                                return Err(TypeError {
                                    message: format!(
                                        "`push(heap, x)` incompatible con heap<{}, {}>",
                                        key.as_str(),
                                        describe_value_type(val)
                                    ),
                                    span: args[1].span,
                                });
                            }
                            Ok(Ty::Void)
                        }
                        other => Err(TypeError {
                            message: format!(
                                "`push` espera buf o heap, recibió {}",
                                other.describe()
                            ),
                            span,
                        }),
                    }
                } else {
                    Err(TypeError {
                        message: format!(
                            "`push` espera 2 argumentos (buf/heap) o 3 (heap key+val), recibió {}",
                            arg_tys.len()
                        ),
                        span,
                    })
                }
            }
            "pop" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                match &arg_tys[0] {
                    Ty::Heap { .. } => Ok(Ty::Void),
                    other => Err(TypeError {
                        message: format!("`pop()` espera un heap, recibió {}", other.describe()),
                        span,
                    }),
                }
            }
            "top_key" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                match &arg_tys[0] {
                    Ty::Heap { key, .. } => Ok(Ty::Scalar(*key)),
                    other => Err(TypeError {
                        message: format!("`top_key()` espera un heap, recibió {}", other.describe()),
                        span,
                    }),
                }
            }
            "top_val" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                match &arg_tys[0] {
                    Ty::Heap { val, .. } => Ok(Ty::from_value(val)),
                    other => Err(TypeError {
                        message: format!("`top_val()` espera un heap, recibió {}", other.describe()),
                        span,
                    }),
                }
            }
            "emit" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                if !self.in_edge_map_with_dst {
                    return Err(TypeError {
                        message: "`emit()` solo puede usarse dentro de un `edge_map` con `dst:`"
                            .to_string(),
                        span,
                    });
                }
                if !arg_tys[0].is_int() {
                    return Err(TypeError {
                        message: format!(
                            "`emit()` espera un vértice/entero, recibió {}",
                            arg_tys[0].describe()
                        ),
                        span: args[0].span,
                    });
                }
                Ok(Ty::Void)
            }
            "swap" => {
                check_arity(callee, 2, arg_tys.len(), span)?;
                if !Self::is_assignable(&arg_tys[0], &arg_tys[1]) {
                    return Err(TypeError {
                        message: format!(
                            "`swap()` requiere dos operandos compatibles ({}, {})",
                            arg_tys[0].describe(),
                            arg_tys[1].describe()
                        ),
                        span,
                    });
                }
                Ok(Ty::Void)
            }
            "fill" => {
                check_arity(callee, 3, arg_tys.len(), span)?;
                if !arg_tys[1].is_int() {
                    return Err(TypeError {
                        message: format!(
                            "longitud en `fill()` debe ser entera, recibió {}",
                            arg_tys[1].describe()
                        ),
                        span: args[1].span,
                    });
                }
                match &arg_tys[0] {
                    Ty::Arr { elem } | Ty::Buf { elem } => {
                        let exp = Ty::from_value(elem);
                        if !Self::is_assignable(&exp, &arg_tys[2]) {
                            return Err(TypeError {
                                message: format!(
                                    "valor en `fill()` es {}, esperado {}",
                                    arg_tys[2].describe(),
                                    exp.describe()
                                ),
                                span: args[2].span,
                            });
                        }
                        Ok(Ty::Void)
                    }
                    Ty::Prop { elem, .. } => {
                        let exp = Ty::Scalar(*elem);
                        if !Self::is_assignable(&exp, &arg_tys[2]) {
                            return Err(TypeError {
                                message: format!(
                                    "valor en `fill()` es {}, esperado {}",
                                    arg_tys[2].describe(),
                                    exp.describe()
                                ),
                                span: args[2].span,
                            });
                        }
                        Ok(Ty::Void)
                    }
                    other => Err(TypeError {
                        message: format!(
                            "`fill()` espera arr/buf/prop, recibió {}",
                            other.describe()
                        ),
                        span: args[0].span,
                    }),
                }
            }
            "topk_i32" => {
                check_arity(callee, 6, arg_tys.len(), span)?;
                Ok(Ty::Void)
            }
            "num_vertices" | "num_edges" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                if !matches!(arg_tys[0], Ty::Graph { .. }) {
                    return Err(TypeError {
                        message: format!(
                            "`{}()` espera un grafo, recibió {}",
                            callee,
                            arg_tys[0].describe()
                        ),
                        span,
                    });
                }
                Ok(Ty::Scalar(ScalarType::U32))
            }
            "degree" | "out_degree" | "in_degree" => {
                check_arity(callee, 2, arg_tys.len(), span)?;
                if !matches!(arg_tys[0], Ty::Graph { .. }) || !arg_tys[1].is_int() {
                    return Err(TypeError {
                        message: format!(
                            "`{}()` espera (Graph, Vertex), recibió ({}, {})",
                            callee,
                            arg_tys[0].describe(),
                            arg_tys[1].describe()
                        ),
                        span,
                    });
                }
                Ok(Ty::Scalar(ScalarType::U32))
            }
            "intersect_count" => {
                check_arity(callee, 3, arg_tys.len(), span)?;
                if !matches!(arg_tys[0], Ty::Graph { .. })
                    || !arg_tys[1].is_int()
                    || !arg_tys[2].is_int()
                {
                    return Err(TypeError {
                        message: format!(
                            "`intersect_count()` espera (Graph, Vertex, Vertex), recibió ({}, {}, {})",
                            arg_tys[0].describe(),
                            arg_tys[1].describe(),
                            arg_tys[2].describe()
                        ),
                        span,
                    });
                }
                Ok(Ty::Scalar(ScalarType::U32))
            }
            "abs" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                if !arg_tys[0].is_numeric() {
                    return Err(TypeError {
                        message: format!("`abs()` espera valor numérico, recibió {}", arg_tys[0].describe()),
                        span,
                    });
                }
                Ok(arg_tys[0].clone())
            }
            "sqrt" => {
                check_arity(callee, 1, arg_tys.len(), span)?;
                if !arg_tys[0].is_numeric() {
                    return Err(TypeError {
                        message: format!("`sqrt()` espera valor numérico, recibió {}", arg_tys[0].describe()),
                        span,
                    });
                }
                Ok(Ty::Scalar(ScalarType::F64))
            }
            "min" | "max" => {
                check_arity(callee, 2, arg_tys.len(), span)?;
                if !arg_tys[0].is_numeric() || !arg_tys[1].is_numeric() {
                    return Err(TypeError {
                        message: format!(
                            "`{}()` espera dos valores numéricos, recibió ({}, {})",
                            callee,
                            arg_tys[0].describe(),
                            arg_tys[1].describe()
                        ),
                        span,
                    });
                }
                Ok(promote_numeric(&arg_tys[0], &arg_tys[1]))
            }
            other => {
                let sig = self.fns.get(other).ok_or_else(|| TypeError {
                    message: format!("función o primitiva desconocida '{}'", other),
                    span,
                })?;
                check_arity(other, sig.params.len(), arg_tys.len(), span)?;
                for (idx, ((expected_ty, _is_mut), got_ty)) in
                    sig.params.iter().zip(arg_tys.iter()).enumerate()
                {
                    if !Self::is_assignable(expected_ty, got_ty) {
                        return Err(TypeError {
                            message: format!(
                                "argumento {} de '{}': esperaba {}, pero recibió {}",
                                idx + 1,
                                other,
                                expected_ty.describe(),
                                got_ty.describe()
                            ),
                            span: args[idx].span,
                        });
                    }
                }
                Ok(sig.ret.clone())
            }
        }
    }
}

fn check_arity(name: &str, expected: usize, got: usize, span: Span) -> Result<(), TypeError> {
    if expected != got {
        Err(TypeError {
            message: format!(
                "'{}' espera {} argumento(s), pero recibió {}",
                name, expected, got
            ),
            span,
        })
    } else {
        Ok(())
    }
}

fn promote_numeric(a: &Ty, b: &Ty) -> Ty {
    if a == b {
        return a.clone();
    }
    if matches!(a, Ty::Scalar(ScalarType::F64)) || matches!(b, Ty::Scalar(ScalarType::F64)) {
        return Ty::Scalar(ScalarType::F64);
    }
    if matches!(a, Ty::Scalar(ScalarType::F32)) || matches!(b, Ty::Scalar(ScalarType::F32)) {
        return Ty::Scalar(ScalarType::F32);
    }
    if a.is_float() || b.is_float() {
        return Ty::AnyFloat;
    }
    if matches!(a, Ty::Scalar(ScalarType::U64)) || matches!(b, Ty::Scalar(ScalarType::U64)) {
        return Ty::Scalar(ScalarType::U64);
    }
    if matches!(a, Ty::Scalar(ScalarType::I64)) || matches!(b, Ty::Scalar(ScalarType::I64)) {
        return Ty::Scalar(ScalarType::I64);
    }
    if matches!(a, Ty::Scalar(ScalarType::U32 | ScalarType::Vertex))
        || matches!(b, Ty::Scalar(ScalarType::U32 | ScalarType::Vertex))
    {
        return Ty::Scalar(ScalarType::U32);
    }
    if matches!(a, Ty::Scalar(ScalarType::I32)) || matches!(b, Ty::Scalar(ScalarType::I32)) {
        return Ty::Scalar(ScalarType::I32);
    }
    if matches!(a, Ty::Scalar(ScalarType::U8)) || matches!(b, Ty::Scalar(ScalarType::U8)) {
        return Ty::Scalar(ScalarType::U8);
    }
    Ty::AnyInt
}
