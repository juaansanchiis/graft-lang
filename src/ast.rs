use crate::span::Span;

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<TopItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TopItem {
    Struct(StructDecl),
    Fn(FnDecl),
    Algo(AlgoDecl),
    Schedule(ScheduleDecl),
}

#[derive(Debug, Clone, PartialEq)]
pub struct StructField {
    pub name: String,
    pub ty: ValueType,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StructDecl {
    pub name: String,
    pub fields: Vec<StructField>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub is_mut: bool,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlgoDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarType {
    U8,
    I32,
    I64,
    U32,
    U64,
    F32,
    F64,
    Bool,
    Vertex,
}

impl ScalarType {
    pub fn as_str(&self) -> &'static str {
        match self {
            ScalarType::U8 => "u8",
            ScalarType::I32 => "i32",
            ScalarType::I64 => "i64",
            ScalarType::U32 => "u32",
            ScalarType::U64 => "u64",
            ScalarType::F32 => "f32",
            ScalarType::F64 => "f64",
            ScalarType::Bool => "bool",
            ScalarType::Vertex => "Vertex",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueType {
    Scalar(ScalarType),
    Struct(String),
}

impl ValueType {
    pub fn as_scalar(&self) -> Option<ScalarType> {
        match self {
            ValueType::Scalar(s) => Some(*s),
            ValueType::Struct(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeExpr {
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

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StmtKind {
    VarDecl {
        name: String,
        ty: ValueType,
        init: Expr,
    },
    PropDecl {
        name: String,
        elem: ScalarType,
        graph: String,
        init: Expr,
    },
    VSetDecl {
        name: String,
        graph: String,
        init: VSetInit,
    },
    BufDecl {
        name: String,
        elem: ValueType,
        capacity: Expr,
    },
    ArrDecl {
        name: String,
        elem: ValueType,
        len: Expr,
        init: Option<Expr>,
    },
    MatDecl {
        name: String,
        elem: ScalarType,
        rows: Expr,
        cols: Expr,
        init: Option<Expr>,
    },
    HeapDecl {
        name: String,
        key_ty: ScalarType,
        val_ty: ValueType,
        is_max: bool,
        capacity: Expr,
    },
    Assign {
        target: Expr,
        op: AssignOp,
        value: Expr,
    },
    Expr(Expr),
    If {
        cond: Expr,
        then_block: Block,
        else_branch: Option<ElseBranch>,
    },
    While {
        cond: Expr,
        body: Block,
    },
    For {
        label: Option<String>,
        simd: bool,
        var: String,
        source: ForSource,
        body: Block,
    },
    ArgMin {
        var: String,
        start: Expr,
        end: Expr,
        mask_arr: Option<String>,
        mask_eq: Option<i64>,
        val_arr: String,
        out_idx: String,
        out_val: String,
    },
    RelaxMin {
        var: String,
        start: Expr,
        end: Expr,
        mask_arr: Option<String>,
        mask_eq: Option<i64>,
        key_arr: String,
        val_expr: Expr,
        tag_arr: Option<String>,
        tag_expr: Option<Expr>,
    },
    DomainOp {
        label: Option<String>,
        op: DomainOp,
    },
    Break,
    Continue,
    Return(Option<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum VSetInit {
    List(Vec<Expr>),
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,   // =
    AddEq,    // +=
    SubEq,    // -=
    MulEq,    // *=
    MinEq,    // min=
    MaxEq,    // max=
    BitOrEq,  // |=
    BitAndEq, // &=
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElseBranch {
    ElseIf(Box<Stmt>),
    ElseBlock(Block),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ForSource {
    Range { start: Expr, end: Expr },
    Iter(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub enum DomainOp {
    VertexMap(VertexMapOp),
    EdgeMap(EdgeMapOp),
}

#[derive(Debug, Clone, PartialEq)]
pub struct VertexMapOp {
    pub graph: String,
    pub subset: Option<String>,
    pub vertex_var: String,
    pub body: Block,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeBodyKind {
    Update,
    Reduce,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EdgeCond {
    pub dst_var: String,
    pub expr: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EdgeMapOp {
    pub graph: String,
    pub src_set: Option<String>,
    pub dst_set: Option<String>,
    pub cond: Option<EdgeCond>,
    pub body_kind: EdgeBodyKind,
    pub src_var: String,
    pub dst_var: String,
    pub weight_var: Option<String>,
    pub body: Block,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Ident(String),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Index2D {
        base: Box<Expr>,
        row: Box<Expr>,
        col: Box<Expr>,
    },
    Field {
        base: Box<Expr>,
        field: String,
    },
    StructLit {
        name: String,
        fields: Vec<(String, Expr)>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
    Cast {
        ty: ScalarType,
        expr: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

// ============================================================================
// AST de Schedule
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleDecl {
    pub name: String,
    pub target_algo: String,
    pub directives: Vec<SchedDirective>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SchedDirective {
    Layout {
        graph: String,
        value: SchedValue,
        span: Span,
    },
    FrontierRep {
        vset: String,
        value: SchedValue,
        span: Span,
    },
    OnStage {
        stage: String,
        options: Vec<SchedOption>,
        span: Span,
    },
    Fuse {
        first_stage: String,
        second_stage: String,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SchedOption {
    pub key: String,
    pub value: SchedValue,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SchedValue {
    Ident(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Call {
        name: String,
        args: Vec<(String, SchedValue)>,
    },
}
