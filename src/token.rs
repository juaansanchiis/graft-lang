use crate::span::Span;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Palabras clave reservadas
    Struct,
    Fn,
    Algo,
    Schedule,
    For,
    SimdFor,
    In,
    Var,
    Prop,
    VSet,
    Buf,
    Arr,
    Mat,
    Heap,
    MaxHeap,
    Mut,
    If,
    Else,
    While,
    Break,
    Continue,
    Return,
    True,
    False,
    VertexMap,
    EdgeMap,
    ArgMin,
    RelaxMin,

    // Tipos reservados
    TyU8,
    TyI32,
    TyI64,
    TyU32,
    TyU64,
    TyF32,
    TyF64,
    TyBool,
    TyVertex,
    TyGraph,
    TyDiGraph,

    // Identificadores y literales
    Ident(String),
    IntLit(i64),
    FloatLit(f64),

    // Operadores y puntuación
    LParen,    // (
    RParen,    // )
    LBrace,    // {
    RBrace,    // }
    LBracket,  // [
    RBracket,  // ]
    Comma,     // ,
    Colon,     // :
    Semi,      // ;
    At,        // @
    Arrow,     // ->
    Dot,       // .
    DotDot,    // ..

    // Asignación y reducciones
    Eq,        // =
    PlusEq,    // +=
    MinusEq,   // -=
    StarEq,    // *=
    MinEq,     // min=
    MaxEq,     // max=
    BitOrEq,   // |=
    BitAndEq,  // &=

    // Aritméticos / lógicos / comparadores
    Plus,      // +
    Minus,     // -
    Star,      // *
    Slash,     // /
    Percent,   // %
    Bang,      // !
    EqEq,      // ==
    BangEq,    // !=
    Lt,        // <
    LtEq,      // <=
    Gt,        // >
    GtEq,      // >=
    AndAnd,    // &&
    OrOr,      // ||

    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    pub fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use TokenKind::*;
        match self {
            Struct => write!(f, "'struct'"),
            Fn => write!(f, "'fn'"),
            Algo => write!(f, "'algo'"),
            Schedule => write!(f, "'schedule'"),
            For => write!(f, "'for'"),
            SimdFor => write!(f, "'simd_for'"),
            In => write!(f, "'in'"),
            Var => write!(f, "'var'"),
            Prop => write!(f, "'prop'"),
            VSet => write!(f, "'vset'"),
            Buf => write!(f, "'buf'"),
            Arr => write!(f, "'arr'"),
            Mat => write!(f, "'mat'"),
            Heap => write!(f, "'heap'"),
            MaxHeap => write!(f, "'max_heap'"),
            Mut => write!(f, "'mut'"),
            If => write!(f, "'if'"),
            Else => write!(f, "'else'"),
            While => write!(f, "'while'"),
            Break => write!(f, "'break'"),
            Continue => write!(f, "'continue'"),
            Return => write!(f, "'return'"),
            True => write!(f, "'true'"),
            False => write!(f, "'false'"),
            VertexMap => write!(f, "'vertex_map'"),
            EdgeMap => write!(f, "'edge_map'"),
            ArgMin => write!(f, "'argmin'"),
            RelaxMin => write!(f, "'relax_min'"),
            TyU8 => write!(f, "'u8'"),
            TyI32 => write!(f, "'i32'"),
            TyI64 => write!(f, "'i64'"),
            TyU32 => write!(f, "'u32'"),
            TyU64 => write!(f, "'u64'"),
            TyF32 => write!(f, "'f32'"),
            TyF64 => write!(f, "'f64'"),
            TyBool => write!(f, "'bool'"),
            TyVertex => write!(f, "'Vertex'"),
            TyGraph => write!(f, "'Graph'"),
            TyDiGraph => write!(f, "'DiGraph'"),
            Ident(s) => write!(f, "identificador `{}`", s),
            IntLit(n) => write!(f, "entero `{}`", n),
            FloatLit(x) => write!(f, "flotante `{}`", x),
            LParen => write!(f, "'('"),
            RParen => write!(f, "')'"),
            LBrace => write!(f, "'{{'"),
            RBrace => write!(f, "'}}'"),
            LBracket => write!(f, "'['"),
            RBracket => write!(f, "']'"),
            Comma => write!(f, "','"),
            Colon => write!(f, "':'"),
            Semi => write!(f, "';'"),
            At => write!(f, "'@'"),
            Arrow => write!(f, "'->'"),
            Dot => write!(f, "'.'"),
            DotDot => write!(f, "'..'"),
            Eq => write!(f, "'='"),
            PlusEq => write!(f, "'+='"),
            MinusEq => write!(f, "'-='"),
            StarEq => write!(f, "'*='"),
            MinEq => write!(f, "'min='"),
            MaxEq => write!(f, "'max='"),
            BitOrEq => write!(f, "'|='"),
            BitAndEq => write!(f, "'&='"),
            Plus => write!(f, "'+'"),
            Minus => write!(f, "'-'"),
            Star => write!(f, "'*'"),
            Slash => write!(f, "'/'"),
            Percent => write!(f, "'%'"),
            Bang => write!(f, "'!'"),
            EqEq => write!(f, "'=='"),
            BangEq => write!(f, "'!='"),
            Lt => write!(f, "'<'"),
            LtEq => write!(f, "'<='"),
            Gt => write!(f, "'>'"),
            GtEq => write!(f, "'>='"),
            AndAnd => write!(f, "'&&'"),
            OrOr => write!(f, "'||'"),
            Eof => write!(f, "fin de archivo"),
        }
    }
}
