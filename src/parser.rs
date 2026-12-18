use crate::ast::*;
use crate::lexer::{LexError, Lexer};
use crate::span::Span;
use crate::token::{Token, TokenKind};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error de sintaxis en {}: {}", self.span, self.message)
    }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
    fn from(e: LexError) -> Self {
        ParseError {
            message: e.message,
            span: e.span,
        }
    }
}

pub fn parse_source(input: &str) -> Result<Program, ParseError> {
    let tokens = Lexer::new(input).tokenize()?;
    let mut parser = Parser::new(tokens);
    parser.parse_program()
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("stream debe contener Eof"))
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn peek_at_kind(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokenKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        self.peek_kind() == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<Token, ParseError> {
        if self.check(kind) {
            Ok(self.advance())
        } else {
            let found = self.peek();
            Err(ParseError {
                message: format!("se esperaba {}, pero se encontró {}", kind, found.kind),
                span: found.span,
            })
        }
    }

    fn expect_ident(&mut self, ctx: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(name) = tok.kind {
            self.advance();
            Ok((name, tok.span))
        } else {
            Err(ParseError {
                message: format!("se esperaba identificador ({}), pero se encontró {}", ctx, tok.kind),
                span: tok.span,
            })
        }
    }

    fn check_contextual(&self, kw: &str) -> bool {
        matches!(self.peek_kind(), TokenKind::Ident(s) if s == kw)
    }

    fn expect_contextual(&mut self, kw: &str) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        if matches!(&tok.kind, TokenKind::Ident(s) if s == kw) {
            self.advance();
            Ok(tok.span)
        } else {
            Err(ParseError {
                message: format!("se esperaba palabra clave contextual '{}', pero se encontró {}", kw, tok.kind),
                span: tok.span,
            })
        }
    }

    // ------------------------------------------------------------------------
    // Nivel superior
    // ------------------------------------------------------------------------

    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut items = Vec::new();
        while !self.check(&TokenKind::Eof) {
            let item = match self.peek_kind() {
                TokenKind::Struct => TopItem::Struct(self.parse_struct_decl()?),
                TokenKind::Fn => TopItem::Fn(self.parse_fn_decl()?),
                TokenKind::Algo => TopItem::Algo(self.parse_algo_decl()?),
                TokenKind::Schedule => TopItem::Schedule(self.parse_schedule_decl()?),
                other => {
                    return Err(ParseError {
                        message: format!(
                            "se esperaba 'struct', 'fn', 'algo' o 'schedule' a nivel superior, pero se encontró {}",
                            other
                        ),
                        span: self.peek().span,
                    });
                }
            };
            items.push(item);
        }
        Ok(Program { items })
    }

    fn parse_struct_decl(&mut self) -> Result<StructDecl, ParseError> {
        let start = self.expect(&TokenKind::Struct)?.span;
        let (name, _) = self.expect_ident("nombre de struct")?;
        self.expect(&TokenKind::LBrace)?;
        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (fname, fstart) = self.expect_ident("nombre de campo de struct")?;
            self.expect(&TokenKind::Colon)?;
            let ty = self.parse_value_type()?;
            let fend = self.tokens[self.pos.saturating_sub(1)].span;
            fields.push(StructField {
                name: fname,
                ty,
                span: fstart.merge(fend),
            });
            if !self.eat(&TokenKind::Comma) && !self.eat(&TokenKind::Semi) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span;
        Ok(StructDecl {
            name,
            fields,
            span: start.merge(end),
        })
    }

    fn parse_fn_decl(&mut self) -> Result<FnDecl, ParseError> {
        let start = self.expect(&TokenKind::Fn)?.span;
        let (name, _) = self.expect_ident("nombre de función")?;
        self.expect(&TokenKind::LParen)?;
        let params = self.parse_param_list()?;
        self.expect(&TokenKind::RParen)?;
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            self.parse_type_expr()?
        } else {
            TypeExpr::Void
        };
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(FnDecl {
            name,
            params,
            ret_ty,
            body,
            span,
        })
    }

    fn parse_algo_decl(&mut self) -> Result<AlgoDecl, ParseError> {
        let start = self.expect(&TokenKind::Algo)?.span;
        let (name, _) = self.expect_ident("nombre de algoritmo")?;
        self.expect(&TokenKind::LParen)?;
        let params = self.parse_param_list()?;
        self.expect(&TokenKind::RParen)?;
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            self.parse_type_expr()?
        } else {
            TypeExpr::Void
        };
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(AlgoDecl {
            name,
            params,
            ret_ty,
            body,
            span,
        })
    }

    fn parse_param_list(&mut self) -> Result<Vec<Param>, ParseError> {
        let mut params = Vec::new();
        if self.check(&TokenKind::RParen) {
            return Ok(params);
        }
        loop {
            let (name, p_start) = self.expect_ident("nombre de parámetro")?;
            self.expect(&TokenKind::Colon)?;
            let is_mut = self.eat(&TokenKind::Mut);
            let ty = self.parse_type_expr()?;
            let p_end = self.tokens[self.pos.saturating_sub(1)].span;
            params.push(Param {
                name,
                is_mut,
                ty,
                span: p_start.merge(p_end),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            if self.check(&TokenKind::RParen) {
                break;
            }
        }
        Ok(params)
    }

    // ------------------------------------------------------------------------
    // Tipos
    // ------------------------------------------------------------------------

    fn parse_scalar_type(&mut self) -> Result<ScalarType, ParseError> {
        let tok = self.peek().clone();
        let st = match tok.kind {
            TokenKind::TyU8 => ScalarType::U8,
            TokenKind::TyI32 => ScalarType::I32,
            TokenKind::TyI64 => ScalarType::I64,
            TokenKind::TyU32 => ScalarType::U32,
            TokenKind::TyU64 => ScalarType::U64,
            TokenKind::TyF32 => ScalarType::F32,
            TokenKind::TyF64 => ScalarType::F64,
            TokenKind::TyBool => ScalarType::Bool,
            TokenKind::TyVertex => ScalarType::Vertex,
            _ => {
                return Err(ParseError {
                    message: format!("se esperaba un tipo escalar, pero se encontró {}", tok.kind),
                    span: tok.span,
                });
            }
        };
        self.advance();
        Ok(st)
    }

    fn try_peek_scalar_type(&self) -> Option<ScalarType> {
        match self.peek_kind() {
            TokenKind::TyU8 => Some(ScalarType::U8),
            TokenKind::TyI32 => Some(ScalarType::I32),
            TokenKind::TyI64 => Some(ScalarType::I64),
            TokenKind::TyU32 => Some(ScalarType::U32),
            TokenKind::TyU64 => Some(ScalarType::U64),
            TokenKind::TyF32 => Some(ScalarType::F32),
            TokenKind::TyF64 => Some(ScalarType::F64),
            TokenKind::TyBool => Some(ScalarType::Bool),
            TokenKind::TyVertex => Some(ScalarType::Vertex),
            _ => None,
        }
    }

    fn parse_value_type(&mut self) -> Result<ValueType, ParseError> {
        if let Some(st) = self.try_peek_scalar_type() {
            self.advance();
            return Ok(ValueType::Scalar(st));
        }
        let tok = self.peek().clone();
        if let TokenKind::Ident(name) = tok.kind {
            self.advance();
            Ok(ValueType::Struct(name))
        } else {
            Err(ParseError {
                message: format!(
                    "se esperaba un tipo escalar o nombre de struct, pero se encontró {}",
                    tok.kind
                ),
                span: tok.span,
            })
        }
    }

    fn parse_type_expr(&mut self) -> Result<TypeExpr, ParseError> {
        if let Some(st) = self.try_peek_scalar_type() {
            self.advance();
            return Ok(TypeExpr::Scalar(st));
        }

        match self.peek_kind() {
            TokenKind::TyGraph | TokenKind::TyDiGraph => {
                let directed = matches!(self.advance().kind, TokenKind::TyDiGraph);
                let weight = if self.eat(&TokenKind::Lt) {
                    let w = self.parse_scalar_type()?;
                    self.expect(&TokenKind::Gt)?;
                    Some(w)
                } else {
                    None
                };
                Ok(TypeExpr::Graph { directed, weight })
            }
            TokenKind::Prop => {
                self.advance();
                self.expect(&TokenKind::Lt)?;
                let elem = self.parse_scalar_type()?;
                self.expect(&TokenKind::Gt)?;
                self.expect(&TokenKind::LParen)?;
                let (graph, _) = self.expect_ident("grafo de propiedad")?;
                self.expect(&TokenKind::RParen)?;
                Ok(TypeExpr::Prop { elem, graph })
            }
            TokenKind::VSet => {
                self.advance();
                self.expect(&TokenKind::LParen)?;
                let (graph, _) = self.expect_ident("grafo de vset")?;
                self.expect(&TokenKind::RParen)?;
                Ok(TypeExpr::VSet { graph })
            }
            TokenKind::Buf => {
                self.advance();
                self.expect(&TokenKind::Lt)?;
                let elem = self.parse_value_type()?;
                self.expect(&TokenKind::Gt)?;
                Ok(TypeExpr::Buf { elem })
            }
            TokenKind::Arr => {
                self.advance();
                self.expect(&TokenKind::Lt)?;
                let elem = self.parse_value_type()?;
                self.expect(&TokenKind::Gt)?;
                Ok(TypeExpr::Arr { elem })
            }
            TokenKind::Mat => {
                self.advance();
                self.expect(&TokenKind::Lt)?;
                let elem = self.parse_scalar_type()?;
                self.expect(&TokenKind::Gt)?;
                Ok(TypeExpr::Mat { elem })
            }
            TokenKind::Heap | TokenKind::MaxHeap => {
                let is_max = matches!(self.advance().kind, TokenKind::MaxHeap);
                self.expect(&TokenKind::Lt)?;
                let key = self.parse_scalar_type()?;
                let val = if self.eat(&TokenKind::Comma) {
                    self.parse_value_type()?
                } else {
                    ValueType::Scalar(key)
                };
                self.expect(&TokenKind::Gt)?;
                Ok(TypeExpr::Heap { key, val, is_max })
            }
            TokenKind::Ident(name) => {
                let name = name.clone();
                self.advance();
                Ok(TypeExpr::Struct(name))
            }
            other => Err(ParseError {
                message: format!("se esperaba un tipo, pero se encontró {}", other),
                span: self.peek().span,
            }),
        }
    }

    // ------------------------------------------------------------------------
    // Bloques y sentencias
    // ------------------------------------------------------------------------

    fn parse_block(&mut self) -> Result<Block, ParseError> {
        let start = self.expect(&TokenKind::LBrace)?.span;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        let end = self.expect(&TokenKind::RBrace)?.span;
        Ok(Block {
            stmts,
            span: start.merge(end),
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        match self.peek_kind() {
            TokenKind::Var => self.parse_var_decl(),
            TokenKind::Prop => self.parse_prop_decl(),
            TokenKind::VSet => self.parse_vset_decl(),
            TokenKind::Buf => self.parse_buf_decl(),
            TokenKind::Arr => self.parse_arr_decl(),
            TokenKind::Mat => self.parse_mat_decl(),
            TokenKind::Heap | TokenKind::MaxHeap => self.parse_heap_decl(),
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::For => self.parse_for_stmt(None, false),
            TokenKind::SimdFor => self.parse_for_stmt(None, true),
            TokenKind::ArgMin => self.parse_argmin_stmt(),
            TokenKind::RelaxMin => self.parse_relax_min_stmt(),
            TokenKind::At => self.parse_labeled_domain_op(),
            TokenKind::VertexMap | TokenKind::EdgeMap => self.parse_domain_op_stmt(None, self.peek().span),
            TokenKind::Break => {
                let start = self.advance().span;
                let end = self.expect(&TokenKind::Semi)?.span;
                Ok(Stmt {
                    kind: StmtKind::Break,
                    span: start.merge(end),
                })
            }
            TokenKind::Continue => {
                let start = self.advance().span;
                let end = self.expect(&TokenKind::Semi)?.span;
                Ok(Stmt {
                    kind: StmtKind::Continue,
                    span: start.merge(end),
                })
            }
            TokenKind::Return => self.parse_return_stmt(),
            _ => self.parse_assign_or_expr_stmt(),
        }
    }

    fn parse_arr_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Arr)?.span;
        self.expect(&TokenKind::Lt)?;
        let elem = self.parse_value_type()?;
        self.expect(&TokenKind::Gt)?;
        let (name, _) = self.expect_ident("nombre de array")?;
        self.expect(&TokenKind::LParen)?;
        let len = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let init = if self.eat(&TokenKind::Eq) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::ArrDecl {
                name,
                elem,
                len,
                init,
            },
            span: start.merge(end),
        })
    }

    fn parse_heap_decl(&mut self) -> Result<Stmt, ParseError> {
        let tok = self.advance();
        let is_max = matches!(tok.kind, TokenKind::MaxHeap);
        let start = tok.span;
        self.expect(&TokenKind::Lt)?;
        let key_ty = self.parse_scalar_type()?;
        let val_ty = if self.eat(&TokenKind::Comma) {
            self.parse_value_type()?
        } else {
            ValueType::Scalar(key_ty)
        };
        self.expect(&TokenKind::Gt)?;
        let (name, _) = self.expect_ident("nombre de heap")?;
        self.expect(&TokenKind::LParen)?;
        let capacity = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::HeapDecl {
                name,
                key_ty,
                val_ty,
                is_max,
                capacity,
            },
            span: start.merge(end),
        })
    }

    fn parse_mat_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Mat)?.span;
        self.expect(&TokenKind::Lt)?;
        let elem = self.parse_scalar_type()?;
        self.expect(&TokenKind::Gt)?;
        let (name, _) = self.expect_ident("nombre de matriz")?;
        self.expect(&TokenKind::LParen)?;
        let rows = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let cols = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let init = if self.eat(&TokenKind::Eq) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::MatDecl {
                name,
                elem,
                rows,
                cols,
                init,
            },
            span: start.merge(end),
        })
    }

    fn parse_argmin_stmt(&mut self) -> Result<Stmt, ParseError> {
        // argmin (j in start..end [where mask[j] == 0]) -> (best_idx, best_val) { val_arr[j] }
        let start_sp = self.expect(&TokenKind::ArgMin)?.span;
        self.expect(&TokenKind::LParen)?;
        let (var, _) = self.expect_ident("variable de argmin")?;
        self.expect(&TokenKind::In)?;
        let start = self.parse_expr()?;
        self.expect(&TokenKind::DotDot)?;
        let end = self.parse_expr()?;
        let (mask_arr, mask_eq) = if self.check_contextual("where") {
            self.advance();
            let (ma, _) = self.expect_ident("array máscara")?;
            self.expect(&TokenKind::LBracket)?;
            let _ = self.expect_ident("índice de máscara")?;
            self.expect(&TokenKind::RBracket)?;
            self.expect(&TokenKind::EqEq)?;
            let tok = self.advance();
            let val = match tok.kind {
                TokenKind::IntLit(v) => v,
                _ => {
                    return Err(ParseError {
                        message: "se esperaba literal entero en `where mask[i] == N`".to_string(),
                        span: tok.span,
                    })
                }
            };
            (Some(ma), Some(val))
        } else {
            (None, None)
        };
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Arrow)?;
        self.expect(&TokenKind::LParen)?;
        let (out_idx, _) = self.expect_ident("variable destino índice en argmin")?;
        self.expect(&TokenKind::Comma)?;
        let (out_val, _) = self.expect_ident("variable destino valor en argmin")?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        let (val_arr, _) = self.expect_ident("array de valores en argmin")?;
        self.expect(&TokenKind::LBracket)?;
        let _ = self.expect_ident("índice en argmin")?;
        self.expect(&TokenKind::RBracket)?;
        let end_sp = self.expect(&TokenKind::RBrace)?.span;
        Ok(Stmt {
            kind: StmtKind::ArgMin {
                var,
                start,
                end,
                mask_arr,
                mask_eq,
                val_arr,
                out_idx,
                out_val,
            },
            span: start_sp.merge(end_sp),
        })
    }

    fn parse_relax_min_stmt(&mut self) -> Result<Stmt, ParseError> {
        // relax_min (v in start..end [where mask[v] == 0]) key[v] min= val_expr [, tag[v] = tag_expr];
        let start_sp = self.expect(&TokenKind::RelaxMin)?.span;
        self.expect(&TokenKind::LParen)?;
        let (var, _) = self.expect_ident("variable de relax_min")?;
        self.expect(&TokenKind::In)?;
        let start = self.parse_expr()?;
        self.expect(&TokenKind::DotDot)?;
        let end = self.parse_expr()?;
        let (mask_arr, mask_eq) = if self.check_contextual("where") {
            self.advance();
            let (ma, _) = self.expect_ident("array máscara")?;
            self.expect(&TokenKind::LBracket)?;
            let _ = self.expect_ident("índice máscara")?;
            self.expect(&TokenKind::RBracket)?;
            self.expect(&TokenKind::EqEq)?;
            let tok = self.advance();
            let val = match tok.kind {
                TokenKind::IntLit(v) => v,
                _ => {
                    return Err(ParseError {
                        message: "se esperaba literal entero en `where mask[i] == N`".to_string(),
                        span: tok.span,
                    })
                }
            };
            (Some(ma), Some(val))
        } else {
            (None, None)
        };
        self.expect(&TokenKind::RParen)?;
        let (key_arr, _) = self.expect_ident("array key en relax_min")?;
        self.expect(&TokenKind::LBracket)?;
        let _ = self.expect_ident("índice key en relax_min")?;
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::MinEq)?;
        let val_expr = self.parse_expr()?;
        let (tag_arr, tag_expr) = if self.eat(&TokenKind::Comma) {
            let (ta, _) = self.expect_ident("array tag en relax_min")?;
            self.expect(&TokenKind::LBracket)?;
            let _ = self.expect_ident("índice tag en relax_min")?;
            self.expect(&TokenKind::RBracket)?;
            self.expect(&TokenKind::Eq)?;
            let te = self.parse_expr()?;
            (Some(ta), Some(te))
        } else {
            (None, None)
        };
        let end_sp = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::RelaxMin {
                var,
                start,
                end,
                mask_arr,
                mask_eq,
                key_arr,
                val_expr,
                tag_arr,
                tag_expr,
            },
            span: start_sp.merge(end_sp),
        })
    }

    fn parse_var_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Var)?.span;
        let (name, _) = self.expect_ident("nombre de variable")?;
        self.expect(&TokenKind::Colon)?;
        let ty = self.parse_value_type()?;
        self.expect(&TokenKind::Eq)?;
        let init = self.parse_expr()?;
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::VarDecl { name, ty, init },
            span: start.merge(end),
        })
    }

    fn parse_prop_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Prop)?.span;
        self.expect(&TokenKind::Lt)?;
        let elem = self.parse_scalar_type()?;
        self.expect(&TokenKind::Gt)?;
        let (name, _) = self.expect_ident("nombre de propiedad")?;
        self.expect(&TokenKind::LParen)?;
        let (graph, _) = self.expect_ident("grafo de propiedad")?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Eq)?;
        let init = self.parse_expr()?;
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::PropDecl {
                name,
                elem,
                graph,
                init,
            },
            span: start.merge(end),
        })
    }

    fn parse_vset_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::VSet)?.span;
        let (name, _) = self.expect_ident("nombre de vset")?;
        self.expect(&TokenKind::LParen)?;
        let (graph, _) = self.expect_ident("grafo de vset")?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Eq)?;
        let init = if self.check_contextual("all") {
            self.advance();
            VSetInit::All
        } else {
            self.expect(&TokenKind::LBrace)?;
            let mut elems = Vec::new();
            if !self.check(&TokenKind::RBrace) {
                loop {
                    elems.push(self.parse_expr()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    if self.check(&TokenKind::RBrace) {
                        break;
                    }
                }
            }
            self.expect(&TokenKind::RBrace)?;
            VSetInit::List(elems)
        };
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::VSetDecl { name, graph, init },
            span: start.merge(end),
        })
    }

    fn parse_buf_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Buf)?.span;
        self.expect(&TokenKind::Lt)?;
        let elem = self.parse_value_type()?;
        self.expect(&TokenKind::Gt)?;
        let (name, _) = self.expect_ident("nombre de buffer")?;
        self.expect(&TokenKind::LParen)?;
        let capacity = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::BufDecl {
                name,
                elem,
                capacity,
            },
            span: start.merge(end),
        })
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::If)?.span;
        let cond = self.parse_expr()?;
        let then_block = self.parse_block()?;
        let mut end = then_block.span;
        let else_branch = if self.eat(&TokenKind::Else) {
            if self.check(&TokenKind::If) {
                let else_if = self.parse_if_stmt()?;
                end = else_if.span;
                Some(ElseBranch::ElseIf(Box::new(else_if)))
            } else {
                let else_blk = self.parse_block()?;
                end = else_blk.span;
                Some(ElseBranch::ElseBlock(else_blk))
            }
        } else {
            None
        };
        Ok(Stmt {
            kind: StmtKind::If {
                cond,
                then_block,
                else_branch,
            },
            span: start.merge(end),
        })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::While)?.span;
        let cond = self.parse_expr()?;
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt {
            kind: StmtKind::While { cond, body },
            span,
        })
    }

    fn parse_for_stmt(&mut self, label: Option<String>, simd: bool) -> Result<Stmt, ParseError> {
        let start = if simd {
            self.expect(&TokenKind::SimdFor)?.span
        } else {
            self.expect(&TokenKind::For)?.span
        };
        let (var, _) = self.expect_ident("variable de bucle for")?;
        self.expect(&TokenKind::In)?;
        let first = self.parse_expr()?;
        let source = if self.eat(&TokenKind::DotDot) {
            let end_expr = self.parse_expr()?;
            ForSource::Range {
                start: first,
                end: end_expr,
            }
        } else {
            ForSource::Iter(first)
        };
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt {
            kind: StmtKind::For {
                label,
                simd,
                var,
                source,
                body,
            },
            span,
        })
    }

    fn parse_labeled_domain_op(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::At)?.span;
        let (label, _) = self.expect_ident("etiqueta de etapa")?;
        self.expect(&TokenKind::Colon)?;
        match self.peek_kind() {
            TokenKind::For => self.parse_for_stmt(Some(label), false),
            TokenKind::SimdFor => self.parse_for_stmt(Some(label), true),
            _ => self.parse_domain_op_stmt(Some(label), start),
        }
    }

    fn parse_domain_op_stmt(&mut self, label: Option<String>, start: Span) -> Result<Stmt, ParseError> {
        match self.peek_kind() {
            TokenKind::VertexMap => {
                let (vm, end) = self.parse_vertex_map()?;
                Ok(Stmt {
                    kind: StmtKind::DomainOp {
                        label,
                        op: DomainOp::VertexMap(vm),
                    },
                    span: start.merge(end),
                })
            }
            TokenKind::EdgeMap => {
                let (em, end) = self.parse_edge_map()?;
                Ok(Stmt {
                    kind: StmtKind::DomainOp {
                        label,
                        op: DomainOp::EdgeMap(em),
                    },
                    span: start.merge(end),
                })
            }
            other => Err(ParseError {
                message: format!(
                    "una etiqueta '@stage:' debe preceder a 'vertex_map' o 'edge_map', pero se encontró {}",
                    other
                ),
                span: self.peek().span,
            }),
        }
    }

    fn parse_vertex_map(&mut self) -> Result<(VertexMapOp, Span), ParseError> {
        self.expect(&TokenKind::VertexMap)?;
        self.expect(&TokenKind::LParen)?;
        let (graph, _) = self.expect_ident("grafo en vertex_map")?;
        let subset = if self.eat(&TokenKind::Comma) {
            self.expect_contextual("on")?;
            self.expect(&TokenKind::Colon)?;
            let (s, _) = self.expect_ident("vset en vertex_map")?;
            Some(s)
        } else {
            None
        };
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LParen)?;
        let (vertex_var, _) = self.expect_ident("parámetro vértice en vertex_map")?;
        self.expect(&TokenKind::RParen)?;
        let body = self.parse_block()?;
        let end = body.span;
        Ok((
            VertexMapOp {
                graph,
                subset,
                vertex_var,
                body,
            },
            end,
        ))
    }

    fn parse_edge_map(&mut self) -> Result<(EdgeMapOp, Span), ParseError> {
        self.expect(&TokenKind::EdgeMap)?;
        self.expect(&TokenKind::LParen)?;
        let (graph, _) = self.expect_ident("grafo en edge_map")?;

        let mut src_set: Option<String> = None;
        let mut dst_set: Option<String> = None;

        while self.eat(&TokenKind::Comma) {
            let (arg_key, key_span) = self.expect_ident("argumento nombrado 'src' o 'dst'")?;
            self.expect(&TokenKind::Colon)?;
            let (set_name, _) = self.expect_ident("nombre de vset")?;
            match arg_key.as_str() {
                "src" => {
                    if src_set.is_some() {
                        return Err(ParseError {
                            message: "argumento 'src' duplicado en edge_map".to_string(),
                            span: key_span,
                        });
                    }
                    src_set = Some(set_name);
                }
                "dst" => {
                    if dst_set.is_some() {
                        return Err(ParseError {
                            message: "argumento 'dst' duplicado en edge_map".to_string(),
                            span: key_span,
                        });
                    }
                    dst_set = Some(set_name);
                }
                other => {
                    return Err(ParseError {
                        message: format!(
                            "argumento desconocido '{}' en edge_map (solo se admite 'src' o 'dst')",
                            other
                        ),
                        span: key_span,
                    });
                }
            }
        }
        self.expect(&TokenKind::RParen)?;

        let cond = if self.check_contextual("cond") {
            self.advance();
            self.expect(&TokenKind::LParen)?;
            let (dst_var, _) = self.expect_ident("vértice en cond(...)")?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::LBrace)?;
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::RBrace)?;
            Some(EdgeCond { dst_var, expr })
        } else {
            None
        };

        let body_kind = if self.check_contextual("update") {
            self.advance();
            EdgeBodyKind::Update
        } else if self.check_contextual("reduce") {
            self.advance();
            EdgeBodyKind::Reduce
        } else {
            let tok = self.peek();
            return Err(ParseError {
                message: format!(
                    "se esperaba 'update' o 'reduce' en edge_map, pero se encontró {}",
                    tok.kind
                ),
                span: tok.span,
            });
        };

        self.expect(&TokenKind::LParen)?;
        let (src_var, _) = self.expect_ident("vértice origen u")?;
        self.expect(&TokenKind::Comma)?;
        let (dst_var, _) = self.expect_ident("vértice destino v")?;
        let weight_var = if self.eat(&TokenKind::Comma) {
            let (w, _) = self.expect_ident("peso de arista w")?;
            Some(w)
        } else {
            None
        };
        self.expect(&TokenKind::RParen)?;
        let body = self.parse_block()?;
        let end = body.span;

        Ok((
            EdgeMapOp {
                graph,
                src_set,
                dst_set,
                cond,
                body_kind,
                src_var,
                dst_var,
                weight_var,
                body,
            },
            end,
        ))
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Return)?.span;
        let expr = if self.check(&TokenKind::Semi) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        let end = self.expect(&TokenKind::Semi)?.span;
        Ok(Stmt {
            kind: StmtKind::Return(expr),
            span: start.merge(end),
        })
    }

    fn parse_assign_or_expr_stmt(&mut self) -> Result<Stmt, ParseError> {
        let lhs = self.parse_expr()?;
        let assign_op = match self.peek_kind() {
            TokenKind::Eq => Some(AssignOp::Assign),
            TokenKind::PlusEq => Some(AssignOp::AddEq),
            TokenKind::MinusEq => Some(AssignOp::SubEq),
            TokenKind::StarEq => Some(AssignOp::MulEq),
            TokenKind::MinEq => Some(AssignOp::MinEq),
            TokenKind::MaxEq => Some(AssignOp::MaxEq),
            TokenKind::BitOrEq => Some(AssignOp::BitOrEq),
            TokenKind::BitAndEq => Some(AssignOp::BitAndEq),
            _ => None,
        };

        if let Some(op) = assign_op {
            self.advance();
            let value = self.parse_expr()?;
            let end = self.expect(&TokenKind::Semi)?.span;
            let span = lhs.span.merge(end);
            // Validamos lvalue simple: Ident, Index, Index2D o Field
            match &lhs.kind {
                ExprKind::Ident(_)
                | ExprKind::Index { .. }
                | ExprKind::Index2D { .. }
                | ExprKind::Field { .. } => Ok(Stmt {
                    kind: StmtKind::Assign {
                        target: lhs,
                        op,
                        value,
                    },
                    span,
                }),
                _ => Err(ParseError {
                    message: "el lado izquierdo de una asignación/reducción debe ser una variable, campo `s.f` o acceso indexado `a[i]`".to_string(),
                    span: lhs.span,
                }),
            }
        } else {
            let end = self.expect(&TokenKind::Semi)?.span;
            let span = lhs.span.merge(end);
            Ok(Stmt {
                kind: StmtKind::Expr(lhs),
                span,
            })
        }
    }

    // ------------------------------------------------------------------------
    // Expresiones (precedencia ascendente)
    // ------------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and()?;
        while self.eat(&TokenKind::OrOr) {
            let rhs = self.parse_and()?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Or,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&TokenKind::AndAnd) {
            let rhs = self.parse_eq()?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::And,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_rel()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::BangEq => BinOp::Ne,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_rel()?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Lt => BinOp::Lt,
                TokenKind::LtEq => BinOp::Le,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::GtEq => BinOp::Ge,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_add()?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul()?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::Percent => BinOp::Rem,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary()?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        match self.peek_kind() {
            TokenKind::Bang => {
                let start = self.advance().span;
                let expr = self.parse_unary()?;
                let span = start.merge(expr.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    span,
                })
            }
            TokenKind::Minus => {
                let start = self.advance().span;
                let expr = self.parse_unary()?;
                let span = start.merge(expr.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                    span,
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&TokenKind::LBracket) {
                let first = self.parse_expr()?;
                if self.eat(&TokenKind::Comma) {
                    let second = self.parse_expr()?;
                    let end = self.expect(&TokenKind::RBracket)?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Index2D {
                            base: Box::new(expr),
                            row: Box::new(first),
                            col: Box::new(second),
                        },
                        span,
                    };
                } else {
                    let end = self.expect(&TokenKind::RBracket)?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Index {
                            base: Box::new(expr),
                            index: Box::new(first),
                        },
                        span,
                    };
                }
            } else if self.check(&TokenKind::LParen) {
                // Solo identificadores pueden invocarse como función
                let callee = match expr.kind {
                    ExprKind::Ident(name) => name,
                    _ => {
                        return Err(ParseError {
                            message: "solo se pueden invocar identificadores de función o primitiva".to_string(),
                            span: self.peek().span,
                        });
                    }
                };
                self.advance(); // '('
                let mut args = Vec::new();
                if !self.check(&TokenKind::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                        if self.check(&TokenKind::RParen) {
                            break;
                        }
                    }
                }
                let end = self.expect(&TokenKind::RParen)?.span;
                let span = expr.span.merge(end);
                expr = Expr {
                    kind: ExprKind::Call { callee, args },
                    span,
                };
            } else if self.eat(&TokenKind::Dot) {
                let (field, fspan) = self.expect_ident("nombre de campo")?;
                let span = expr.span.merge(fspan);
                expr = Expr {
                    kind: ExprKind::Field {
                        base: Box::new(expr),
                        field,
                    },
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        // Cast explícito: `f32(expr)`, `i32(expr)`, etc.
        if let Some(ty) = self.try_peek_scalar_type() {
            if self.peek_at_kind(1) == &TokenKind::LParen {
                let start = self.advance().span;
                self.expect(&TokenKind::LParen)?;
                let inner = self.parse_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span;
                return Ok(Expr {
                    kind: ExprKind::Cast {
                        ty,
                        expr: Box::new(inner),
                    },
                    span: start.merge(end),
                });
            }
        }

        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Int(v),
                    span: tok.span,
                })
            }
            TokenKind::FloatLit(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Float(v),
                    span: tok.span,
                })
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(true),
                    span: tok.span,
                })
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(false),
                    span: tok.span,
                })
            }
            TokenKind::Ident(name) => {
                self.advance();
                // Literal de struct: `StructName { field: expr, ... }`
                // Lookahead no ambiguo con bloques (`if flag { ... }`): exige `{ ident :`.
                if self.check(&TokenKind::LBrace)
                    && matches!(self.peek_at_kind(1), TokenKind::Ident(_))
                    && self.peek_at_kind(2) == &TokenKind::Colon
                {
                    self.advance(); // '{'
                    let mut fields = Vec::new();
                    while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                        let (fname, _) = self.expect_ident("nombre de campo en literal struct")?;
                        self.expect(&TokenKind::Colon)?;
                        let fval = self.parse_expr()?;
                        fields.push((fname, fval));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RBrace)?.span;
                    Ok(Expr {
                        kind: ExprKind::StructLit { name, fields },
                        span: tok.span.merge(end),
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Ident(name),
                        span: tok.span,
                    })
                }
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr()?;
                let end = self.expect(&TokenKind::RParen)?.span;
                Ok(Expr {
                    kind: inner.kind,
                    span: tok.span.merge(end),
                })
            }
            other => Err(ParseError {
                message: format!("se esperaba una expresión, pero se encontró {}", other),
                span: tok.span,
            }),
        }
    }

    // ------------------------------------------------------------------------
    // Bloque de Schedule
    // ------------------------------------------------------------------------

    fn parse_schedule_decl(&mut self) -> Result<ScheduleDecl, ParseError> {
        let start = self.expect(&TokenKind::Schedule)?.span;
        let (name, _) = self.expect_ident("nombre de schedule")?;
        self.expect(&TokenKind::For)?;
        let (target_algo, _) = self.expect_ident("algoritmo objetivo del schedule")?;
        self.expect(&TokenKind::LBrace)?;

        let mut directives = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            directives.push(self.parse_sched_directive()?);
        }
        let end = self.expect(&TokenKind::RBrace)?.span;

        Ok(ScheduleDecl {
            name,
            target_algo,
            directives,
            span: start.merge(end),
        })
    }

    fn parse_sched_directive(&mut self) -> Result<SchedDirective, ParseError> {
        let (kw, start) = self.expect_ident("directiva de schedule ('layout', 'frontier_rep', 'on', 'fuse')")?;
        match kw.as_str() {
            "layout" => {
                let (graph, _) = self.expect_ident("grafo en directiva layout")?;
                self.expect(&TokenKind::Eq)?;
                let value = self.parse_sched_value()?;
                let end = self.expect(&TokenKind::Semi)?.span;
                Ok(SchedDirective::Layout {
                    graph,
                    value,
                    span: start.merge(end),
                })
            }
            "frontier_rep" => {
                let (vset, _) = self.expect_ident("vset en directiva frontier_rep")?;
                self.expect(&TokenKind::Eq)?;
                let value = self.parse_sched_value()?;
                let end = self.expect(&TokenKind::Semi)?.span;
                Ok(SchedDirective::FrontierRep {
                    vset,
                    value,
                    span: start.merge(end),
                })
            }
            "on" => {
                self.expect(&TokenKind::At)?;
                let (stage, _) = self.expect_ident("etiqueta de etapa tras '@'")?;
                self.expect(&TokenKind::LBrace)?;
                let mut options = Vec::new();
                while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                    let (key, opt_start) = self.expect_ident("opción de etapa")?;
                    self.expect(&TokenKind::Eq)?;
                    let value = self.parse_sched_value()?;
                    let opt_end = self.expect(&TokenKind::Semi)?.span;
                    options.push(SchedOption {
                        key,
                        value,
                        span: opt_start.merge(opt_end),
                    });
                }
                let end = self.expect(&TokenKind::RBrace)?.span;
                Ok(SchedDirective::OnStage {
                    stage,
                    options,
                    span: start.merge(end),
                })
            }
            "fuse" => {
                self.expect(&TokenKind::LParen)?;
                self.expect(&TokenKind::At)?;
                let (first_stage, _) = self.expect_ident("primera etapa a fusionar")?;
                self.expect(&TokenKind::Comma)?;
                self.expect(&TokenKind::At)?;
                let (second_stage, _) = self.expect_ident("segunda etapa a fusionar")?;
                self.expect(&TokenKind::RParen)?;
                let end = self.expect(&TokenKind::Semi)?.span;
                Ok(SchedDirective::Fuse {
                    first_stage,
                    second_stage,
                    span: start.merge(end),
                })
            }
            other => Err(ParseError {
                message: format!(
                    "directiva de schedule desconocida '{}' (válidas: layout, frontier_rep, on, fuse)",
                    other
                ),
                span: start,
            }),
        }
    }

    fn parse_sched_value(&mut self) -> Result<SchedValue, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit(v) => {
                self.advance();
                Ok(SchedValue::Int(v))
            }
            TokenKind::FloatLit(v) => {
                self.advance();
                Ok(SchedValue::Float(v))
            }
            TokenKind::True => {
                self.advance();
                Ok(SchedValue::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                Ok(SchedValue::Bool(false))
            }
            TokenKind::Ident(name) => {
                self.advance();
                if self.eat(&TokenKind::LParen) {
                    let mut args = Vec::new();
                    if !self.check(&TokenKind::RParen) {
                        loop {
                            let (k, _) = self.expect_ident("parámetro nombrado de schedule")?;
                            self.expect(&TokenKind::Eq)?;
                            let v = self.parse_sched_value()?;
                            args.push((k, v));
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                            if self.check(&TokenKind::RParen) {
                                break;
                            }
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    Ok(SchedValue::Call { name, args })
                } else {
                    Ok(SchedValue::Ident(name))
                }
            }
            other => Err(ParseError {
                message: format!("se esperaba un valor de schedule, pero se encontró {}", other),
                span: tok.span,
            }),
        }
    }
}
