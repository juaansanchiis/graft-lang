use crate::span::Span;
use crate::token::{Token, TokenKind};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error léxico en {}: {}", self.span, self.message)
    }
}

impl std::error::Error for LexError {}

pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, LexError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            let start = self.pos;
            let line = self.line;
            let col = self.col;

            let Some(ch) = self.peek() else {
                tokens.push(Token::new(TokenKind::Eof, Span::new(start, start, line, col)));
                break;
            };

            if ch.is_ascii_alphabetic() || ch == b'_' {
                let tok = self.lex_ident_or_keyword();
                tokens.push(tok);
                continue;
            }

            if ch.is_ascii_digit() {
                let tok = self.lex_number()?;
                tokens.push(tok);
                continue;
            }

            let kind = match ch {
                b'(' => { self.advance(); TokenKind::LParen }
                b')' => { self.advance(); TokenKind::RParen }
                b'{' => { self.advance(); TokenKind::LBrace }
                b'}' => { self.advance(); TokenKind::RBrace }
                b'[' => { self.advance(); TokenKind::LBracket }
                b']' => { self.advance(); TokenKind::RBracket }
                b',' => { self.advance(); TokenKind::Comma }
                b':' => { self.advance(); TokenKind::Colon }
                b';' => { self.advance(); TokenKind::Semi }
                b'@' => { self.advance(); TokenKind::At }
                b'*' => {
                    self.advance();
                    if self.eat(b'=') { TokenKind::StarEq } else { TokenKind::Star }
                }
                b'/' => { self.advance(); TokenKind::Slash }
                b'%' => { self.advance(); TokenKind::Percent }
                b'+' => {
                    self.advance();
                    if self.eat(b'=') { TokenKind::PlusEq } else { TokenKind::Plus }
                }
                b'-' => {
                    self.advance();
                    if self.eat(b'>') {
                        TokenKind::Arrow
                    } else if self.eat(b'=') {
                        TokenKind::MinusEq
                    } else {
                        TokenKind::Minus
                    }
                }
                b'=' => {
                    self.advance();
                    if self.eat(b'=') { TokenKind::EqEq } else { TokenKind::Eq }
                }
                b'!' => {
                    self.advance();
                    if self.eat(b'=') { TokenKind::BangEq } else { TokenKind::Bang }
                }
                b'<' => {
                    self.advance();
                    if self.eat(b'=') { TokenKind::LtEq } else { TokenKind::Lt }
                }
                b'>' => {
                    self.advance();
                    if self.eat(b'=') { TokenKind::GtEq } else { TokenKind::Gt }
                }
                b'&' => {
                    self.advance();
                    if self.eat(b'&') {
                        TokenKind::AndAnd
                    } else if self.eat(b'=') {
                        TokenKind::BitAndEq
                    } else {
                        return Err(LexError {
                            message: "se esperaba '&&' o '&=' tras '&'".to_string(),
                            span: Span::new(start, self.pos, line, col),
                        });
                    }
                }
                b'|' => {
                    self.advance();
                    if self.eat(b'|') {
                        TokenKind::OrOr
                    } else if self.eat(b'=') {
                        TokenKind::BitOrEq
                    } else {
                        return Err(LexError {
                            message: "se esperaba '||' o '|=' tras '|'".to_string(),
                            span: Span::new(start, self.pos, line, col),
                        });
                    }
                }
                b'.' => {
                    self.advance();
                    if self.eat(b'.') {
                        TokenKind::DotDot
                    } else {
                        return Err(LexError {
                            message: "carácter '.' inesperado (¿quisiste escribir '..'?)".to_string(),
                            span: Span::new(start, self.pos, line, col),
                        });
                    }
                }
                other => {
                    self.advance();
                    return Err(LexError {
                        message: format!("carácter inesperado '{}'", other as char),
                        span: Span::new(start, self.pos, line, col),
                    });
                }
            };

            tokens.push(Token::new(kind, Span::new(start, self.pos, line, col)));
        }
        Ok(tokens)
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let ch = self.peek()?;
        self.pos += 1;
        if ch == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn eat(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), LexError> {
        loop {
            while let Some(ch) = self.peek() {
                if ch.is_ascii_whitespace() {
                    self.advance();
                } else {
                    break;
                }
            }

            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
                self.advance();
                self.advance();
                while let Some(ch) = self.peek() {
                    self.advance();
                    if ch == b'\n' {
                        break;
                    }
                }
                continue;
            }

            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
                let start = self.pos;
                let line = self.line;
                let col = self.col;
                self.advance();
                self.advance();
                let mut closed = false;
                while let Some(ch) = self.peek() {
                    if ch == b'*' && self.peek_at(1) == Some(b'/') {
                        self.advance();
                        self.advance();
                        closed = true;
                        break;
                    }
                    self.advance();
                }
                if !closed {
                    return Err(LexError {
                        message: "comentario de bloque sin cerrar ('/*')".to_string(),
                        span: Span::new(start, self.pos, line, col),
                    });
                }
                continue;
            }

            break;
        }
        Ok(())
    }

    fn lex_ident_or_keyword(&mut self) -> Token {
        let start = self.pos;
        let line = self.line;
        let col = self.col;

        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == b'_' {
                self.advance();
            } else {
                break;
            }
        }

        let text = std::str::from_utf8(&self.src[start..self.pos]).unwrap();

        // Operadores compuestos min= y max= (sin romper llamadas min(a,b) / max(a,b))
        if (text == "min" || text == "max")
            && self.peek() == Some(b'=')
            && self.peek_at(1) != Some(b'=')
        {
            self.advance();
            let kind = if text == "min" {
                TokenKind::MinEq
            } else {
                TokenKind::MaxEq
            };
            return Token::new(kind, Span::new(start, self.pos, line, col));
        }

        let kind = match text {
            "fn" => TokenKind::Fn,
            "algo" => TokenKind::Algo,
            "schedule" => TokenKind::Schedule,
            "for" => TokenKind::For,
            "simd_for" => TokenKind::SimdFor,
            "in" => TokenKind::In,
            "var" => TokenKind::Var,
            "prop" => TokenKind::Prop,
            "vset" => TokenKind::VSet,
            "buf" => TokenKind::Buf,
            "arr" => TokenKind::Arr,
            "mat" => TokenKind::Mat,
            "mut" => TokenKind::Mut,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "return" => TokenKind::Return,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "vertex_map" => TokenKind::VertexMap,
            "edge_map" => TokenKind::EdgeMap,
            "argmin" => TokenKind::ArgMin,
            "relax_min" => TokenKind::RelaxMin,
            "u8" => TokenKind::TyU8,
            "i32" => TokenKind::TyI32,
            "i64" => TokenKind::TyI64,
            "u32" => TokenKind::TyU32,
            "u64" => TokenKind::TyU64,
            "f32" => TokenKind::TyF32,
            "f64" => TokenKind::TyF64,
            "bool" => TokenKind::TyBool,
            "Vertex" => TokenKind::TyVertex,
            "Graph" => TokenKind::TyGraph,
            "DiGraph" => TokenKind::TyDiGraph,
            _ => TokenKind::Ident(text.to_string()),
        };

        Token::new(kind, Span::new(start, self.pos, line, col))
    }

    fn lex_number(&mut self) -> Result<Token, LexError> {
        let start = self.pos;
        let line = self.line;
        let col = self.col;

        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() || ch == b'_' {
                self.advance();
            } else {
                break;
            }
        }

        let mut is_float = false;

        // Solo consumimos '.' como decimal si le sigue un dígito (preserva rango `0..10`)
        if self.peek() == Some(b'.') && self.peek_at(1).map_or(false, |c| c.is_ascii_digit()) {
            is_float = true;
            self.advance(); // '.'
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() || ch == b'_' {
                    self.advance();
                } else {
                    break;
                }
            }

            if matches!(self.peek(), Some(b'e') | Some(b'E')) {
                self.advance();
                if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                    self.advance();
                }
                if !self.peek().map_or(false, |c| c.is_ascii_digit()) {
                    return Err(LexError {
                        message: "exponente flotante sin dígitos".to_string(),
                        span: Span::new(start, self.pos, line, col),
                    });
                }
                while let Some(ch) = self.peek() {
                    if ch.is_ascii_digit() {
                        self.advance();
                    } else {
                        break;
                    }
                }
            }
        }

        let raw = std::str::from_utf8(&self.src[start..self.pos]).unwrap();
        let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
        let span = Span::new(start, self.pos, line, col);

        if is_float {
            let val: f64 = cleaned.parse().map_err(|_| LexError {
                message: format!("literal flotante inválido `{}`", raw),
                span,
            })?;
            Ok(Token::new(TokenKind::FloatLit(val), span))
        } else {
            let val: i64 = cleaned.parse().map_err(|_| LexError {
                message: format!("literal entero inválido `{}`", raw),
                span,
            })?;
            Ok(Token::new(TokenKind::IntLit(val), span))
        }
    }
}
