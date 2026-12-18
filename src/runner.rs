//! Módulo de compilación y ejecución directa (`graftc run` y `graftc build`).
//! Oculta la generación del `.hpp`, el `main.cpp` wrapper y la invocación al
//! compilador C++17 del sistema, manteniendo cero dependencias externas.

use crate::ast::{AlgoDecl, Param, Program, ScalarType, TopItem, TypeExpr};
use crate::codegen_cpp::compile_program_cpp_ns;
use std::collections::HashMap;
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub input_path: PathBuf,
    pub schedule: Option<String>,
    pub algo: Option<String>,
    pub namespace: Option<String>,
    pub measure_time: bool,
    pub keep_temp: bool,
    pub verbose: bool,
    pub prog_args: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub input_path: PathBuf,
    pub schedule: Option<String>,
    pub algo: Option<String>,
    pub namespace: Option<String>,
    pub output_path: Option<PathBuf>,
    pub keep_temp: bool,
    pub verbose: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilerKind {
    Gcc,
    Clang,
    Msvc,
}

#[derive(Debug, Clone)]
pub struct DetectedCompiler {
    pub kind: CompilerKind,
    pub path: PathBuf,
    pub extra_env: HashMap<String, String>,
    pub source_note: String,
}

/// Selecciona el `algo` objetivo: el indicado por `--algo`, o el último declarado en el `.grf`.
pub fn select_algo<'a>(program: &'a Program, requested: Option<&str>) -> Result<&'a AlgoDecl, String> {
    let algos: Vec<&AlgoDecl> = program
        .items
        .iter()
        .filter_map(|it| match it {
            TopItem::Algo(a) => Some(a),
            _ => None,
        })
        .collect();

    if algos.is_empty() {
        return Err("el archivo .grf no contiene ninguna declaración `algo`".to_string());
    }

    if let Some(name) = requested {
        algos
            .into_iter()
            .find(|a| a.name == name)
            .ok_or_else(|| {
                let avail: Vec<&str> = program
                    .items
                    .iter()
                    .filter_map(|it| match it {
                        TopItem::Algo(a) => Some(a.name.as_str()),
                        _ => None,
                    })
                    .collect();
                format!(
                    "no se encontró el algoritmo '{}' (disponibles: {})",
                    name,
                    avail.join(", ")
                )
            })
    } else {
        Ok(*algos.last().unwrap())
    }
}

/// Valida que la firma del `algo` sea compatible con el wrapper automático de `run`/`build`.
pub fn validate_runnable_signature(algo: &AlgoDecl) -> Result<(), String> {
    for p in &algo.params {
        if p.is_mut {
            return Err(format!(
                "el parámetro mutable `{}: mut {:?}` de `{}` no está soportado por `graftc run`/`build`.\n\
                 `graftc run`/`build` solo auto-genera wrappers para `algo` sin parámetros o con escalares inmutables.\n\
                 Usa `graftc emit-cpp` para integrarlo desde tu propio `main.cpp`.",
                p.name, p.ty, algo.name
            ));
        }
        match p.ty {
            TypeExpr::Scalar(
                ScalarType::I32
                | ScalarType::I64
                | ScalarType::U32
                | ScalarType::U64
                | ScalarType::U8
                | ScalarType::F32
                | ScalarType::F64
                | ScalarType::Bool
                | ScalarType::Vertex,
            ) => {}
            _ => {
                return Err(format!(
                    "el parámetro `{}: {}` de `{}` no está soportado por `graftc run`/`build`.\n\
                     `graftc run`/`build` solo auto-genera wrappers para `algo` sin parámetros o con escalares (i32, i64, u32, u64, f32, f64, bool).\n\
                     Usa `graftc emit-cpp` para integrarlo desde un `main.cpp` propio.",
                    p.name,
                    format_type(&p.ty),
                    algo.name
                ));
            }
        }
    }

    match algo.ret_ty {
        TypeExpr::Void | TypeExpr::Scalar(_) => Ok(()),
        _ => Err(format!(
            "el tipo de retorno `{}` de `{}` no está soportado por `graftc run`/`build`.\n\
             `graftc run`/`build` solo imprime retornos escalares o `void`.\n\
             Usa `graftc emit-cpp` para integrarlo desde un `main.cpp` propio.",
            format_type(&algo.ret_ty),
            algo.name
        )),
    }
}

fn format_value_type(ty: &crate::ast::ValueType) -> String {
    match ty {
        crate::ast::ValueType::Scalar(s) => s.as_str().to_string(),
        crate::ast::ValueType::Struct(n) => n.clone(),
    }
}

fn format_type(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Scalar(s) => s.as_str().to_string(),
        TypeExpr::Struct(n) => n.clone(),
        TypeExpr::Graph { directed, weight } => {
            let base = if *directed { "DiGraph" } else { "Graph" };
            match weight {
                Some(w) => format!("{}<{}>", base, w.as_str()),
                None => base.to_string(),
            }
        }
        TypeExpr::Prop { elem, graph } => format!("prop<{}>({})", elem.as_str(), graph),
        TypeExpr::VSet { graph } => format!("vset({})", graph),
        TypeExpr::Buf { elem } => format!("buf<{}>", format_value_type(elem)),
        TypeExpr::Arr { elem } => format!("arr<{}>", format_value_type(elem)),
        TypeExpr::Mat { elem } => format!("mat<{}>", elem.as_str()),
        TypeExpr::Heap { key, val, is_max } => {
            let kw = if *is_max { "max_heap" } else { "heap" };
            format!("{}<{}, {}>", kw, key.as_str(), format_value_type(val))
        }
        TypeExpr::Void => "void".to_string(),
    }
}

fn format_signature(algo: &AlgoDecl) -> String {
    let params: Vec<String> = algo
        .params
        .iter()
        .map(|p| format!("{}: {}", p.name, format_type(&p.ty)))
        .collect();
    format!(
        "{}({}) -> {}",
        algo.name,
        params.join(", "),
        format_type(&algo.ret_ty)
    )
}

fn format_usage_example(input_path: &Path, algo: &AlgoDecl) -> String {
    let fname = input_path.display();
    if algo.params.is_empty() {
        format!("graftc run {}", fname)
    } else {
        let args: Vec<String> = algo
            .params
            .iter()
            .map(|p| format!("<{}:{}>", p.name, format_type(&p.ty)))
            .collect();
        format!("graftc run {} -- {}", fname, args.join(" "))
    }
}

/// Validación temprana de argumentos en Rust para `graftc run` (antes de compilar C++).
pub fn validate_cli_args(
    input_path: &Path,
    algo: &AlgoDecl,
    prog_args: &[String],
) -> Result<(), String> {
    if prog_args.len() != algo.params.len() {
        return Err(format!(
            "número incorrecto de argumentos para `{}`: se esperaban {}, se recibieron {}.\n  Ejemplo: {}",
            format_signature(algo),
            algo.params.len(),
            prog_args.len(),
            format_usage_example(input_path, algo)
        ));
    }
    for (p, raw) in algo.params.iter().zip(prog_args.iter()) {
        let TypeExpr::Scalar(st) = p.ty else { continue };
        let ok = match st {
            ScalarType::I32 => raw.parse::<i32>().is_ok(),
            ScalarType::I64 => raw.parse::<i64>().is_ok(),
            ScalarType::U32 | ScalarType::Vertex => raw.parse::<u32>().is_ok(),
            ScalarType::U64 => raw.parse::<u64>().is_ok(),
            ScalarType::U8 => raw.parse::<u8>().is_ok(),
            ScalarType::F32 => raw.parse::<f32>().map(|v| v.is_finite()).unwrap_or(false),
            ScalarType::F64 => raw.parse::<f64>().map(|v| v.is_finite()).unwrap_or(false),
            ScalarType::Bool => matches!(raw.as_str(), "true" | "false" | "1" | "0"),
        };
        if !ok {
            return Err(format!(
                "argumento inválido '{}' para parámetro `{}: {}` en `{}`.\n  Ejemplo: {}",
                raw,
                p.name,
                st.as_str(),
                format_signature(algo),
                format_usage_example(input_path, algo)
            ));
        }
    }
    Ok(())
}

/// Genera el código fuente de `main.cpp` para invocar `<Algo>_into`.
pub fn generate_wrapper_main_cpp(
    algo: &AlgoDecl,
    header_filename: &str,
    namespace: Option<&str>,
    measure_time: bool,
    display_usage: &str,
) -> String {
    let mut out = String::new();
    writeln!(out, "// Wrapper auto-generado por graftc (run/build)").unwrap();
    writeln!(out, "#include <cerrno>").unwrap();
    writeln!(out, "#include <chrono>").unwrap();
    writeln!(out, "#include <cstdint>").unwrap();
    writeln!(out, "#include <cstdio>").unwrap();
    writeln!(out, "#include <cstdlib>").unwrap();
    writeln!(out, "#include <cstring>").unwrap();
    writeln!(out, "#include <iomanip>").unwrap();
    writeln!(out, "#include <iostream>").unwrap();
    writeln!(out, "#include <limits>").unwrap();
    writeln!(out, "#include <string>").unwrap();
    writeln!(out, "#include \"{}\"\n", header_filename).unwrap();

    // Helpers de parseo estrictos (sin excepciones requeridas si falla)
    out.push_str(
r#"namespace _graft_cli {

static bool parse_i64(const char* s, int64_t& out) {
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

static bool parse_u64(const char* s, uint64_t& out) {
    if (!s || *s == '\0' || *s == '-') return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_f64(const char* s, double& out) {
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = v;
    return true;
}

static bool parse_bool(const char* s, bool& out) {
    if (!s) return false;
    if (std::strcmp(s, "true") == 0 || std::strcmp(s, "1") == 0) { out = true; return true; }
    if (std::strcmp(s, "false") == 0 || std::strcmp(s, "0") == 0) { out = false; return true; }
    return false;
}

} // namespace _graft_cli

"#
    );

    writeln!(out, "int main(int argc, char** argv) {{").unwrap();
    let expected_n = algo.params.len();
    let sig_escaped = escape_cpp_str(&format_signature(algo));
    let usage_escaped = escape_cpp_str(display_usage);

    writeln!(out, "    if (argc - 1 != {}) {{", expected_n).unwrap();
    writeln!(
        out,
        "        std::fprintf(stderr, \"error: numero incorrecto de argumentos para `{}` (esperados {}, recibidos %d)\\n  Uso: {}\\n\", argc - 1);",
        sig_escaped, expected_n, usage_escaped
    )
    .unwrap();
    writeln!(out, "        return 2;").unwrap();
    writeln!(out, "    }}").unwrap();

    for (idx, p) in algo.params.iter().enumerate() {
        let arg_i = idx + 1;
        let TypeExpr::Scalar(st) = p.ty else { continue };
        emit_arg_parse(&mut out, p, st, arg_i, &usage_escaped);
    }

    // Capacidad inicial pre-reservada del Arena (64 MiB por defecto, configurable con GRAFT_ARENA_MB).
    // Si un algoritmo necesita más memoria, Arena encadena bloques nuevos automáticamente.
    writeln!(out, "    size_t _arena_mb = 64u;").unwrap();
    writeln!(out, "    if (const char* _env_mb = std::getenv(\"GRAFT_ARENA_MB\")) {{").unwrap();
    writeln!(out, "        uint64_t _v = 0;").unwrap();
    writeln!(out, "        if (_graft_cli::parse_u64(_env_mb, _v) && _v > 0) _arena_mb = static_cast<size_t>(_v);").unwrap();
    writeln!(out, "    }}").unwrap();
    writeln!(out, "    graft::Arena _arena(_arena_mb * 1024ull * 1024ull);").unwrap();

    let callee = match namespace {
        Some(ns) => format!("{}::{}_into", ns, algo.name),
        None => format!("{}_into", algo.name),
    };

    let mut call_args: Vec<String> = algo
        .params
        .iter()
        .enumerate()
        .map(|(i, _)| format!("_arg_{}", i))
        .collect();
    call_args.push("_arena".to_string());
    let call_expr = format!("{}({})", callee, call_args.join(", "));

    if measure_time {
        writeln!(out, "    auto _t0 = std::chrono::steady_clock::now();").unwrap();
    }

    match algo.ret_ty {
        TypeExpr::Void => {
            writeln!(out, "    {};", call_expr).unwrap();
        }
        TypeExpr::Scalar(st) => {
            let cty = cpp_scalar_name(st);
            writeln!(out, "    {} _res = {};", cty, call_expr).unwrap();
        }
        _ => unreachable!(),
    }

    if measure_time {
        writeln!(out, "    auto _t1 = std::chrono::steady_clock::now();").unwrap();
        writeln!(
            out,
            "    double _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();"
        )
        .unwrap();
        writeln!(
            out,
            "    std::fprintf(stderr, \"[graftc] {}: %.3f ms\\n\", _ms);",
            algo.name
        )
        .unwrap();
    }

    match algo.ret_ty {
        TypeExpr::Void => {}
        TypeExpr::Scalar(ScalarType::Bool) => {
            writeln!(out, "    std::cout << (_res ? \"true\" : \"false\") << '\\n';").unwrap();
        }
        TypeExpr::Scalar(ScalarType::U8) => {
            writeln!(out, "    std::cout << static_cast<uint32_t>(_res) << '\\n';").unwrap();
        }
        TypeExpr::Scalar(ScalarType::F32 | ScalarType::F64) => {
            writeln!(out, "    std::cout << std::setprecision(10) << _res << '\\n';").unwrap();
        }
        TypeExpr::Scalar(_) => {
            writeln!(out, "    std::cout << _res << '\\n';").unwrap();
        }
        _ => unreachable!(),
    }

    writeln!(out, "    return 0;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn emit_arg_parse(out: &mut String, p: &Param, st: ScalarType, arg_i: usize, usage_escaped: &str) {
    let var = format!("_arg_{}", arg_i - 1);
    let cty = cpp_scalar_name(st);
    writeln!(out, "    {} {} = {{}};", cty, var).unwrap();
    match st {
        ScalarType::I32 => {
            writeln!(out, "    {{ int64_t _tmp = 0; if (!_graft_cli::parse_i64(argv[{}], _tmp) || _tmp < std::numeric_limits<int32_t>::min() || _tmp > std::numeric_limits<int32_t>::max()) {{", arg_i).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: i32`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }} {} = static_cast<int32_t>(_tmp); }}", var).unwrap();
        }
        ScalarType::I64 => {
            writeln!(out, "    if (!_graft_cli::parse_i64(argv[{}], {})) {{", arg_i, var).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: i64`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }}").unwrap();
        }
        ScalarType::U32 | ScalarType::Vertex => {
            writeln!(out, "    {{ uint64_t _tmp = 0; if (!_graft_cli::parse_u64(argv[{}], _tmp) || _tmp > std::numeric_limits<uint32_t>::max()) {{", arg_i).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: {}`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, st.as_str(), usage_escaped, arg_i).unwrap();
            writeln!(out, "    }} {} = static_cast<uint32_t>(_tmp); }}", var).unwrap();
        }
        ScalarType::U64 => {
            writeln!(out, "    if (!_graft_cli::parse_u64(argv[{}], {})) {{", arg_i, var).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: u64`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }}").unwrap();
        }
        ScalarType::U8 => {
            writeln!(out, "    {{ uint64_t _tmp = 0; if (!_graft_cli::parse_u64(argv[{}], _tmp) || _tmp > 255u) {{", arg_i).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: u8`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }} {} = static_cast<uint8_t>(_tmp); }}", var).unwrap();
        }
        ScalarType::F32 => {
            writeln!(out, "    {{ double _tmp = 0.0; if (!_graft_cli::parse_f64(argv[{}], _tmp)) {{", arg_i).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: f32`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }} {} = static_cast<float>(_tmp); }}", var).unwrap();
        }
        ScalarType::F64 => {
            writeln!(out, "    if (!_graft_cli::parse_f64(argv[{}], {})) {{", arg_i, var).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: f64`\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }}").unwrap();
        }
        ScalarType::Bool => {
            writeln!(out, "    if (!_graft_cli::parse_bool(argv[{}], {})) {{", arg_i, var).unwrap();
            writeln!(out, "        std::fprintf(stderr, \"error: argumento invalido '%s' para `{}: bool` (usa true/false/1/0)\\n  Uso: {}\\n\", argv[{}]); return 2;", p.name, usage_escaped, arg_i).unwrap();
            writeln!(out, "    }}").unwrap();
        }
    }
}

fn cpp_scalar_name(st: ScalarType) -> &'static str {
    match st {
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

fn escape_cpp_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

// ============================================================================
// Resolución de carpeta `runtime/` y detección del compilador C++
// ============================================================================

pub fn find_runtime_dir() -> Result<PathBuf, String> {
    let mut tried = Vec::new();

    if let Ok(env_dir) = env::var("GRAFT_RUNTIME_DIR") {
        let p = PathBuf::from(&env_dir);
        if p.join("graft_rt.hpp").is_file() {
            return Ok(p);
        }
        tried.push(format!("GRAFT_RUNTIME_DIR={}", p.display()));
    }

    if let Ok(cwd) = env::current_dir() {
        let p = cwd.join("runtime");
        if p.join("graft_rt.hpp").is_file() {
            return Ok(p);
        }
        tried.push(p.display().to_string());
    }

    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                let cand = dir.join("runtime");
                if cand.join("graft_rt.hpp").is_file() {
                    return Ok(cand);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime");
    if manifest.join("graft_rt.hpp").is_file() {
        return Ok(manifest);
    }
    tried.push(manifest.display().to_string());

    Err(format!(
        "no se encontró `runtime/graft_rt.hpp` (rutas probadas: {}). Configura `GRAFT_RUNTIME_DIR`.",
        tried.join(", ")
    ))
}

fn classify_compiler_path(p: &Path) -> CompilerKind {
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name == "cl" || name == "cl.exe" {
        CompilerKind::Msvc
    } else if name.contains("clang") {
        CompilerKind::Clang
    } else {
        CompilerKind::Gcc
    }
}

fn find_in_path(exe_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[cfg(windows)]
fn capture_vcvars_env(vcvars_bat: &Path) -> Option<(PathBuf, HashMap<String, String>)> {
    use std::os::windows::process::CommandExt;
    if !vcvars_bat.is_file() {
        return None;
    }
    // raw_arg evita el escape MSVCRT de comillas que rompe `cmd.exe /c` con rutas con espacios
    let raw = format!("/d /s /c \"call \"{}\" >nul 2>nul && set\"", vcvars_bat.display());
    let out = Command::new("cmd.exe")
        .raw_arg(raw)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut env_map = HashMap::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.split_once('=') {
            env_map.insert(k.to_string(), v.to_string());
        }
    }
    // Localizar cl.exe en el PATH devuelto por vcvars64.bat
    let path_val = env_map
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("PATH"))
        .map(|(_, v)| v.clone())?;
    for dir in env::split_paths(&path_val) {
        let cl = dir.join("cl.exe");
        if cl.is_file() {
            return Some((cl, env_map));
        }
    }
    None
}

#[cfg(windows)]
fn detect_msvc_via_vcvars() -> Option<DetectedCompiler> {
    // 1. Exacta de los scripts del repo (VS 2019 BuildTools) + ediciones comunes VS 2022/2019
    let candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Auxiliary\Build\vcvars64.bat",
    ];
    for bat in candidates {
        let p = Path::new(bat);
        if let Some((cl_path, env_map)) = capture_vcvars_env(p) {
            return Some(DetectedCompiler {
                kind: CompilerKind::Msvc,
                path: cl_path,
                extra_env: env_map,
                source_note: format!("MSVC via {}", bat),
            });
        }
    }
    None
}

pub fn detect_cpp_compiler() -> Result<DetectedCompiler, String> {
    let mut tried: Vec<String> = Vec::new();

    // 1. Variable de entorno GRAFT_CXX
    if let Ok(cxx) = env::var("GRAFT_CXX") {
        let trimmed = cxx.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            let resolved = if p.is_file() {
                Some(p)
            } else {
                find_in_path(trimmed)
            };
            if let Some(found) = resolved {
                let kind = classify_compiler_path(&found);
                return Ok(DetectedCompiler {
                    kind,
                    path: found,
                    extra_env: HashMap::new(),
                    source_note: "GRAFT_CXX".to_string(),
                });
            }
            tried.push(format!("GRAFT_CXX={}", trimmed));
        }
    }

    // 2. Compilador usado por los scripts del repo
    #[cfg(windows)]
    {
        if let Some(msvc) = detect_msvc_via_vcvars() {
            return Ok(msvc);
        }
        tried.push("VS BuildTools/Community vcvars64.bat (cl.exe)".to_string());
    }

    // 3. En PATH: clang++, g++, cl.exe
    let path_names: &[&str] = if cfg!(windows) {
        &["clang++.exe", "g++.exe", "cl.exe"]
    } else {
        &["clang++", "g++"]
    };
    for name in path_names {
        if let Some(found) = find_in_path(name) {
            let kind = classify_compiler_path(&found);
            return Ok(DetectedCompiler {
                kind,
                path: found,
                extra_env: HashMap::new(),
                source_note: format!("PATH ({})", name),
            });
        }
        tried.push(format!("PATH:{}", name));
    }

    // 4. Rutas de fallback típicas en Windows
    #[cfg(windows)]
    {
        let fallbacks = [
            r"C:\msys64\ucrt64\bin\g++.exe",
            r"C:\msys64\mingw64\bin\g++.exe",
            r"C:\mingw64\bin\g++.exe",
            r"C:\Program Files\LLVM\bin\clang++.exe",
            r"C:\Program Files (x86)\LLVM\bin\clang++.exe",
        ];
        for fb in fallbacks {
            let p = PathBuf::from(fb);
            if p.is_file() {
                let kind = classify_compiler_path(&p);
                return Ok(DetectedCompiler {
                    kind,
                    path: p,
                    extra_env: HashMap::new(),
                    source_note: format!("fallback ({})", fb),
                });
            }
            tried.push(fb.to_string());
        }
    }

    Err(format!(
        "no se encontró ningún compilador C++17 (intentado: {}).\n\
         Configura la variable de entorno `GRAFT_CXX` apuntando a `g++`, `clang++` o `cl.exe`.",
        tried.join(", ")
    ))
}

fn make_unique_temp_dir(prefix: &str) -> Result<PathBuf, String> {
    let base = env::temp_dir();
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = base.join(format!("graftc_{}_{}_{}", prefix, pid, nanos));
    fs::create_dir_all(&dir)
        .map_err(|e| format!("no se pudo crear directorio temporal '{}': {}", dir.display(), e))?;
    Ok(dir)
}

fn invoke_cpp_compiler(
    compiler: &DetectedCompiler,
    temp_dir: &Path,
    runtime_dir: &Path,
    main_cpp: &Path,
    out_bin: &Path,
    verbose: bool,
) -> Result<(), String> {
    let mut cmd = Command::new(&compiler.path);
    if !compiler.extra_env.is_empty() {
        cmd.envs(&compiler.extra_env);
    }

    match compiler.kind {
        CompilerKind::Msvc => {
            let obj_path = temp_dir.join("main.obj");
            let mut inc_temp = std::ffi::OsString::from("/I");
            inc_temp.push(temp_dir.as_os_str());
            let mut inc_rt = std::ffi::OsString::from("/I");
            inc_rt.push(runtime_dir.as_os_str());
            let mut fo = std::ffi::OsString::from("/Fo:");
            fo.push(obj_path.as_os_str());
            let mut fe = std::ffi::OsString::from("/Fe:");
            fe.push(out_bin.as_os_str());

            cmd.arg("/nologo")
                .arg("/O2")
                .arg("/std:c++17")
                .arg("/arch:AVX2")
                .arg("/EHsc")
                .arg("/openmp")
                .arg("/DNDEBUG")
                .arg("/W3")
                .arg("/wd4530")
                .arg(inc_temp)
                .arg(inc_rt)
                .arg(main_cpp)
                .arg(fo)
                .arg(fe);
        }
        CompilerKind::Gcc | CompilerKind::Clang => {
            cmd.arg("-O3")
                .arg("-std=c++17")
                .arg("-march=native")
                .arg("-mavx2")
                .arg("-mfma")
                .arg("-DNDEBUG")
                .arg("-fopenmp")
                .arg("-I")
                .arg(temp_dir)
                .arg("-I")
                .arg(runtime_dir)
                .arg(main_cpp)
                .arg("-o")
                .arg(out_bin);
        }
    }

    if verbose {
        eprintln!("[graftc] compilador: {} ({})", compiler.path.display(), compiler.source_note);
        eprintln!("[graftc] runtime:    {}", runtime_dir.display());
        eprintln!("[graftc] temp dir:   {}", temp_dir.display());
        eprintln!("[graftc] comando:    {:?}", cmd);
    }

    let output = cmd
        .output()
        .map_err(|e| format!("error ejecutando compilador '{}': {}", compiler.path.display(), e))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut msg = format!(
            "falló la compilación C++ (código {:?}) con `{}`.\n",
            output.status.code(),
            compiler.path.display()
        );
        if !stdout.trim().is_empty() {
            msg.push_str("--- stdout compilador ---\n");
            msg.push_str(&stdout);
            if !stdout.ends_with('\n') {
                msg.push('\n');
            }
        }
        if !stderr.trim().is_empty() {
            msg.push_str("--- stderr compilador ---\n");
            msg.push_str(&stderr);
            if !stderr.ends_with('\n') {
                msg.push('\n');
            }
        }
        msg.push_str(&format!(
            "Archivos temporales conservados en: {}",
            temp_dir.display()
        ));
        return Err(msg);
    }

    Ok(())
}

fn default_build_output_path(input_path: &Path) -> PathBuf {
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("graft_out");
    let fname = if cfg!(windows) {
        format!("{}.exe", stem)
    } else {
        stem.to_string()
    };
    env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(fname)
}

fn resolve_abs_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    }
}

fn cleanup_temp_dir_best_effort(dir: &Path) {
    // En Windows el sistema puede tardar unos ms en liberar el .exe recién ejecutado
    for _ in 0..3 {
        if fs::remove_dir_all(dir).is_ok() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let _ = fs::remove_dir_all(dir);
}

/// Ejecuta `graftc build`: compila el `.grf` a un ejecutable nativo y devuelve su ruta.
pub fn execute_build(program: &Program, opts: &BuildOptions) -> Result<PathBuf, String> {
    let algo = select_algo(program, opts.algo.as_deref())?;
    validate_runnable_signature(algo)?;

    let hpp_code = compile_program_cpp_ns(
        program,
        opts.schedule.as_deref(),
        opts.namespace.as_deref(),
    )
    .map_err(|e| format!("{}: {}", opts.input_path.display(), e))?;

    let runtime_dir = find_runtime_dir()?;
    let compiler = detect_cpp_compiler()?;
    let temp_dir = make_unique_temp_dir("build")?;

    let hpp_path = temp_dir.join("kernel.hpp");
    let main_cpp_path = temp_dir.join("main.cpp");

    let mut out_bin = match &opts.output_path {
        Some(p) => resolve_abs_path(p),
        None => default_build_output_path(&opts.input_path),
    };
    if cfg!(windows) && compiler.kind == CompilerKind::Msvc && out_bin.extension().is_none() {
        out_bin.set_extension("exe");
    }
    if let Some(parent) = out_bin.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "no se pudo crear directorio de salida '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }

    let bin_usage = if algo.params.is_empty() {
        out_bin.display().to_string()
    } else {
        let a: Vec<String> = algo
            .params
            .iter()
            .map(|p| format!("<{}:{}>", p.name, format_type(&p.ty)))
            .collect();
        format!("{} {}", out_bin.display(), a.join(" "))
    };

    let main_code = generate_wrapper_main_cpp(
        algo,
        "kernel.hpp",
        opts.namespace.as_deref(),
        false,
        &bin_usage,
    );

    fs::write(&hpp_path, &hpp_code)
        .map_err(|e| format!("error escribiendo '{}': {}", hpp_path.display(), e))?;
    fs::write(&main_cpp_path, &main_code)
        .map_err(|e| format!("error escribiendo '{}': {}", main_cpp_path.display(), e))?;

    if let Err(err) = invoke_cpp_compiler(
        &compiler,
        &temp_dir,
        &runtime_dir,
        &main_cpp_path,
        &out_bin,
        opts.verbose,
    ) {
        // En fallo de compilación preservamos el temp dir para depuración
        return Err(err);
    }

    if opts.keep_temp {
        eprintln!("[graftc] archivos temporales en: {}", temp_dir.display());
    } else {
        cleanup_temp_dir_best_effort(&temp_dir);
    }

    Ok(out_bin)
}

/// Ejecuta `graftc run`: compila a temporal, ejecuta con `prog_args` y retorna el exit code.
pub fn execute_run(program: &Program, opts: &RunOptions) -> Result<i32, String> {
    let algo = select_algo(program, opts.algo.as_deref())?;
    validate_runnable_signature(algo)?;
    validate_cli_args(&opts.input_path, algo, &opts.prog_args)?;

    let hpp_code = compile_program_cpp_ns(
        program,
        opts.schedule.as_deref(),
        opts.namespace.as_deref(),
    )
    .map_err(|e| format!("{}: {}", opts.input_path.display(), e))?;

    let runtime_dir = find_runtime_dir()?;
    let compiler = detect_cpp_compiler()?;
    let temp_dir = make_unique_temp_dir("run")?;

    let hpp_path = temp_dir.join("kernel.hpp");
    let main_cpp_path = temp_dir.join("main.cpp");
    let bin_name = if cfg!(windows) { "graft_run.exe" } else { "graft_run" };
    let out_bin = temp_dir.join(bin_name);

    let run_usage = format_usage_example(&opts.input_path, algo);
    let main_code = generate_wrapper_main_cpp(
        algo,
        "kernel.hpp",
        opts.namespace.as_deref(),
        opts.measure_time,
        &run_usage,
    );

    fs::write(&hpp_path, &hpp_code)
        .map_err(|e| format!("error escribiendo '{}': {}", hpp_path.display(), e))?;
    fs::write(&main_cpp_path, &main_code)
        .map_err(|e| format!("error escribiendo '{}': {}", main_cpp_path.display(), e))?;

    if let Err(err) = invoke_cpp_compiler(
        &compiler,
        &temp_dir,
        &runtime_dir,
        &main_cpp_path,
        &out_bin,
        opts.verbose,
    ) {
        return Err(err);
    }

    let status = Command::new(&out_bin)
        .args(&opts.prog_args)
        .status()
        .map_err(|e| format!("error ejecutando binario '{}': {}", out_bin.display(), e))?;

    let exit_code = status.code().unwrap_or(1);

    if exit_code != 0 {
        let hex = exit_code as u32;
        let hint = match hex {
            0xC0000409 => " (fast-fail / abort / stack buffer overrun)",
            0xC0000005 => " (access violation / segfault)",
            0xC00000FD => " (stack overflow)",
            137 => " (out of memory / error de reserva)",
            _ => "",
        };
        eprintln!(
            "[graftc] el proceso terminó con código de error {} (0x{:08X}){}",
            exit_code, hex, hint
        );
    }

    if opts.keep_temp {
        eprintln!("[graftc] archivos temporales en: {}", temp_dir.display());
    } else {
        cleanup_temp_dir_best_effort(&temp_dir);
    }

    Ok(exit_code)
}
