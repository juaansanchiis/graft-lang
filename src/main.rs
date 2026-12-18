use graftc::codegen_cpp::compile_program_cpp_ns;
use graftc::ir::analyze_algo;
use graftc::parser::parse_source;
use graftc::schedule_check::check_and_resolve_schedule;
use graftc::ast::TopItem;
use std::env;
use std::fs;
use std::process;

fn print_usage() {
    eprintln!("Uso:");
    eprintln!("  graftc check <archivo.grf> [--schedule <Nombre>]");
    eprintln!("  graftc ast <archivo.grf>");
    eprintln!("  graftc emit-cpp <archivo.grf> [--schedule <Nombre>] [--namespace <ns>] [-o out.hpp]");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        print_usage();
        process::exit(2);
    }

    let cmd = args[1].as_str();
    let input_path = &args[2];

    let mut schedule_name: Option<String> = None;
    let mut namespace_name: Option<String> = None;
    let mut out_path: Option<String> = None;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--schedule" | "-s" if i + 1 < args.len() => {
                schedule_name = Some(args[i + 1].clone());
                i += 2;
            }
            "--namespace" | "-n" if i + 1 < args.len() => {
                namespace_name = Some(args[i + 1].clone());
                i += 2;
            }
            "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("opción desconocida '{}'", other);
                print_usage();
                process::exit(2);
            }
        }
    }

    let source = match fs::read_to_string(input_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error leyendo '{}': {}", input_path, e);
            process::exit(1);
        }
    };

    let program = match parse_source(&source) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}: {}", input_path, e);
            process::exit(1);
        }
    };

    match cmd {
        "check" => {
            let algos: Vec<_> = program
                .items
                .iter()
                .filter_map(|it| match it {
                    TopItem::Algo(a) => Some(a),
                    _ => None,
                })
                .collect();
            let scheds: Vec<_> = program
                .items
                .iter()
                .filter_map(|it| match it {
                    TopItem::Schedule(s) => Some(s),
                    _ => None,
                })
                .collect();

            for algo in &algos {
                let analysis = match analyze_algo(algo) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!("{}: {}", input_path, e);
                        process::exit(1);
                    }
                };
                for sc in scheds.iter().filter(|s| s.target_algo == algo.name) {
                    if let Some(ref want) = schedule_name {
                        if &sc.name != want {
                            continue;
                        }
                    }
                    if let Err(e) = check_and_resolve_schedule(&analysis, sc) {
                        eprintln!("{}: {}", input_path, e);
                        process::exit(1);
                    }
                }
            }
            println!(
                "OK: {} ({} algos, {} schedules verificados por Safety Checker)",
                input_path,
                algos.len(),
                scheds.len()
            );
        }
        "ast" => {
            println!("{:#?}", program);
        }
        "emit-cpp" => {
            let cpp = match compile_program_cpp_ns(
                &program,
                schedule_name.as_deref(),
                namespace_name.as_deref(),
            ) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("{}: {}", input_path, e);
                    process::exit(1);
                }
            };
            if let Some(path) = out_path {
                if let Err(e) = fs::write(&path, &cpp) {
                    eprintln!("error escribiendo '{}': {}", path, e);
                    process::exit(1);
                }
                println!("Emitido C++17+OpenMP en {}", path);
            } else {
                print!("{}", cpp);
            }
        }
        other => {
            eprintln!("subcomando desconocido '{}'", other);
            print_usage();
            process::exit(2);
        }
    }
}
