#!/usr/bin/env bash
# Script reproducible de compilación y benchmark para Linux x86-64 (target primario)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p build

echo "[1/5] Compilando graftc (release)..."
cargo build --release

echo "[2/5] Emitiendo C++17 + OpenMP desde fuentes .grf..."
./target/release/graftc check examples/bfs_hello.grf
./target/release/graftc check examples/pagerank.grf
./target/release/graftc emit-cpp examples/bfs_hello.grf --schedule HybridBFS -o build/bfs_gen.hpp
./target/release/graftc emit-cpp examples/pagerank.grf --schedule FusedPullPR -o build/pagerank_gen.hpp

CXX="${CXX:-g++}"
echo "[3/5] Compilando Graft + Referencia C++17 con $CXX -O3 -march=native -fopenmp..."
"$CXX" -std=c++17 -O3 -march=native -fopenmp -fno-exceptions -fno-rtti -DNDEBUG \
    -Ibuild -Iruntime bench/bench_cpp.cpp -o build/bench_cpp

echo "[4/5] Compilando Referencia Rust 2021 con -C opt-level=3 -C target-cpu=native..."
rustc --edition 2021 -C opt-level=3 -C target-cpu=native bench/ref_rust.rs -o build/bench_rust

echo "[5/5] Ejecutando benchmarks (OMP_NUM_THREADS=${OMP_NUM_THREADS:-8})..."
OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" ./build/bench_cpp
echo ""
./build/bench_rust
