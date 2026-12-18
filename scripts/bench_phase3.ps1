# Script reproducible de compilación y benchmarks de Fase 3 para host Windows x86-64
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path build | Out-Null

Write-Host "[1/5] Compilando graftc (release)..."
cargo build --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/5] Emitiendo kernels Fase 3 (AutoLayout/BitMatrix, Fusion, L2 Tiling, AVX2)..."
.\target\release\graftc.exe check examples/bfs_hello.grf
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\target\release\graftc.exe check examples/pagerank.grf
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\target\release\graftc.exe emit-cpp examples/bfs_hello.grf --schedule HybridBFS -o build/bfs_p3_gen.hpp
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\target\release\graftc.exe emit-cpp examples/pagerank.grf --schedule FusedPullPR -o build/pr_fused_gen.hpp
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\target\release\graftc.exe emit-cpp examples/pagerank.grf --schedule CacheTiledPR --namespace tiled -o build/pr_tiled_gen.hpp
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/5] Compilando Graft + Referencia C++17 (MSVC /O2 /Ob3 /arch:AVX2 /openmp:llvm)..."
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$libompDll = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Redist\MSVC\14.29.30133\debug_nonredist\x64\Microsoft.VC142.OpenMP.LLVM\libomp140.x86_64.dll"
if (Test-Path $libompDll) {
    Copy-Item -Force $libompDll build\libomp140.x86_64.dll
}
cmd /c "`"$vcvars`" >nul && cl /nologo /std:c++17 /O2 /Ob3 /arch:AVX2 /openmp:llvm /GR- /DNDEBUG /W3 /wd4530 /Ibuild /Iruntime bench\bench_p3_cpp.cpp /Fo:build\bench_p3_cpp.obj /Fe:build\bench_p3_cpp.exe"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/5] Compilando Referencia Rust 2021 (ThreadPool persistente, -C opt-level=3 -C target-cpu=native)..."
rustc --edition 2021 -C opt-level=3 -C target-cpu=native bench/ref_rust_p3.rs -o build/bench_p3_rust.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[5/5] Ejecutando benchmarks Fase 3 (OMP_NUM_THREADS=8)..."
$env:OMP_NUM_THREADS = "8"
.\build\bench_p3_cpp.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ""
.\build\bench_p3_rust.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
