#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
build_dir="${BUILD_DIR:-$repo_root/build-resize-bm}"


cmake -S "$repo_root" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=ON \
    -DLLAMA_CURL=ON \
    -DCMAKE_C_FLAGS="-O3" \
    -DCMAKE_CXX_FLAGS="-O3" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

cmake --build "$build_dir" --target llama-server -j"$(nproc)"

# let clangd resolve includes (clears spurious editor diagnostics)
ln -sf "$build_dir/compile_commands.json" "$repo_root/compile_commands.json"

echo "built: $build_dir/bin/llama-server"
