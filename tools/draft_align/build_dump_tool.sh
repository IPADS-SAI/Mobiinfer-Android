#!/bin/sh
# Build the fast hidden-state and top-K logit dumper (dump_dflash_data_fast)
# against an existing CMake build directory of this repository.
#
# Usage:
#   tools/draft_align/build_dump_tool.sh <repo-root> <build-dir> [output-bin]
#
# Example (CUDA or CPU host build):
#   cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
#   cmake --build build-cuda --target llama llama-server llama-quantize -j$(nproc)
#   tools/draft_align/build_dump_tool.sh . build-cuda
set -eu

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    cat <<'EOF'
Usage: build_dump_tool.sh <repo-root> <build-dir> [output-bin]

Compiles tools/draft_align/dump_dflash_data_fast.cpp against <build-dir>/bin/libllama.so.

Arguments:
  <repo-root>   Path to the MobiInfer-Android repository root
  <build-dir>   CMake build directory containing bin/libllama.so (and libggml*.so)
  [output-bin]  Output executable path (default: <build-dir>/bin/dump_dflash_data_fast)

Environment:
  CXX           C++ compiler (default: g++)
EOF
    exit 0
fi

root=${1:?usage: $0 <repo-root> <build-dir> [output-bin]}
build=${2:?usage: $0 <repo-root> <build-dir> [output-bin]}

root=$(cd "$root" && pwd)
build=$(cd "$build" && pwd)
lib_dir="$build/bin"
out=${3:-"$lib_dir/dump_dflash_data_fast"}

if [ ! -f "$lib_dir/libllama.so" ]; then
    echo "error: $lib_dir/libllama.so not found; build target 'llama' in $build first." >&2
    exit 1
fi

out_dir=$(dirname "$out")
mkdir -p "$out_dir"

cxx=${CXX:-g++}
"$cxx" -O3 -std=c++17 -fopenmp \
    -I "$root/include" \
    -I "$root/src" \
    -I "$root/ggml/include" \
    "$root/tools/draft_align/dump_dflash_data_fast.cpp" \
    -o "$out" \
    -L "$lib_dir" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$lib_dir" -Wl,-rpath,'$ORIGIN' \
    -lpthread

echo "built $out"
