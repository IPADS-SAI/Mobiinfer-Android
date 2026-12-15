#!/usr/bin/env bash
# Linux shared installs. Use the same compiler, target and build options for both.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 BASELINE_PREFIX CANDIDATE_PREFIX" >&2
    exit 2
fi
export LC_ALL=C
unset LD_PRELOAD LD_LIBRARY_PATH
here=$(cd "$(dirname "$0")" && pwd)
old=$(realpath "$1")
new=$(realpath "$2")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

build() {
    local prefix=$1 output=$2
    local flags=(-std=c11 -I"$prefix/include" -L"$prefix/lib" -Wl,-rpath-link,"$prefix/lib")
    "${CC:-cc}" "${flags[@]}" "$here/test-c.c" -lllama -o "$tmp/$output-llama"
    "${CC:-cc}" "${flags[@]}" "$here/test-mtmd-c-api.c" -lmtmd -o "$tmp/$output-mtmd"
}

run() {
    local prefix=$1 client=$2 library=$3
    shift 3
    local exe="$tmp/$client-$library"
    local soname="lib$library.so"
    local loaded
    loaded=$(LD_LIBRARY_PATH="$prefix/lib" ldd "$exe" | awk -v lib="$soname" 'index($1, lib) == 1 {print $3}')
    if [[ ! "$loaded" -ef "$prefix/lib/$soname" ]]; then
        echo "Expected $prefix/lib/$soname, loaded $loaded" >&2
        exit 1
    fi
    echo "$client client using $loaded" >&2
    LD_BIND_NOW=1 LD_LIBRARY_PATH="$prefix/lib" "$exe" "$@"
}

symbols() {
    nm -D --defined-only "$1/lib/lib$2.so" | awk -v name="$2" 'index($3, name "_") == 1 {print $3}' | sort -u
}

build "$old" old
build "$new" new
for library in llama mtmd; do
    symbols "$old" "$library" > "$tmp/original"
    symbols "$new" "$library" > "$tmp/current"
    test -s "$tmp/original"
    comm -23 "$tmp/original" "$tmp/current" > "$tmp/missing"
    if [[ -s "$tmp/missing" ]]; then
        echo "Missing $library symbols" >&2
        cat "$tmp/missing" >&2
        exit 1
    fi
    args=()
    if [[ "$library" == llama ]]; then args+=("$here/../models/ggml-vocab-llama-spm.gguf"); fi
    run "$old" old "$library" "${args[@]}" > "$tmp/base"
    run "$new" old "$library" "${args[@]}" > "$tmp/swap"
    run "$new" new "$library" "${args[@]}" > "$tmp/rebuild"
    diff -u "$tmp/base" "$tmp/swap"
    diff -u "$tmp/base" "$tmp/rebuild"
    echo "$library: $(wc -l < "$tmp/original") symbols retained, both clients match"
done
