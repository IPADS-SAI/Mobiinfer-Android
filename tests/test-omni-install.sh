#!/usr/bin/env bash
# Compile a Linux client against a shared installation without any source includes.
set -euo pipefail
prefix=$(realpath "${1:?Usage: test-omni-install.sh INSTALL_PREFIX}")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

cat > "$tmp/client.cpp" <<'CPP'
#include <omni.h>

int main() {
    omni_prepare_for_reuse(nullptr);
}
CPP

"${CXX:-c++}" -std=c++17 -I"$prefix/include" "$tmp/client.cpp" \
    -L"$prefix/lib" -Wl,-rpath-link,"$prefix/lib" -lomni -o "$tmp/client"
LD_LIBRARY_PATH="$prefix/lib" LD_BIND_NOW=1 "$tmp/client"
