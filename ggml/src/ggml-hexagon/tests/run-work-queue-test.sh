#!/usr/bin/env bash
# Reproduce a worker delayed across a change in the number of HVX tasks.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-work-queue.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# test-work-queue.c provides the minimal host equivalents of QuRT calls.
touch "$TMP/qurt.h" "$TMP/qurt_hvx.h" "$TMP/HAP_farf.h"
"${CC:-cc}" -std=c11 -O2 -pthread -Wall -Wextra -Werror \
    -I "$TMP" "$HERE/test-work-queue.c" -o "$TMP/test-work-queue"
timeout 15 "$TMP/test-work-queue"
