#!/usr/bin/env bash
# Host unit test for SegmentWeightPipeline cross-call prefetch (H3-V6).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
SDCPP_DIR=""
while [ $# -gt 0 ]; do
    case "$1" in
        --sdcpp-dir) SDCPP_DIR="$2"; shift 2 ;;
        *) echo "ERROR: unknown argument $1" >&2; exit 1 ;;
    esac
done
if [ -z "$SDCPP_DIR" ]; then
    SDCPP_DIR="${SDCPP_DIR:-$REPO_ROOT/.sdcpp-src}"
fi
if [ ! -f "$SDCPP_DIR/src/core/segment_weight_pipeline.cpp" ]; then
    echo "ERROR: sdcpp tree not found at $SDCPP_DIR" >&2
    exit 1
fi
TMP=$(mktemp -d "${TMPDIR:-/tmp}/h3-v6-pipeline-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
g++ -std=c++17 -O1 -pthread -DNDEBUG \
    -I "$SDCPP_DIR/include" -I "$SDCPP_DIR/src" -I "$SDCPP_DIR/ggml/include" -I "$SDCPP_DIR/ggml/src" \
    "$HERE/test_h3_v6_segment_pipeline.cpp" "$SDCPP_DIR/src/core/segment_weight_pipeline.cpp" \
    -o "$TMP/test_v6_pipeline"
"$TMP/test_v6_pipeline" | tee "$TMP/out.txt"
grep -q "ALL TESTS PASSED" "$TMP/out.txt"
SD_SEGMENT_CROSS_CALL_PREFETCH=0 "$TMP/test_v6_pipeline" --expect-disabled | tee "$TMP/out_disabled.txt"
grep -q "PASS" "$TMP/out_disabled.txt"
SD_SEGMENT_CROSS_CALL_PREFETCH=0 "$TMP/test_v6_pipeline" | tee "$TMP/out_env0.txt"
grep -q "PASS" "$TMP/out_env0.txt"
echo "PASS: test_h3_v6_segment_pipeline"
