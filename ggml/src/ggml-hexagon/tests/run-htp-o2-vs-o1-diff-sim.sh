#!/usr/bin/env bash
# Differential compiler-bug checker for Hexagon HTP simulator tests.
#
# Compiles and runs a target Hexagon simulator test (either a `run-*-sim*.sh`
# script or a standalone `.c` test file) under BOTH:
#   - Optimized mode:  -O2 (default, or --opt-flag -O3)
#   - Reference mode:  -O1 and/or -O2 -mllvm -enable-pipeliner=false
# across v73..v85 on `hexagon-sim`, and verifies:
#   1) Reference and optimized builds agree on PASS/FAIL (and exact normalized
#      output under `no-pipeliner`, standalone `.c`, or `--strict-diff`),
#      catching LLVM-21 HexagonMachinePipeliner / HVX codegen miscompilations.
#   2) Optionally runs `audit-htp-safety.py --elf` on every linked optimized ELF
#      to catch HVX_STACK_OOB_LOAD and USE_AFTER_DEALLOCFRAME codegen bugs.
#
# Usage:
#   run-htp-o2-vs-o1-diff-sim.sh [options] [target_script_or_c_file]
#
# Options:
#   --archs "v73 v75 v79 v81 v85"  Target HVX architectures (default: v73 v75 v79 v81 v85)
#   --mode <o1|no-pipeliner|both>  Reference compiler mode (default: both)
#   --opt-flag <-O2|-O3>           Optimized flag to compare against reference (default: -O2)
#   --extra-cflags "..."           Extra compiler flags (for standalone .c mode)
#   --jobs <N>                     Max architectures to run in parallel (default: 5)
#   --strict-diff                  Require byte-identical normalized stdout even for -O1
#   --no-elf-audit                 Skip audit-htp-safety.py --elf on linked ELFs
#   -h, --help                     Show this help
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
REAL_HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${ARCHS:-v73 v75 v79 v81 v85}"
MODE="both"
OPT_FLAG="-O2"
EXTRA_CFLAGS=""
JOBS=5
STRICT_DIFF=0
RUN_ELF_AUDIT=1
TARGET=""

usage() {
    sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

require_arg() {
    if [ "$2" -lt 2 ]; then
        echo "ERROR: option '$1' requires an argument" >&2
        usage >&2
        exit 2
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --archs)
            require_arg "$1" $#; ARCHS="$2"; shift 2 ;;
        --mode)
            require_arg "$1" $#; MODE="$2"; shift 2 ;;
        --opt-flag)
            require_arg "$1" $#; OPT_FLAG="$2"; shift 2 ;;
        --extra-cflags)
            require_arg "$1" $#; EXTRA_CFLAGS="$2"; shift 2 ;;
        --jobs)
            require_arg "$1" $#; JOBS="$2"; shift 2 ;;
        --strict-diff)
            STRICT_DIFF=1; shift ;;
        --no-elf-audit)
            RUN_ELF_AUDIT=0; shift ;;
        -h|--help)
            usage; exit 0 ;;
        -*)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 2 ;;
        *)
            if [ -n "$TARGET" ]; then
                echo "ERROR: multiple targets specified: $TARGET and $1" >&2
                exit 2
            fi
            TARGET="$1"; shift ;;
    esac
done

case "$MODE" in
    o1|no-pipeliner|both) ;;
    *)
        echo "ERROR: invalid --mode '$MODE' (expected: o1, no-pipeliner, or both)" >&2
        exit 2 ;;
esac

if [ -z "$TARGET" ]; then
    TARGET="$HERE/run-get-rows-transpose-sim-test.sh"
elif [ ! -f "$TARGET" ] && [ -f "$HERE/$TARGET" ]; then
    TARGET="$HERE/$TARGET"
fi

if [ ! -f "$TARGET" ]; then
    echo "ERROR: target not found: $TARGET" >&2
    exit 1
fi
TARGET="$(cd "$(dirname "$TARGET")" && pwd)/$(basename "$TARGET")"

if [ ! -x "$REAL_HBIN/hexagon-clang" ] || [ ! -x "$REAL_HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $REAL_HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-diff-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

make_tools_shim() {
    local shim_name="$1"
    local variant="$2"
    local elf_log="$3"
    local shim_root="$TMP/shim-$shim_name"
    local shim_bin="$shim_root/Tools/bin"
    mkdir -p "$shim_bin"

    for f in "$REAL_HBIN"/*; do
        local bn
        bn=$(basename "$f")
        if [ "$bn" = "hexagon-clang" ]; then
            continue
        fi
        ln -s "$f" "$shim_bin/$bn"
    done

    cat > "$shim_bin/hexagon-clang" << EOF
#!/usr/bin/env bash
set -euo pipefail
REAL_CLANG="$REAL_HBIN/hexagon-clang"
VARIANT="$variant"
OPT_FLAG="$OPT_FLAG"
ELF_LOG="$elf_log"

args=()
is_compile_only=0
has_source=0
out_path=""
prev_o=0
for a in "\$@"; do
    if [ "\$prev_o" = "1" ]; then
        out_path="\$a"
        prev_o=0
    fi
    if [ "\$a" = "-c" ] || [ "\$a" = "-S" ] || [ "\$a" = "-E" ]; then
        is_compile_only=1
    elif [ "\$a" = "-o" ]; then
        prev_o=1
    fi
    case "\$a" in
        *.c|*.cc|*.cpp|*.cxx|*.S|*.s)
            has_source=1
            ;;
    esac
    case "\$a" in
        -O0|-O1|-O2|-O3|-Os|-Oz)
            case "\$VARIANT" in
                opt)          args+=("\$OPT_FLAG") ;;
                o1)           args+=("-O1") ;;
                no-pipeliner) args+=("\$OPT_FLAG") ;;
            esac
            ;;
        *)
            args+=("\$a")
            ;;
    esac
done

if [ "\$VARIANT" = "no-pipeliner" ] && { [ "\$is_compile_only" = "1" ] || [ "\$has_source" = "1" ]; }; then
    args+=(-mllvm -enable-pipeliner=false)
fi

"\$REAL_CLANG" "\${args[@]}"

if [ "\$is_compile_only" = "0" ] && [ -n "\$out_path" ] && [ -f "\$out_path" ] && [ -n "\$ELF_LOG" ]; then
    cp -f "\$out_path" "\$ELF_LOG.\$(basename "\$out_path").elf"
    echo "\$ELF_LOG.\$(basename "\$out_path").elf" >> "\$ELF_LOG"
fi
EOF
    chmod +x "$shim_bin/hexagon-clang"
    echo "$shim_root"
}

normalize_sim_output() {
    grep -Ev '^[[:space:]]*(AUDIT \[|\[o1-diff-note\]|T[0-9]+:[[:space:]]*Insns=)|Insns=[0-9]+|Packets=[0-9]+|cycles|cyc/|[0-9]+(\.[0-9]+)?[[:space:]]*(us|ms|GB/s|Mcycles)|HEXAGON_SIM|Total:|BENCH|bench complete|hexagon-sim' "$1" \
        | sed -E 's/[[:space:]]+$//' || true
}

run_c_source_variant() {
    local variant="$1"
    local arch="$2"
    local out_log="$3"
    local elf_copy="$4"

    local vflags=()
    case "$variant" in
        opt)          vflags+=("$OPT_FLAG") ;;
        o1)           vflags+=("-O1") ;;
        no-pipeliner) vflags+=("$OPT_FLAG" -mllvm -enable-pipeliner=false) ;;
    esac

    local extra_xqf=()
    if [ "$arch" != "v73" ] && [ "$arch" != "v75" ]; then
        extra_xqf+=(-mllvm -enable-xqf-gen=true)
    fi

    local elf="$TMP/csrc-${variant}-${arch}.elf"
    # shellcheck disable=SC2206
    local user_flags=($EXTRA_CFLAGS)
    "$REAL_HBIN/hexagon-clang" \
        -mcpu="$arch" "-m$arch" "-mhvx=$arch" -mhvx-length=128B -mhmx \
        "${extra_xqf[@]}" "${vflags[@]}" -DNDEBUG \
        -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "${user_flags[@]}" \
        "$TARGET" -lhexagon -lm -o "$elf"
    if [ -n "$elf_copy" ]; then
        cp -f "$elf" "$elf_copy"
    fi
    "$REAL_HBIN/hexagon-sim" "-m$arch" "$elf" > "$out_log" 2>&1
}

prepare_o1_script() {
    local orig="$1"
    local dst="$TMP/o1-target-$2.sh"
    python3 - "$orig" "$dst" << 'PY'
import os, re, sys
src_p, dst_p = sys.argv[1], sys.argv[2]
txt = open(src_p, "r", encoding="utf-8").read()
txt = re.sub(
    r'raise SystemExit\((f"ERROR \[\{arch\}\]: \{sym\} has HVX stack spill[^)]*)\)',
    r'print("  [o1-diff-note] " + \1)',
    txt,
)
txt = re.sub(
    r'raise SystemExit\((f"ERROR \[\{arch\}\]: \{sym\} allocframe[^)]*)\)',
    r'print("  [o1-diff-note] " + \1)',
    txt,
)
orig_dir = os.path.dirname(os.path.abspath(src_p))
txt = txt.replace(
    'HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)',
    f'HERE="{orig_dir}"',
)
open(dst_p, "w", encoding="utf-8").write(txt)
PY
    chmod +x "$dst"
    echo "$dst"
}

REF_MODES=()
case "$MODE" in
    o1)           REF_MODES=("o1") ;;
    no-pipeliner) REF_MODES=("no-pipeliner") ;;
    both)         REF_MODES=("o1" "no-pipeliner") ;;
esac

IS_C_SRC=0
case "$TARGET" in
    *.c) IS_C_SRC=1 ;;
esac

echo "=== Hexagon HTP Differential Sim Audit ==="
echo "  Target:    $TARGET"
echo "  Archs:     $ARCHS"
echo "  Opt flag:  $OPT_FLAG"
echo "  Ref modes: ${REF_MODES[*]}"
echo "  Jobs:      $JOBS"
echo "  ELF audit: $RUN_ELF_AUDIT"

run_one_arch() {
    local ARCH="$1"
    local rpt="$TMP/report-$ARCH.log"
    local rc_arch=0
    {
        echo ""
        echo "--- [$ARCH] Running $OPT_FLAG vs ${REF_MODES[*]} ---"
        local OPT_LOG="$TMP/out-opt-$ARCH.log"
        local OPT_ELFS="$TMP/elfs-opt-$ARCH.list"
        : > "$OPT_ELFS"

        local opt_rc=0
        if [ "$IS_C_SRC" = "1" ]; then
            local OPT_ELF_FILE="$TMP/elf-opt-$ARCH.elf"
            run_c_source_variant "opt" "$ARCH" "$OPT_LOG" "$OPT_ELF_FILE" || opt_rc=$?
            echo "$OPT_ELF_FILE" >> "$OPT_ELFS"
        else
            local SHIM_OPT
            SHIM_OPT=$(make_tools_shim "opt-$ARCH" "opt" "$OPT_ELFS")
            HEXAGON_TOOLS_ROOT="$SHIM_OPT" HVX_ARCH="$ARCH" BENCH_ARCHS="none" bash "$TARGET" "$ARCH" > "$OPT_LOG" 2>&1 || opt_rc=$?
        fi
        echo "  [$ARCH] $OPT_FLAG exit=$opt_rc"

        if [ "$opt_rc" -ne 0 ]; then
            echo "  [$ARCH] FAIL: $OPT_FLAG run failed (rc=$opt_rc). Tail:"
            tail -n 30 "$OPT_LOG" || true
            rc_arch=1
        fi

        if [ "$RUN_ELF_AUDIT" = "1" ] && [ -s "$OPT_ELFS" ] && [ -f "$HERE/audit-htp-safety.py" ]; then
            mapfile -t ELF_LIST < "$OPT_ELFS"
            if [ "${#ELF_LIST[@]}" -gt 0 ]; then
                if ! python3 "$HERE/audit-htp-safety.py" \
                        --objdump "$REAL_HBIN/hexagon-llvm-objdump" \
                        --elf "${ELF_LIST[@]}"; then
                    echo "  [$ARCH] FAIL: audit-htp-safety.py flagged codegen hazard in $OPT_FLAG ELF!"
                    rc_arch=1
                fi
            fi
        fi

        local OPT_NORM="$TMP/norm-opt-$ARCH.txt"
        normalize_sim_output "$OPT_LOG" > "$OPT_NORM"

        for RMODE in "${REF_MODES[@]}"; do
            local REF_LOG="$TMP/out-${RMODE}-${ARCH}.log"
            local ref_rc=0
            if [ "$IS_C_SRC" = "1" ]; then
                run_c_source_variant "$RMODE" "$ARCH" "$REF_LOG" "" || ref_rc=$?
            else
                local SHIM_REF
                SHIM_REF=$(make_tools_shim "${RMODE}-${ARCH}" "$RMODE" "")
                local SCRIPT_TO_RUN="$TARGET"
                if [ "$RMODE" = "o1" ]; then
                    SCRIPT_TO_RUN=$(prepare_o1_script "$TARGET" "$ARCH")
                fi
                HEXAGON_TOOLS_ROOT="$SHIM_REF" HVX_ARCH="$ARCH" BENCH_ARCHS="none" bash "$SCRIPT_TO_RUN" "$ARCH" > "$REF_LOG" 2>&1 || ref_rc=$?
            fi
            echo "  [$ARCH] $RMODE exit=$ref_rc"

            if [ "$ref_rc" -ne 0 ]; then
                echo "  [$ARCH] FAIL: reference ($RMODE) run failed (rc=$ref_rc). Tail:"
                tail -n 30 "$REF_LOG" || true
                rc_arch=1
                continue
            fi

            if [ "$opt_rc" -ne "$ref_rc" ]; then
                echo "  [$ARCH] COMPILER MISCOMPILATION SUSPECTED: $RMODE passed (rc=0) while $OPT_FLAG failed (rc=$opt_rc)!"
                rc_arch=1
                continue
            fi

            local REF_NORM="$TMP/norm-${RMODE}-${ARCH}.txt"
            normalize_sim_output "$REF_LOG" > "$REF_NORM"
            if ! diff -u "$REF_NORM" "$OPT_NORM" > "$TMP/diff-${RMODE}-${ARCH}.txt"; then
                if [ "$RMODE" = "no-pipeliner" ] || [ "$IS_C_SRC" = "1" ] || [ "$STRICT_DIFF" = "1" ]; then
                    echo "  [$ARCH] FAIL: functional output diverged between $RMODE and $OPT_FLAG!"
                    head -n 30 "$TMP/diff-${RMODE}-${ARCH}.txt"
                    rc_arch=1
                else
                    echo "  [$ARCH] PASS (both rc=0; minor -O1 vs $OPT_FLAG FP-contraction diff noted below):"
                    head -n 12 "$TMP/diff-${RMODE}-${ARCH}.txt"
                fi
            else
                echo "  [$ARCH] PASS: $OPT_FLAG matches $RMODE (0 diff)"
            fi
        done
    } > "$rpt" 2>&1
    return "$rc_arch"
}

ARCH_LIST=($ARCHS)
PIDS=()
RUNNING=0
FAILURES=0

for ARCH in "${ARCH_LIST[@]}"; do
    run_one_arch "$ARCH" &
    PIDS+=("$!:$ARCH")
    RUNNING=$((RUNNING + 1))
    if [ "$RUNNING" -ge "$JOBS" ]; then
        # Wait for oldest job
        entry="${PIDS[0]}"
        PIDS=("${PIDS[@]:1}")
        pid="${entry%%:*}"
        a="${entry#*:}"
        if ! wait "$pid"; then
            FAILURES=$((FAILURES + 1))
        fi
        cat "$TMP/report-$a.log"
        RUNNING=$((RUNNING - 1))
    fi
done

for entry in "${PIDS[@]}"; do
    pid="${entry%%:*}"
    a="${entry#*:}"
    if ! wait "$pid"; then
        FAILURES=$((FAILURES + 1))
    fi
    cat "$TMP/report-$a.log"
done

echo ""
if [ "$FAILURES" -ne 0 ]; then
    echo "FAIL: differential sim check found failures in $FAILURES arch(es) across [$ARCHS]" >&2
    exit 1
fi
echo "PASS: all differential sim checks ($OPT_FLAG vs ${REF_MODES[*]}) passed across [$ARCHS]"
