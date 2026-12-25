#!/usr/bin/env bash
# Unified deterministic regression & benchmark entrypoint for MobiInfer.
#
# Tiers:
#   L0  Offline Fast Gate (host C++ CTests, Android JVM unit tests, offline
#       coexistence / KV-first pressure / bench utility suites). No phone needed.
#   L1  HTP ABI & ELF Gate (AP/DSP wire-contract C11/C++17 check + 5-arch
#       Full-LTO HTP skel disassembly audit: cur_qf32, XQF32, HVX-PRED-SPILL,
#       and qf16 #0x5082 checks).
#   L2  Device Elastic Pressure Gate (wraps bench/kv_first_pressure_bench.py:
#       4-scenario elastic scaling + 10x NORMAL<->CRITICAL oscillation stress).
#   L3  Device Foreground Coexistence Gate (wraps bench/coexistence/run_mobiinfer.py:
#       5 synthetic foreground workloads incl. 04_heavy_3d_game, ABBA paired).
#
# Portable standard Linux/CMake/Gradle/Python script; zero site-specific tooling.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

# Curated offline host CTest regex (zero network/model downloads).
DEFAULT_CTEST_REGEX='^test-(chat$|moe-|kv-|qwen4-|qwen35-|minicpm5-moe|paged-kv-|server-|htp-|opbuf-|hexagon-|context-runtime-config|sched-graph-cache|chunk-pager-|spec-|gdn-|sampling-248k-fast|dspark-shortlist|perf-timer-mid-decode-sync|android-env-guard|load-mode-params|quant-int64-offsets)'

TIERS=""
DRY_RUN=0
JSON_OUT=""
BUILD_DIR="$REPO_ROOT/build-regression-host"
CONFIGURE_HOST=0
CTEST_REGEX="$DEFAULT_CTEST_REGEX"
BUILD_JOBS="${JOBS:-4}"
SKIP_CPP=0
SKIP_ANDROID=0
SKIP_PYTHON=0

HTP_LIB_DIR="$REPO_ROOT/Android-App/MobiInfer-Android/app/src/main/jniLibs/arm64-v8a"
HTP_ARCHS="v73,v75,v79,v81,v85"
OBJDUMP_BIN=""

SERIAL="${ANDROID_SERIAL:-}"
ADB_PORT="${ANDROID_ADB_SERVER_PORT:-5037}"
OUT_DIR=""

# L2 (KV-first elastic pressure) options
L2_ARM="B"
L2_ARM_LABEL="B_kv_first"
L2_MODEL="qwen4-35b-a3b-q2k"
L2_KV_TYPE="q8_0"
L2_SCENARIOS="1,2,3,4"
L2_BENCH_BUILD_DIR="$REPO_ROOT/build-bench"
L2_WITH_UFS=0
L2_VISION_CASE=""

# L3 (Foreground coexistence) options
L3_HTP_ARCH="81"
L3_MODEL_PROFILE="${MOBI_MODEL_PROFILE:-qwen4}"
L3_DECODE_WINDOW=""
L3_TOKENS="768"
L3_DEVICE_DIR=""
L3_UFS_FILE=""
L3_MODEL_DIR=""
L3_ARM_A=""
L3_ARM_B=""
L3_ITERS_PER_MS=""

usage() {
    cat <<'EOF'
Usage: scripts/run-regression-suite.sh --tier <L0|L1|L2|L3>[,...] [options]

Required:
  --tier <tiers>           One or more comma-separated tiers: L0, L1, L2, L3

Common options:
  --dry-run                Print resolved commands and emit dry-run summary without running
  --json-out <path>        Write structured JSON report to <path>
  -h, --help               Show this help text

L0 (Offline Fast Gate) options:
  --build-dir <dir>        Host CMake build directory (default: ./build-regression-host)
  --configure-host         Configure & build matching host CTest targets if needed
  --ctest-regex <regex>    CTest -R filter regex (default: curated fast offline subset)
  --jobs <n>               Parallel jobs for host build/ctest (default: $JOBS or 4)
  --skip-cpp               Skip host C++ CTests
  --skip-android           Skip Android JVM unit tests (:app:testDebugUnitTest)
  --skip-python            Skip offline Python & bench shell tests

L1 (HTP ABI / ELF Gate) options:
  --htp-lib-dir <dir>      Directory with libggml-htp-v*.so skels
                           (default: Android-App/MobiInfer-Android/app/src/main/jniLibs/arm64-v8a)
  --htp-archs <csv>        Architectures to audit (default: v73,v75,v79,v81,v85)
  --objdump <path>         Path to hexagon-llvm-objdump (auto-detected via HEXAGON_TOOLS_ROOT/PATH)

L2 (Device Elastic Pressure Gate) & L3 (Device Coexistence Gate) options:
  --serial <serial>        ADB device serial (default: $ANDROID_SERIAL)
  --adb-port <port>        ADB server port (default: ${ANDROID_ADB_SERVER_PORT:-5037})
  --out-dir <dir>          Host artifact output directory (required for L2/L3 execution)
  --kv-arm <A|B>           L2 arm selector (default: B)
  --kv-arm-label <label>   L2 arm label (default: B_kv_first)
  --kv-model <id>          L2 model identifier (default: qwen4-35b-a3b-q2k)
  --kv-type <q8_0|f16>     L2 KV cache type (default: q8_0)
  --scenarios <csv>        L2 scenario list (default: 1,2,3,4)
  --bench-build-dir <dir>  L2 ARM64 bench binaries dir (default: ./build-bench)
  --vision-only            Run only the L2 Local API image regression on a dedicated
                           installation (ANDROID_TEST_PACKAGE defaults to com.mobiinfer.demo.test)
  --vision-recovery-only   Run only the L2 unreadable image and over-context recovery regression
  --vision-long-only       Run only the L2 Qwen4 Q4_0 long history and four-image regression
  --with-ufs-bench         Also run L2 cold-UFS microbenchmark before e2e
  --htp-arch <num>         L3 Hexagon HTP arch suffix (default: 81)
  --model-profile <name>   L3 mobiinfer_cli.sh profile: minicpm47|qwen4 (default: qwen4)
  --decode-window <int>    L3 optional LLAMA_MOE_DECODE_WINDOW override
  --tokens <int>           L3 fixed generation tokens per CLI arm (default: 768)
  --device-dir <path>      L3 device workspace with replayer, launcher, templates/
  --ufs-file <path>        L3 device read-only UFS target file
  --model-dir <path>       L3 device model bundle directory
  --arm-a <path>           L3 device baseline runtime directory
  --arm-b <path>           L3 device candidate runtime directory
  --iters-per-ms <float>   L3 optional calibration reuse from A/A
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)            TIERS="${2:-}"; shift 2 ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --json-out)        JSON_OUT="${2:-}"; shift 2 ;;
        --build-dir)       BUILD_DIR="${2:-}"; shift 2 ;;
        --configure-host)  CONFIGURE_HOST=1; shift ;;
        --ctest-regex)     CTEST_REGEX="${2:-}"; shift 2 ;;
        --jobs)            BUILD_JOBS="${2:-}"; shift 2 ;;
        --skip-cpp)        SKIP_CPP=1; shift ;;
        --skip-android)    SKIP_ANDROID=1; shift ;;
        --skip-python)     SKIP_PYTHON=1; shift ;;
        --htp-lib-dir)     HTP_LIB_DIR="${2:-}"; shift 2 ;;
        --htp-archs)       HTP_ARCHS="${2:-}"; shift 2 ;;
        --objdump)         OBJDUMP_BIN="${2:-}"; shift 2 ;;
        --serial)          SERIAL="${2:-}"; shift 2 ;;
        --adb-port)        ADB_PORT="${2:-}"; shift 2 ;;
        --out-dir)         OUT_DIR="${2:-}"; shift 2 ;;
        --kv-arm)          L2_ARM="${2:-}"; shift 2 ;;
        --kv-arm-label)    L2_ARM_LABEL="${2:-}"; shift 2 ;;
        --kv-model)        L2_MODEL="${2:-}"; shift 2 ;;
        --kv-type)         L2_KV_TYPE="${2:-}"; shift 2 ;;
        --scenarios)       L2_SCENARIOS="${2:-}"; shift 2 ;;
        --bench-build-dir) L2_BENCH_BUILD_DIR="${2:-}"; shift 2 ;;
        --with-ufs-bench)  L2_WITH_UFS=1; shift ;;
        --vision-only)     L2_VISION_CASE=short; shift ;;
        --vision-long-only) L2_VISION_CASE=long; shift ;;
        --vision-recovery-only) L2_VISION_CASE=recovery; shift ;;
        --htp-arch)        L3_HTP_ARCH="${2:-}"; shift 2 ;;
        --model-profile)   L3_MODEL_PROFILE="${2:-}"; shift 2 ;;
        --decode-window)   L3_DECODE_WINDOW="${2:-}"; shift 2 ;;
        --tokens)          L3_TOKENS="${2:-}"; shift 2 ;;
        --device-dir)      L3_DEVICE_DIR="${2:-}"; shift 2 ;;
        --ufs-file)        L3_UFS_FILE="${2:-}"; shift 2 ;;
        --model-dir)       L3_MODEL_DIR="${2:-}"; shift 2 ;;
        --arm-a)           L3_ARM_A="${2:-}"; shift 2 ;;
        --arm-b)           L3_ARM_B="${2:-}"; shift 2 ;;
        --iters-per-ms)    L3_ITERS_PER_MS="${2:-}"; shift 2 ;;
        -h|--help)         usage; exit 0 ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$TIERS" ]]; then
    echo "ERROR: --tier is required (e.g. --tier L0)" >&2
    usage >&2
    exit 2
fi

IFS=',' read -r -a TIER_LIST <<< "$TIERS"
for t in "${TIER_LIST[@]}"; do
    case "$t" in
        L0|L1|L2|L3) ;;
        *)
            echo "ERROR: unsupported tier '$t' (expected L0, L1, L2, or L3)" >&2
            exit 2
            ;;
    esac
done

RESULTS_TMP=$(mktemp "${TMPDIR:-/tmp}/mobi-reg-results.XXXXXX")
trap 'rm -f -- "$RESULTS_TMP"' EXIT

SUITE_START_NS=$(date +%s%N)
OVERALL_FAIL=0

record_result() {
    local tier="$1"
    local name="$2"
    local status="$3"
    local elapsed_s="$4"
    local cmd_str="$5"
    local note="${6:-}"
    python3 - "$RESULTS_TMP" "$tier" "$name" "$status" "$elapsed_s" "$cmd_str" "$note" <<'PY'
import json, sys
path, tier, name, status, elapsed_s, cmd_str, note = sys.argv[1:8]
rec = {
    "tier": tier,
    "name": name,
    "status": status,
    "elapsed_s": round(float(elapsed_s), 3),
    "command": cmd_str,
}
if note:
    rec["note"] = note
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
PY
}

run_check() {
    local tier="$1"
    local name="$2"
    local cmd_str="$3"
    local note="${4:-}"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[DRY-RUN][%s] %-36s : %s\n' "$tier" "$name" "$cmd_str"
        record_result "$tier" "$name" "dry_run" "0" "$cmd_str" "$note"
        return 0
    fi

    printf '[RUN][%s] %s\n' "$tier" "$name"
    local t0 t1 elapsed rc=0
    t0=$(date +%s%N)
    if (cd "$REPO_ROOT" && bash -c "$cmd_str"); then
        rc=0
    else
        rc=$?
    fi
    t1=$(date +%s%N)
    elapsed=$(python3 -c "print(($t1 - $t0) / 1e9)")

    if [[ "$rc" -eq 0 ]]; then
        printf '[PASS][%s] %-36s (%.2fs)\n' "$tier" "$name" "$elapsed"
        record_result "$tier" "$name" "pass" "$elapsed" "$cmd_str" "$note"
    else
        printf '[FAIL][%s] %-36s (rc=%d, %.2fs)\n' "$tier" "$name" "$rc" "$elapsed" >&2
        record_result "$tier" "$name" "fail" "$elapsed" "$cmd_str" "rc=$rc${note:+; $note}"
        OVERALL_FAIL=1
    fi
}

resolve_objdump() {
    if [[ -n "$OBJDUMP_BIN" ]]; then
        echo "$OBJDUMP_BIN"
        return 0
    fi
    if [[ -n "${HEXAGON_TOOLS_ROOT:-}" && -x "$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-llvm-objdump" ]]; then
        echo "$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-llvm-objdump"
        return 0
    fi
    if command -v hexagon-llvm-objdump >/dev/null 2>&1; then
        command -v hexagon-llvm-objdump
        return 0
    fi
    echo ""
}

run_tier_l0() {
    if [[ "$SKIP_PYTHON" -eq 0 ]]; then
        # The service helpers use Linux network ioctls. Model-backed runners
        # and Android instrumentation remain opt-in (tests/moe-runtime.md).
        if [[ "$(uname -s)" == Linux ]]; then
            run_check L0 "runtime_service_protocol" \
                "python3 -B tools/server/tests/runtime-services/check_protocol.py"
        fi
        run_check L0 "release_tag_guard" "bash scripts/test-release-tag-guard.sh"
        run_check L0 "release_apk_guard" "python3 -B tools/imagegen/test_check_release_apk.py"
        run_check L0 "coexistence_unittest" \
            "cd bench/coexistence && python3 -B -m unittest -v test_mobiinfer.py"
        run_check L0 "coexistence_plan" \
            "python3 -B bench/coexistence/run_mobiinfer.py plan >/dev/null"
        run_check L0 "kv_first_pressure_selftest" \
            "python3 -B bench/kv_first_pressure_bench.py self-test"
        run_check L0 "kv_first_pressure_unittest" \
            "python3 -B -m unittest -v bench/test_kv_first_pressure_bench.py"
        run_check L0 "bench_dropcache_unittest" \
            "python3 -B -m unittest -v bench/test_dropcache.py"
        run_check L0 "bench_accuracy_selftest" \
            "python3 -B bench/accuracy/run_accuracy_bench.py self-test && python3 -B -m unittest -v bench/accuracy/test_accuracy_bench.py"
        run_check L0 "bench_speed_selftest" \
            "python3 -B bench/speed/run_speed_bench.py self-test && python3 -B -m unittest -v bench/speed/test_speed_bench.py"
        run_check L0 "bench_t2i_selftest" \
            "python3 -B bench/t2i/run_t2i_bench.py --self-test && python3 -B -m unittest -v bench/t2i/test_t2i_bench.py"
        run_check L0 "moe_strip_experts_unittest" \
            "python3 -B -m unittest -v tools/moe/test_strip_experts.py"
    else
        record_result L0 "offline_python_and_shell" "skipped" "0" "" "--skip-python"
    fi

    if [[ "$SKIP_ANDROID" -eq 0 ]]; then
        run_check L0 "android_jvm_unit_tests" \
            "cd Android-App/MobiInfer-Android && ./gradlew :app:testDebugUnitTest --no-daemon"
    else
        record_result L0 "android_jvm_unit_tests" "skipped" "0" "" "--skip-android"
    fi

    if [[ "$SKIP_CPP" -eq 0 ]]; then
        local cpp_cmd
        if [[ "$CONFIGURE_HOST" -eq 1 ]]; then
            cpp_cmd=$(cat <<EOF
cmake -S . -B $(printf '%q' "$BUILD_DIR") -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF && \
mapfile -t _reg_targets < <(ctest --test-dir $(printf '%q' "$BUILD_DIR") -N -R $(printf '%q' "$CTEST_REGEX") \
    | awk '/Test[[:space:]]+#[0-9]+:/ {print \$NF}' | grep -v '^test-moe-profile-generator\$' || true) && \
if [ "\${#_reg_targets[@]}" -eq 0 ]; then echo "No CTest targets matched regex" >&2; exit 1; fi && \
cmake --build $(printf '%q' "$BUILD_DIR") --parallel $(printf '%q' "$BUILD_JOBS") --target "\${_reg_targets[@]}" && \
ctest --test-dir $(printf '%q' "$BUILD_DIR") --parallel $(printf '%q' "$BUILD_JOBS") --output-on-failure --no-tests=error -R $(printf '%q' "$CTEST_REGEX")
EOF
)
        else
            cpp_cmd="test -d $(printf '%q' "$BUILD_DIR") || { echo 'ERROR: host build dir not found: $BUILD_DIR (pass --build-dir, --configure-host, or --skip-cpp)' >&2; exit 1; }; ctest --test-dir $(printf '%q' "$BUILD_DIR") --parallel $(printf '%q' "$BUILD_JOBS") --output-on-failure --no-tests=error -R $(printf '%q' "$CTEST_REGEX")"
        fi
        run_check L0 "host_cpp_ctests" "$cpp_cmd"
    else
        record_result L0 "host_cpp_ctests" "skipped" "0" "" "--skip-cpp"
    fi
}

run_elf_pred_and_qf16_audit() {
    local objdump="$1"
    shift
    python3 - "$objdump" "$@" <<'PY'
import os, re, subprocess, sys
objdump, sos = sys.argv[1], sys.argv[2:]
alloc_re = re.compile(r"\ballocframe\(#(0x[0-9a-fA-F]+)\)")
cur_re = re.compile(r"\b(v(\d+))\.cur\s*=\s*vmem")
lit_vand_cur = re.compile(r"\bvand\(v\d+\.cur\b")
qf16_const_re = re.compile(r"##?0x5082\b")
arch_re = re.compile(r"v(\d+)\.so$")
bad = []
for so in sos:
    m_arch = arch_re.search(os.path.basename(so))
    arch_num = int(m_arch.group(1)) if m_arch else 0
    check_cur_qf32 = (arch_num > 0 and arch_num < 81)
    out = subprocess.check_output([objdump, "-d", so], text=True)
    fn, max_alloc, pkt = "<unknown>", 0, []
    for line in out.splitlines():
        m = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$", line)
        if m:
            fn, max_alloc, pkt = m.group(1), 0, []
            continue
        ma = alloc_re.search(line)
        if ma:
            max_alloc = max(max_alloc, int(ma.group(1), 16))
        if qf16_const_re.search(line):
            bad.append((so, fn, "qf16_0x5082", line.strip()[:120]))
        if "{" in line:
            pkt = [line]
        elif pkt:
            pkt.append(line)
        if "}" in line and pkt:
            txt = " ".join(pkt)
            if check_cur_qf32:
                for mc in cur_re.finditer(txt):
                    vreg, num = mc.group(1), mc.group(2)
                    if re.search(rf"(?:\b{vreg}|\bv\d+:{num}|\bv{num}:\d+)\.qf32\b", txt):
                        bad.append((so, fn, "cur_qf32_lt_v81", txt[:120]))
                        break
            hit_pred = bool(lit_vand_cur.search(txt))
            if not hit_pred:
                for mc in cur_re.finditer(txt):
                    if re.search(rf"\bq\d+\s*=\s*vand\({mc.group(1)}\b", txt):
                        hit_pred = True
                        break
            if hit_pred and max_alloc >= 0xF80:
                bad.append((so, fn, f"hvx_pred_spill(frame=0x{max_alloc:x})", txt[:120]))
            pkt = []
if bad:
    for item in bad[:10]:
        print("ELF_AUDIT_FAIL:", item, file=sys.stderr)
    sys.exit(1)
print(f"ELF_CUR_PRED_QF16_AUDIT_PASS ({len(sos)} skels)")
PY
}

run_tier_l1() {
    run_check L1 "htp_wire_contract" \
        "bash ggml/src/ggml-hexagon/tests/run-wire-contract-test.sh"

    local objdump
    objdump=$(resolve_objdump)
    IFS=',' read -r -a arch_arr <<< "$HTP_ARCHS"
    local so_list=()
    local xqf_so_list=()
    for a in "${arch_arr[@]}"; do
        local so="$HTP_LIB_DIR/libggml-htp-${a}.so"
        so_list+=("$so")
        local arch_num="${a#v}"
        if [[ "$arch_num" =~ ^[0-9]+$ ]] && (( arch_num >= 79 )); then
            xqf_so_list+=("$so")
        fi
    done

    if [[ "${#xqf_so_list[@]}" -gt 0 ]]; then
        local audit_cmd
        audit_cmd=$(printf 'bash ggml/src/ggml-hexagon/tests/run-xqf-compliance-sim-test.sh --audit-so')
        for so in "${xqf_so_list[@]}"; do
            audit_cmd+=" $(printf '%q' "$so")"
        done
        run_check L1 "htp_elf_xqf_audit_v79plus" "$audit_cmd"
    else
        record_result L1 "htp_elf_xqf_audit_v79plus" "skipped" "0" "" "no >=v79 arches in --htp-archs"
    fi

    local pred_display
    pred_display=$(printf 'elf-cur-pred-qf16-audit --objdump %q' "${objdump:-hexagon-llvm-objdump}")
    for so in "${so_list[@]}"; do
        pred_display+=" $(printf '%q' "$so")"
    done
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[DRY-RUN][%s] %-36s : %s\n' "L1" "htp_elf_cur_pred_qf16_audit" "$pred_display"
        record_result "L1" "htp_elf_cur_pred_qf16_audit" "dry_run" "0" "$pred_display"
    else
        printf '[RUN][L1] htp_elf_cur_pred_qf16_audit\n'
        local t0 t1 elapsed rc=0
        t0=$(date +%s%N)
        if [[ -z "$objdump" ]]; then
            echo "ERROR: hexagon-llvm-objdump not found (set HEXAGON_TOOLS_ROOT or pass --objdump)" >&2
            rc=1
        else
            for so in "${so_list[@]}"; do
                if [[ ! -f "$so" ]]; then
                    echo "ERROR: missing HTP skel: $so" >&2
                    rc=1
                fi
            done
            if [[ "$rc" -eq 0 ]]; then
                run_elf_pred_and_qf16_audit "$objdump" "${so_list[@]}" || rc=$?
            fi
        fi
        t1=$(date +%s%N)
        elapsed=$(python3 -c "print(($t1 - $t0) / 1e9)")
        if [[ "$rc" -eq 0 ]]; then
            printf '[PASS][L1] %-36s (%.2fs)\n' "htp_elf_cur_pred_qf16_audit" "$elapsed"
            record_result "L1" "htp_elf_cur_pred_qf16_audit" "pass" "$elapsed" "$pred_display"
        else
            printf '[FAIL][L1] %-36s (rc=%d, %.2fs)\n' "htp_elf_cur_pred_qf16_audit" "$rc" "$elapsed" >&2
            record_result "L1" "htp_elf_cur_pred_qf16_audit" "fail" "$elapsed" "$pred_display" "rc=$rc"
            OVERALL_FAIL=1
        fi
    fi
}

run_tier_l2() {
    local serial_arg="${SERIAL:-<ANDROID_SERIAL>}"
    local out_base="${OUT_DIR:-<OUT_DIR>}"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        if [[ -z "$SERIAL" || -z "$OUT_DIR" ]]; then
            echo "ERROR: L2 execution requires --serial (or ANDROID_SERIAL) and --out-dir" >&2
            OVERALL_FAIL=1
            record_result L2 "kv_first_pressure_preflight" "fail" "0" "" "missing --serial or --out-dir"
            return 0
        fi
        mkdir -p "$OUT_DIR"
    fi

    if [[ -n "$L2_VISION_CASE" ]]; then
        local vision_cmd method=firstImageAndReuseAfterText long_vision=false recovery=false
        local vision_log=vision.log check_name=local_api_vision
        if [[ "$L2_VISION_CASE" == long ]]; then
            method=longTextThenFourImages
            long_vision=true
            vision_log=vision-long.log
            check_name=local_api_vision_long
        elif [[ "$L2_VISION_CASE" == recovery ]]; then
            method=rejectedMediaAndOverlongPromptLeaveChatUsable
            recovery=true
            vision_log=vision-recovery.log
            check_name=local_api_vision_recovery
        fi
        # am instrument can exit zero for failed and assumption-skipped tests.
        # Require the raw success status from this single named test.
        [[ "$out_base" == /* ]] || out_base="$PWD/$out_base"
        vision_cmd=$(printf 'set -eo pipefail
            log=%q
            adb -P %q -s %q shell am instrument -w -r -e longVision %q -e visionRecovery %q -e class %q %q | tee "$log"
            grep -Eq "^INSTRUMENTATION_STATUS_CODE: 0[[:space:]]*$" "$log"
            grep -Eq "^INSTRUMENTATION_CODE: -1[[:space:]]*$" "$log"' \
            "$out_base/$vision_log" "$ADB_PORT" "$serial_arg" "$long_vision" "$recovery" \
            "com.mobiinfer.demo.LocalApiVisionTest#$method" \
            "${ANDROID_TEST_PACKAGE:-com.mobiinfer.demo.test}/androidx.test.runner.AndroidJUnitRunner")
        run_check L2 "$check_name" "$vision_cmd"
        return 0
    fi

    if [[ "$L2_WITH_UFS" -eq 1 ]]; then
        local ufs_cmd
        ufs_cmd=$(printf 'python3 -B bench/kv_first_pressure_bench.py ufs-bench --serial %q --adb-port %q --transport auto --contexts 16384,32768,65536,131072 --kv-types q8_0,f16 --build-dir %q --json-out %q --md-out %q' \
            "$serial_arg" "$ADB_PORT" "$L2_BENCH_BUILD_DIR" \
            "$out_base/ufs_summary.json" "$out_base/ufs_summary.md")
        run_check L2 "kv_first_ufs_bench" "$ufs_cmd"
    fi

    local e2e_cmd
    e2e_cmd=$(printf 'python3 -B bench/kv_first_pressure_bench.py e2e --serial %q --adb-port %q --arm %q --arm-label %q --model %q --kv-type %q --scenarios %q --build-dir %q --json-out %q --md-out %q' \
        "$serial_arg" "$ADB_PORT" "$L2_ARM" "$L2_ARM_LABEL" "$L2_MODEL" "$L2_KV_TYPE" "$L2_SCENARIOS" \
        "$L2_BENCH_BUILD_DIR" "$out_base/${L2_ARM_LABEL}.json" "$out_base/${L2_ARM_LABEL}.md")
    run_check L2 "kv_first_elastic_e2e_4scenarios" "$e2e_cmd"
}

run_tier_l3() {
    local serial_arg="${SERIAL:-<ANDROID_SERIAL>}"
    local out_base="${OUT_DIR:-<OUT_DIR>}"
    local dev_dir="${L3_DEVICE_DIR:-<DEVICE_DIR>}"
    local ufs_file="${L3_UFS_FILE:-<UFS_FILE>}"
    local model_dir="${L3_MODEL_DIR:-<MODEL_DIR>}"
    local arm_a="${L3_ARM_A:-<ARM_A>}"
    local arm_b="${L3_ARM_B:-<ARM_B>}"

    if [[ "$DRY_RUN" -eq 0 ]]; then
        if [[ -z "$SERIAL" || -z "$OUT_DIR" || -z "$L3_DEVICE_DIR" || -z "$L3_UFS_FILE" || -z "$L3_MODEL_DIR" || -z "$L3_ARM_A" || -z "$L3_ARM_B" ]]; then
            echo "ERROR: L3 execution requires --serial --out-dir --device-dir --ufs-file --model-dir --arm-a --arm-b" >&2
            OVERALL_FAIL=1
            record_result L3 "coexistence_preflight" "fail" "0" "" "missing required device arguments"
            return 0
        fi
    fi

    local coex_cmd
    coex_cmd=$(printf 'python3 -B bench/coexistence/run_mobiinfer.py run --serial %q --adb-port %q --htp-arch %q --model-profile %q --tokens %q --device-dir %q --ufs-file %q --model-dir %q --a %q --b %q --out %q' \
        "$serial_arg" "$ADB_PORT" "$L3_HTP_ARCH" "$L3_MODEL_PROFILE" "$L3_TOKENS" \
        "$dev_dir" "$ufs_file" "$model_dir" "$arm_a" "$arm_b" "$out_base/coexistence")
    if [[ -n "$L3_DECODE_WINDOW" ]]; then
        coex_cmd+=$(printf ' --decode-window %q' "$L3_DECODE_WINDOW")
    fi
    if [[ -n "$L3_ITERS_PER_MS" ]]; then
        coex_cmd+=$(printf ' --iters-per-ms %q' "$L3_ITERS_PER_MS")
    fi
    run_check L3 "foreground_coexistence_5workloads" "$coex_cmd"
}

for tier in "${TIER_LIST[@]}"; do
    case "$tier" in
        L0) run_tier_l0 ;;
        L1) run_tier_l1 ;;
        L2) run_tier_l2 ;;
        L3) run_tier_l3 ;;
    esac
done

SUITE_END_NS=$(date +%s%N)
SUITE_ELAPSED=$(python3 -c "print(($SUITE_END_NS - $SUITE_START_NS) / 1e9)")
GIT_HEAD=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo "unknown")

if [[ "$DRY_RUN" -eq 1 ]]; then
    FINAL_STATUS="dry_run"
elif [[ "$OVERALL_FAIL" -eq 0 ]]; then
    FINAL_STATUS="pass"
else
    FINAL_STATUS="fail"
fi

if [[ -n "$JSON_OUT" ]]; then
    mkdir -p "$(dirname "$JSON_OUT")"
    python3 - "$RESULTS_TMP" "$JSON_OUT" "$TIERS" "$FINAL_STATUS" "$DRY_RUN" "$SUITE_ELAPSED" "$GIT_HEAD" <<'PY'
import json, sys
in_path, out_path, tiers_csv, status, dry_run, elapsed_s, git_head = sys.argv[1:8]
checks = []
with open(in_path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line:
            checks.append(json.loads(line))
report = {
    "schema_version": 1,
    "git_head": git_head,
    "tiers": tiers_csv.split(","),
    "dry_run": bool(int(dry_run)),
    "status": status,
    "elapsed_s": round(float(elapsed_s), 3),
    "summary": {
        "total": len(checks),
        "pass": sum(1 for c in checks if c["status"] == "pass"),
        "fail": sum(1 for c in checks if c["status"] == "fail"),
        "skipped": sum(1 for c in checks if c["status"] == "skipped"),
        "dry_run": sum(1 for c in checks if c["status"] == "dry_run"),
    },
    "checks": checks,
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
PY
fi

printf '=== Regression Suite Summary: tiers=%s status=%s elapsed=%.2fs ===\n' \
    "$TIERS" "$FINAL_STATUS" "$SUITE_ELAPSED"

if [[ "$OVERALL_FAIL" -ne 0 ]]; then
    exit 1
fi
