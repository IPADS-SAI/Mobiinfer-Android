#!/usr/bin/env python3
"""Static reliability and invariant guards for MobiInfer-Android.

Runs two categories of fast, deterministic checks (pure Python, zero external deps):

1. Repo-wide invariants (always enforced on full files):
   - build.gradle.kts preserves `useLegacyPackaging = true` (required for FastRPC DSP skels)
   - AndroidManifest.xml: every <service> with android:foregroundServiceType has
     android:exported="false"
   - strings.xml locale parity across values/ and all values-*/ overlays: valid XML,
     no duplicate keys, exact key-set parity, and matching printf format specifiers
   - Kotlin JNI visibility (`app/src/main/java/**/*.kt`): zero `internal external fun`
     declarations (prevents Kotlin JNI name mangling)
   - Layout XMLs: forbid RecyclerView inside ScrollView / NestedScrollView unless
     using ExpandedRecyclerView or an explicit fixed dp android:layout_height
   - imagegen ABI freeze: tools/imagegen/test_image_policy.cpp enforces static_assert
     and offsetof layout checks for imagegen_gen_params
   - Env parsers: zero std::atoi/atol/atoll (and unqualified atoi/atol/atoll) in
     src/llama-moe-env.{h,cpp}, src/llama-{context,kv,model}-config.h,
     tools/server/server-runtime-config.h, common/common-runtime-config.h,
     android_env_guard.h, android_prop_{bridge,registry}.h, moe_runtime*.cpp,
     and moe_probe.cpp
   - Kotlin coroutine safety (`app/src/main/java/**/*.kt`): zero bare runCatching
     calls inside suspend functions or coroutine blocks (use runCatchingNonCancellation)
   - Sampling defaults parity: exact constant match across C++ `moe_config.h` and
     Kotlin `SamplingTemperature.kt` / `ServerFirstChatBridge.kt` (temperature bounds,
     greedy/interactive top_k, top_p, repeat_penalty, greedy seed, and no divergent min_p)
   - Workflow YAML integrity (G1): reject multi-line folded non-block `run:` scalars
     (missing `|` / `>`) and `|| true <cmd>` silent command swallowing in
     `.github/workflows/*.{yml,yaml}`
   - sdcpp patch lock integrity (G2): keep `series.toml`, per-layer `layer.toml` /
     `series` / `lock.json`, `source.lock`, patch & overlay hashes, and the mirrored
     MoE ABI header byte-for-byte synchronized (with legacy v1 compatibility)
   - Kotlin/C++ JNI symbol parity (G4): keep app `external fun` declarations and
     `Java_com_mobiinfer_demo_*` exports one-to-one and reject hard-coded app data paths
   - Gradle `buildGgmlCpu_v86` hygiene (G10): verify `buildGgmlCpu_v86` stages output
     under `build/` (not `src/main/jniLibs/`), declares C++/CMake source inputs, and
     forwards `KLEIDIAI_SRC` for offline builds
   - Mutable static and Gradle SSOT hygiene (G10): reject new mutable static
     containers/static `getenv()` state and require one Android NDK/CMake/tool-root source
   - RAM tier SSOT (`check_no_duplicate_ram_thresholds`): keep the 5-band physical RAM
     threshold constants synchronized across `common/ram_tier.h` and `RamTier.kt`, and
     forbid duplicate RAM tier constants or hardcoded physical RAM tier comparisons in
     production code
   - Declarative model capability boundary (`check_no_new_model_id_prefix_branching`):
     zero-tolerance ban on model-ID prefix/substring branching in `capability/` and
     `RuntimeModelCompatibility.kt`

   - JNI UTF-8 / array safety (G3): forbid raw `NewStringUTF(` and bare
     `Get*ArrayElements(` outside `jni_guard.h` in `Android-App/.../app/src/main/cpp/`
   - CTest & host test registration (G7): `tests/CMakeLists.txt`,
     `scripts/run-regression-suite.sh`, and `.github/workflows/regression.yml` share
     single-source CTest labels (`mobi-l0`/`mobi-asan`), zero orphan `tests/test-*.{cpp,c}`,
     and all pure-host Hexagon & Android C++ scripts wired into L0

2. Diff-ratchet checks (when --base <ref> or --diff-file <path> is provided; inspects
   ONLY newly added '+' lines so existing code stays green while regressions fail):
   - No new bare setenv()/unsetenv() in Android cpp, ggml-hexagon, ggml-vulkan,
     tools/{imagegen,mtmd,server}, src/, common/speculative*, or
     patches/sdcpp/**/*.{patch,overlays/**}
     (require ScopedEnvGuard or explicit `// ci-allow-env` justification)
   - No new raw getenv() across the 5 consolidated runtime trees outside the 8
     authoritative config convergence modules, or in
     patches/sdcpp/**/*.{patch,overlays/**} outside ggml-hexagon-sd-config.h
     (or explicit `// ci-allow-env`)
   - sdcpp HTP wire-protocol ABI ratchet (`patches/sdcpp/**/*.{patch,overlays/**}`):
     any modification to `htp-ops.h`, `htp/*-ops.h`, or `htp_iface.idl` must strictly
     increment `HTP_IMG_IFACE_ABI_VERSION`
   - No new atoi()/atol()/atoll() in non-test C/C++ runtime paths or
     patches/sdcpp/**/*.{patch,overlays/**}
   - No new GGML_ABORT() or bare abort() in runtime paths or
     patches/sdcpp/**/*.{patch,overlays/**}
     (except inside tests/)
   - No new io_uring_setup / liburing in Android-reachable paths and no unguarded
     mallopt() without active enclosing `#if` (`__ANDROID_API__ >= 26` / non-Android)
     or local `dlsym("mallopt")`
   - No new this->synchronize() / synchronize() inside llama_context::process_ubatch
     (src/llama-context*.cpp)
   - No new unchecked ggml_backend_sched_reserve() calls and no ggml_backend_sched_reserve()
     added without ggml_backend_sched_reset() in the surrounding context
   - No new 32-bit `int nb = ... / qk` (or `QK*`) quant loop index in ggml/src/ggml-quants.c
   - No new raw `NewStringUTF(`, bare `Get*ArrayElements(`, or unpaired
     `AttachCurrentThread(` in `Android-App/.../app/src/main/cpp/` (G3)
   - C-ABI / JNI exception containment (G5): newly added/modified `JNIEXPORT`,
     `IMAGEGEN_API`, `MOBI_SD_MOE_EXPORT`, `ggml_map_custom*` callbacks, and
     `ggml-hexagon` vtable functions with throwing C++ constructs must have
     top-level `catch (...)` or a containment wrapper (`jni_catch_all*`/`c_abi_catch_all*`)
   - No new Kotlin `catch (...: Exception|Throwable)` inside suspend/coroutine blocks
     without rethrowing `CancellationException`, and no new unowned `CoroutineScope(`
     in Activity/Service classes
   - No new duplicate physical RAM tier thresholds/comparisons outside `common/ram_tier.h`
     and `RamTier.kt` (unless explicitly justified with `// ci-allow-ram-threshold`)
   - No new model-ID string prefix/substring branching in Android Java/Kotlin or C++
     runtime paths (`Android-App/.../app/src/main/{java,cpp}/`), enforcing declarative
     `ModelCapabilitySpec` instead of ad-hoc string matching
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import tomllib as _stdlib_tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    _stdlib_tomllib = None

ANDROID_NS = "{http://schemas.android.com/apk/res/android}"

CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
FIXED_DP_RE = re.compile(r"^\d+(?:\.\d+)?dp$")
PRINTF_FMT_RE = re.compile(r"%%|%(?:(\d+)\$)?[-#+0,(]*\d*(?:\.\d+)?[sdfoxXeEgGcCbBhHaA]")

LEGACY_PACKAGING_TRUE_RE = re.compile(
    r"\b(?:isUseLegacyPackaging|useLegacyPackaging)\s*(?:=\s*true|\.set\s*\(\s*true\s*\))"
)
LEGACY_PACKAGING_FALSE_RE = re.compile(
    r"\b(?:isUseLegacyPackaging|useLegacyPackaging)\s*(?:=\s*false|\.set\s*\(\s*false\s*\))"
)

INTERNAL_EXTERNAL_FUN_RE = re.compile(
    r"\b(?:internal\s+external|external\s+internal)\s+fun\b"
    r"|\binternal\s+fun\s+\w*FromNative\b"
)

ENV_PARSER_NO_ATOI_FILES = (
    "src/llama-moe-env.cpp",
    "src/llama-moe-env.h",
    "src/llama-context-config.h",
    "src/llama-kv-config.h",
    "src/llama-model-config.h",
    "tools/server/server-runtime-config.h",
    "common/common-runtime-config.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp",
    "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime_session.cpp",
    "Android-App/MobiInfer-Android/app/src/main/cpp/moe_probe.cpp",
)
ATOI_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.>])(?:std::|::)?ato(?:i|l|ll)\s*\(")

KOTLIN_CORO_BUILDERS = frozenset({
    "launch",
    "async",
    "withContext",
    "coroutineScope",
    "supervisorScope",
    "runBlocking",
    "onCompletion",
    "flow",
    "channelFlow",
    "callbackFlow",
    "produce",
})
KOTLIN_FUN_MODIFIERS = frozenset({
    "private",
    "internal",
    "public",
    "protected",
    "override",
    "inline",
    "noinline",
    "crossinline",
    "operator",
    "tailrec",
    "external",
    "actual",
    "expect",
    "infix",
    "open",
    "final",
    "abstract",
    "suspend",
    "reified",
})
KOTLIN_DECL_STARTERS = frozenset({
    "fun",
    "val",
    "var",
    "class",
    "interface",
    "object",
    "init",
    "companion",
    "constructor",
    "typealias",
    "enum",
    "sealed",
    "data",
    "annotation",
    "abstract",
    "open",
    "final",
    "private",
    "internal",
    "public",
    "protected",
    "override",
    "suspend",
    "inline",
    "external",
    "actual",
    "expect",
    "operator",
    "infix",
    "tailrec",
})
KOTLIN_EXPR_CONT_AFTER_RBRACE = frozenset({
    "else",
    "catch",
    "finally",
    ".",
    "?.",
    "?:",
    "&&",
    "||",
    "+",
    "-",
    "*",
    "/",
    "%",
    "in",
    "as",
    "is",
    "to",
    "and",
    "or",
    "xor",
    "==",
    "!=",
    "===",
    "!==",
    "<",
    ">",
    "<=",
    ">=",
    "!!",
    ")",
    ",",
})
KOTLIN_EXPR_LINE_CONT_PREV = frozenset({
    "=",
    ".",
    "?.",
    "?:",
    "(",
    ",",
    "&&",
    "||",
    "+",
    "-",
    "*",
    "/",
    "%",
    "->",
    "else",
    "try",
    "if",
    "when",
    "return",
    "throw",
})
KOTLIN_EXPR_LINE_CONT_NEXT = frozenset({
    ".",
    "?.",
    "?:",
    "else",
    "catch",
    "finally",
    "&&",
    "||",
    "{",
    "(",
    "+",
    "-",
    "*",
    "/",
    "%",
})
KOTLIN_TOKEN_RE = re.compile(
    r"===|!==|==|!=|<=|>=|->|\?\.|\?:|\|\||&&|!!|[A-Za-z_][A-Za-z0-9_]*|[{}()\[\];=.<>@:,+\-*/%?]"
)
KOTLIN_BROAD_CATCH_RE = re.compile(
    r"\bcatch\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*(?:[A-Za-z0-9_.]+\.)?(?:Exception|Throwable)\b"
)
KOTLIN_CANCEL_CATCH_RE = re.compile(
    r"\bcatch\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*(?:[A-Za-z0-9_.]+\.)?CancellationException\b"
)
ALLOW_CATCH_CANCEL_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-catch-cancellation\b")
KOTLIN_COROUTINE_SCOPE_CTOR_RE = re.compile(
    r"(?<![A-Za-z0-9_.])CoroutineScope\s*\("
)
ALLOW_CORO_SCOPE_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-coroutine-scope\b")
KOTLIN_ACTIVITY_OR_SERVICE_CLASS_RE = re.compile(
    r"\bclass\s+[A-Za-z_][A-Za-z0-9_]*(?:<[^>]*>)?\s*(?:\([^)]*\))?\s*:\s*[^\n{]*\b"
    r"(?:AppCompatActivity|ComponentActivity|FragmentActivity|Activity|LifecycleService|Service)\b"
)

BARE_SETENV_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:std::|::)?(?:setenv|unsetenv)\s*\("
)
RAW_GETENV_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:std::|::)?getenv\s*\("
)
ALLOW_ENV_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-env\b")
ALLOW_ANDROID_DATA_PATH_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-android-data-path\b")

HTP_IMG_ABI_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+HTP_IMG_IFACE_ABI_VERSION\s+(\d+)[uU]?\b"
)
SDCPP_WIRE_PROTOCOL_EXACT = frozenset({
    "ggml/src/ggml-hexagon/htp/gather-rows.h",
    "ggml/src/ggml-hexagon/htp/htp-ops.h",
    "ggml/src/ggml-hexagon/htp/htp-tensor.h",
    "ggml/src/ggml-hexagon/htp/htp_iface.idl",
    "ggml/src/ggml-hexagon/htp/ssm-conv.h",
})
SDCPP_GETENV_EXEMPT_FILES = frozenset({
    "ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h",
})

# The 8 authoritative single-point config convergence modules across the 5 runtime trees
# (see docs/runtime-env-reference.md).
CONFIG_CONVERGENCE_GETENV_FILES = frozenset({
    "ggml/src/ggml-hexagon/ggml-hexagon-config.h",
    "ggml/src/ggml-hexagon/ggml-hexagon-config.cpp",
    "src/llama-context-config.h",
    "src/llama-kv-config.h",
    "src/llama-moe-env.h",
    "src/llama-moe-env.cpp",
    "src/llama-model-config.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h",
    "tools/server/server-runtime-config.h",
    "common/common-runtime-config.h",
})

NEW_ABORT_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:GGML_ABORT|(?:std::|::)?abort)\s*\("
)

IO_URING_RE = re.compile(
    r"\b(?:io_uring_setup|io_uring_queue_init)\s*\("
    r"|#\s*include\s*<(?:liburing|linux/io_uring)\.h>"
)

MALLOPT_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.>])(?:std::|::)?mallopt\s*\(")
ANDROID_API26_GUARD_RE = re.compile(
    r"__ANDROID_API__\s*(?:>=\s*26|>\s*25)\b"
)
DLSYM_MALLOPT_RE = re.compile(r"\bdlsym\s*\([^;\n]*[\"']mallopt[\"']")

PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
NOT_DEFINED_ANDROID_RE = re.compile(r"!\s*(?:defined\s*\(\s*__ANDROID__\s*\)|defined\s+__ANDROID__\b)")

# Upstream llama.cpp tests registered in tests/CMakeLists.txt that are intentionally
# outside MobiInfer's curated `mobi-l0` CTest suite (and not already labeled model/python
# or gated by test-download-model fixtures). Any new MobiInfer CTest not in MOBI_L0_CTESTS
# will fail G7 unless registered in MOBI_L0_CTESTS or explicitly labeled model/python.
UPSTREAM_NON_L0_CTESTS = frozenset({
    "test-alloc",
    "test-arg-parser",
    "test-backend-ops",
    "test-barrier",
    "test-c",
    "test-chat-auto-parser",
    "test-chat-peg-parser",
    "test-chat-template",
    "test-gguf",
    "test-grammar-integration",
    "test-grammar-llguidance",
    "test-grammar-parser",
    "test-jinja",
    "test-json-partial",
    "test-json-schema-to-grammar",
    "test-llama-archs",
    "test-llama-grammar",
    "test-log",
    "test-mtmd-c-api",
    "test-opt",
    "test-peg-parser",
    "test-quantize-perf",
    "test-quantize-q1-0-weighted",
    "test-reasoning-budget",
    "test-regex-partial",
    "test-rope",
    "test-tokenizer-0-bert-bge",
    "test-tokenizer-0-command-r",
    "test-tokenizer-0-deepseek-coder",
    "test-tokenizer-0-deepseek-llm",
    "test-tokenizer-0-falcon",
    "test-tokenizer-0-gemma-4",
    "test-tokenizer-0-gpt-2",
    "test-tokenizer-0-llama-bpe",
    "test-tokenizer-0-llama-spm",
    "test-tokenizer-0-mpt",
    "test-tokenizer-0-phi-3",
    "test-tokenizer-0-qwen2",
    "test-tokenizer-0-qwen35",
    "test-tokenizer-0-refact",
    "test-tokenizer-0-starcoder",
    "test-tokenizer-1-llama-spm",
    "test-tokenizers-ggml-vocabs",
})

# Upstream-only dead/superseded or slow-disabled source files under tests/ intentionally not registered in CMake.
UPSTREAM_UNWIRED_TEST_SOURCES = frozenset({
    "test-chat-parser.cpp",
    "test-double-float.cpp",
})

HEXAGON_SIM_SCRIPT_RE = re.compile(
    r"hexagon-clang|hexagon-sim|HEXAGON_SDK|HEXAGON_TOOLS|QURT|hvx-sim"
)
SDCPP_SUBMODULE_SCRIPT_RE = re.compile(
    r"prepare-sdcpp|stable-diffusion\.cpp"
)
HARDCODED_CTEST_REGEX_RE = re.compile(
    r"""(?:DEFAULT_CTEST_REGEX|REGEX)\s*=\s*['"]\^test-\("""
)

CONTEXT_METHOD_HDR_RE = re.compile(
    r"^[^\s#/{}][^\n]*\bllama_context::([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
CONTEXT_SYNC_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:this\s*->\s*)?synchronize\s*\(\s*\)\s*;"
)

SCHED_RESERVE_RE = re.compile(r"\bggml_backend_sched_reserve\s*\(")
SCHED_RESET_RE = re.compile(r"\bggml_backend_sched_reset\s*\(")
ALLOW_SCHED_RESERVE_RE = re.compile(r"//[^\n]*\bci-allow-sched-reserve\b")
UNCHECKED_SCHED_RESERVE_LINE_RE = re.compile(
    r"^\s*(?:\(\s*void\s*\)\s*)?ggml_backend_sched_reserve\s*\("
)
CHECKED_PREV_LINE_END_RE = re.compile(
    r"(?:=|!|&&|\|\||\?|\breturn|\bif\s*\(|\bwhile\s*\(|\()\s*$"
)

QUANT_INT32_NB_RE = re.compile(
    r"\b(?:const\s+)?(?:(?:unsigned|signed)\s+)?(?:int|int32_t|uint32_t)\s+nb\s*=\s*[^;\n]*/\s*(?:qk|QK[A-Z0-9_]*)\b"
)

YAML_RUN_KEY_RE = re.compile(r"^(\s*)(?:-\s+)?run\s*:(.*)$")
YAML_BLOCK_SCALAR_RE = re.compile(r"^[|>][-+]?\d*(?:\s+#.*)?$")
YAML_OR_TRUE_SWALLOW_RE = re.compile(r"\|\|\s*true\s+(?![#;|&)\n])[^\s#;|&)]")
STATIC_CONTAINER_RE = re.compile(
    r"\b(?P<specifiers>(?:(?:static|inline|volatile|thread_local|const|constexpr|constinit)\s+)+)"
    r"(?:std::)?(?:vector|map)\s*<[^;{}()]+>\s*(?:volatile\s+)?[A-Za-z_]\w*\s*"
)
STATIC_GETENV_RE = re.compile(r"(?<![A-Za-z0-9_.>])(?:std::|::)?getenv\s*\(")
ANDROID_DATA_PATH_RE = re.compile(r"/data/(?:user/0|data)/")

RAW_NEW_STRING_UTF_RE = re.compile(r"\bNewStringUTF\s*\(")
RAW_GET_ARRAY_ELEMENTS_RE = re.compile(
    r"\bGet(?:Byte|Int|Long|Short|Char|Float|Double|Boolean)ArrayElements\s*\("
)
ATTACH_CURRENT_THREAD_RE = re.compile(r"\bAttachCurrentThread\s*\(")
DETACH_CURRENT_THREAD_RE = re.compile(r"\bDetachCurrentThread\s*\(")

BOUNDARY_FUNC_HEADER_RE = re.compile(
    r"\b(?:JNIEXPORT|IMAGEGEN_API|MOBI_SD_MOE_EXPORT)\b"
)
IMAGEGEN_EXPORT_DEF_RE = re.compile(
    r"\bimagegen_(?:set_trace_callback|init\w*|free|generate|model_version)\s*\("
)
HEXAGON_VTABLE_DEF_RE = re.compile(
    r"\bggml_backend_hexagon_(?:buffer|host_buffer|dev|reg|graph|cpy|set|get|event|synchronize|reset|supports|offload|init|name|free)\w*\s*\("
)
_CPP_CTOR_ONLY_PREFIX_RE = re.compile(
    r"^(?:(?:explicit|inline|constexpr|virtual)(?:\s+|$))*(?:~)?$"
)
_CPP_SCOPE_QUALIFIED_DEF_RE = re.compile(r"::\s*~?$")
MAP_CUSTOM_CALL_RE = re.compile(r"\bggml_map_custom[123](?:_inplace)?\s*\(")
CPP_THROWING_CONSTRUCT_RE = re.compile(
    r"\bthrow\b"
    r"|(?<![A-Za-z0-9_.>])new\s+(?!\(\s*(?:std::)?nothrow\s*\))(?!\()"
    r"|\bstd::(?:string|vector|map|unordered_map|set|unordered_set|filesystem|function|"
    r"mutex|lock_guard|unique_lock|shared_ptr|make_shared|make_unique|"
    r"runtime_error|invalid_argument|out_of_range|random_device|"
    r"ostringstream|stringstream|ifstream|ofstream|to_string)\b"
    r"|\bnlohmann::"
)
CATCH_ALL_RE = re.compile(r"\bcatch\s*\(\s*\.\.\.\s*\)")
BOUNDARY_WRAPPER_CALL_RE = re.compile(
    r"\b(?:(?:jni_guard::)?jni_catch_all(?:_void|_with_fallback|_or_throw|_void_or_throw)?"
    r"|(?:c_abi_guard::)?c_abi_catch_all(?:_void)?)\s*\("
)

SCHED_RESERVE_EXEMPT_FILES = {
    "ggml/include/ggml-backend.h",
    "ggml/src/ggml-backend.cpp",
}

RAM_TIER_CPP_SSOT = "common/ram_tier.h"
RAM_TIER_KT_SSOT = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RamTier.kt"
RAM_TIER_SSOT_FILES = frozenset({
    RAM_TIER_CPP_SSOT,
    RAM_TIER_KT_SSOT,
})
ALLOW_RAM_THRESHOLD_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-ram-threshold\b")
_RAM_FAST_SUBSTRINGS = (
    "kram",
    "ramtier",
    "ram_",
    "_ram",
    "totalram",
    "physram",
    "physicalram",
    "deviceram",
    "systemram",
    "hostram",
    "rambytes",
    "ramgb",
    "ramgib",
    "rammb",
    "rammib",
    "ramthreshold",
    "ramcutoff",
    "ram6g",
    "ram8g",
    "ram12g",
    "ram16g",
    "ram24g",
    "totalmem",
    "total_mem",
    "physmem",
    "phys_mem",
    "000000000",
    "500000000",
    "000_000_000",
    "500_000_000",
    "6.5",
    "9.5",
    "13.0",
    "18.5",
    "0e9",
    "1e9",
    "3e9",
    "4e9",
    "5e9",
    "7e9",
    "0e+9",
    "1e+9",
    "3e+9",
    "4e+9",
    "5e+9",
    "7e+9",
    " ram",
    "(ram",
    "\tram",
    "\nram",
    ",ram",
    "!ram",
    "=ram",
    "<ram",
    ">ram",
    ".ram",
)


def _may_contain_ram_threshold(text: str) -> bool:
    """Fast C-level substring superset filter before regex/comment-stripping."""
    lower = text.lower()
    if lower.startswith("ram"):
        return True
    return any(tok in lower for tok in _RAM_FAST_SUBSTRINGS)
_RAM_NUM_SFX = r"(?:ULL|UL|LL|L|u|f|d)?"
RAM_TIER_CONST_DEF_RE = re.compile(
    r"(?:\b(?:constexpr|const|val)\b[^\n=;]{0,40}|#\s*define\s+)"
    r"\b(?:"
    r"kRamTier[A-Za-z0-9_]*"
    r"|k(?:Total|Phys)?Ram(?:\d+G[A-Za-z0-9_]*|Threshold[A-Za-z0-9_]*|Cutoff[A-Za-z0-9_]*)"
    r"|(?:TOTAL_|PHYS_)?RAM_TIER_[A-Za-z0-9_]*"
    r"|(?:TOTAL_|PHYS_)?RAM_(?:\d+G[A-Za-z0-9_]*|LE_6G[A-Za-z0-9_]*|SIX_GB|EIGHT_GB|TWELVE_GB|SIXTEEN_GB|TWENTY_FOUR_GB|THRESHOLD[A-Za-z0-9_]*|CUTOFF[A-Za-z0-9_]*)"
    r")\b"
    r"(?:\s*(?::[^=]+)?=\s*|\s+)"
    r"(?!\s*(?:(?:mobiinfer::)?(?:RamTier|kRamTier)|IMAGEGEN_RAM_TIER)\b)",
    re.I,
)
RAM_TIER_BYTE_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_.xX])"
    r"(?:(?:7|11|14|20)_?000_?000_?000"
    r"|(?:6_?500|9_?500|13_?000|18_?500)_?000_?000"
    r"|(?:6\.5|9\.5|13(?:\.0)?|18\.5|7(?:\.0)?|11(?:\.0)?|14(?:\.0)?|20(?:\.0)?)[eE][+]?9)"
    rf"{_RAM_NUM_SFX}(?![A-Za-z0-9_])"
)
RAM_TIER_GIB_EXPR_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    rf"(?:6\.5|9\.5|13\.0|18\.5)\s*{_RAM_NUM_SFX}\s*\*\s*"
    rf"(?:\(\s*)?(?:1024(?:\.0)?{_RAM_NUM_SFX}(?:\s*\*\s*1024(?:\.0)?{_RAM_NUM_SFX}){{1,2}}"
    rf"|k?GiB|GIB|1_?073_?741_?824{_RAM_NUM_SFX}|1_?000_?000_?000{_RAM_NUM_SFX}|1e9"
    rf"|1{_RAM_NUM_SFX}\s*(?:<<|\bshl\b)\s*30)\b",
    re.I,
)
_RAM_GB_VAR = (
    r"(?:(?:total|phys|physical|device|system|host)_?)?ram_?(?:gb|gib)"
    r"|(?:total|phys|physical|device|system|host)Ram(?:Gb|Gib)"
    r"|totalMem(?:Gb|Gib)"
)
_RAM_MB_VAR = (
    r"(?:(?:total|phys|physical|device|system|host)_?)?ram_?(?:mb|mib)"
    r"|(?:total|phys|physical|device|system|host)Ram(?:Mb|Mib)"
    r"|totalMem(?:Mb|Mib)"
)
_RAM_BYTES_VAR = (
    r"(?:(?:total|phys|physical|device|system|host)_?)?ram(?:_?bytes)?"
    r"|(?:total|phys|physical|device|system|host)Ram(?:Bytes)?"
    r"|total_?mem(?:_?bytes)?|totalMem(?:Bytes)?|phys_?mem(?:_?bytes)?|physMem(?:Bytes)?"
)
_RAM_CMP_OP = r"(?:>=|<=|>|<)"
_RAM_NUM_GE2 = rf"(?:[2-9]\d*(?:\.\d+)?|\d{{2,}}(?:\.\d+)?){_RAM_NUM_SFX}"
_RAM_NUM_MB = rf"(?:[1-9]\d{{3,}}|[1-9]\d?(?:_\d{{3}})+){_RAM_NUM_SFX}"
_RAM_BYTES_SCALE_EXPR = (
    rf"(?:\(\s*)?(?:[1-9]\d*(?:\.\d+)?{_RAM_NUM_SFX})\s*"
    rf"(?:\*\s*(?:\(\s*)?(?:1024(?:\.0)?{_RAM_NUM_SFX}|1_?000{_RAM_NUM_SFX}|k?GiB|GIB|k?MiB|MIB"
    rf"|1_?073_?741_?824{_RAM_NUM_SFX}|1_?000_?000_?000{_RAM_NUM_SFX}|1e9"
    rf"|1{_RAM_NUM_SFX}\s*(?:<<|\bshl\b)\s*(?:20|30))"
    r"|(?:<<|\bshl\b)\s*(?:20|30))\b"
    rf"|(?:[1-9]\d{{9,}}|[1-9]\d?(?:_\d{{3}}){{3,}}){_RAM_NUM_SFX}\b"
    r"|(?:[1-9]\d*(?:\.\d+)?)[eE][+]?(?:9|10)\b"
)
RAM_GB_CMP_RE = re.compile(
    rf"(?:\b(?:{_RAM_GB_VAR})\b\s*{_RAM_CMP_OP}\s*{_RAM_NUM_GE2}\b"
    rf"|\b{_RAM_NUM_GE2}\b\s*{_RAM_CMP_OP}\s*\b(?:{_RAM_GB_VAR})\b)",
    re.I,
)
RAM_MB_CMP_RE = re.compile(
    rf"(?:\b(?:{_RAM_MB_VAR})\b\s*{_RAM_CMP_OP}\s*(?:{_RAM_NUM_MB}|[2-9]\d?{_RAM_NUM_SFX}\s*\*\s*1024{_RAM_NUM_SFX})\b"
    rf"|\b(?:{_RAM_NUM_MB})\b\s*{_RAM_CMP_OP}\s*\b(?:{_RAM_MB_VAR})\b)",
    re.I,
)
RAM_BYTES_CMP_RE = re.compile(
    rf"(?:\b(?:{_RAM_BYTES_VAR})\b\s*{_RAM_CMP_OP}\s*(?:{_RAM_BYTES_SCALE_EXPR})"
    rf"|(?:{_RAM_BYTES_SCALE_EXPR})\s*{_RAM_CMP_OP}\s*\b(?:{_RAM_BYTES_VAR})\b)",
    re.I,
)
RAM_DIV_CMP_RE = re.compile(
    rf"\b(?:{_RAM_BYTES_VAR})\b\s*/\s*(?:\(\s*)?"
    rf"(?:1024(?:\.0)?{_RAM_NUM_SFX}(?:\s*\*\s*1024(?:\.0)?{_RAM_NUM_SFX}){{1,2}}"
    rf"|k?GiB|GIB|1_?073_?741_?824{_RAM_NUM_SFX}|1_?000_?000_?000{_RAM_NUM_SFX}|1e9)\s*\)?\s*"
    rf"{_RAM_CMP_OP}\s*{_RAM_NUM_GE2}\b",
    re.I,
)

CAPABILITY_PACKAGE_PREFIX = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/"
RUNTIME_MODEL_COMPAT_REL = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeModelCompatibility.kt"
MODEL_INFO_REL = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt"
ALLOW_MODEL_ID_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-model-id\b")

_MODEL_FAMILY_LIT = (
    r"qwen|moss|minicpm|krea|deepseek|voxcpm|wan|sd-|stable-diffusion|sage-|z-image|flux|llama-|gemma|mistral|phi-"
)
_KT_STR_TRANSFORM_CHAIN = (
    r"(?:\s*\??\.\s*(?:trim|lowercase|uppercase|toLowerCase|toUpperCase)\s*\([^()]*\))*"
)
_KT_EXPLICIT_MODEL_ID_RECV = (
    r"(?:"
    r"\b(?:model_?id|modelId|[A-Za-z_][A-Za-z0-9_]*ModelId)\b"
    r"|\b(?:model|info|entry|variant|selected|candidate|target|resolved|active|downloaded|spec)\s*\??\.\s*id\b"
    r")"
)
_KT_STRICT_ID_RECV = rf"(?:{_KT_EXPLICIT_MODEL_ID_RECV}|\bid\b)"
_KT_STRING_MATCH_METHODS = r"(?:startsWith|contains|endsWith|matches|regionMatches)"

KT_MODEL_ID_PREFIX_METHOD_RE = re.compile(
    rf"{_KT_EXPLICIT_MODEL_ID_RECV}{_KT_STR_TRANSFORM_CHAIN}\s*\??\.\s*{_KT_STRING_MATCH_METHODS}\s*\("
)
KT_STRICT_ID_PREFIX_METHOD_RE = re.compile(
    rf"{_KT_STRICT_ID_RECV}{_KT_STR_TRANSFORM_CHAIN}\s*\??\.\s*{_KT_STRING_MATCH_METHODS}\s*\("
)
KT_STRICT_ID_LITERAL_EQ_RE = re.compile(
    rf"{_KT_STRICT_ID_RECV}{_KT_STR_TRANSFORM_CHAIN}\s*(?:\??\.\s*equals\s*\(\s*\"|(?:==|!=)\s*\")"
)
KT_MODEL_ID_FAMILY_EQ_RE = re.compile(
    rf"{_KT_STRICT_ID_RECV}{_KT_STR_TRANSFORM_CHAIN}\s*(?:\??\.\s*equals\s*\(\s*\"|(?:==|!=)\s*\")[^\"\n]*(?:{_MODEL_FAMILY_LIT})",
    re.I,
)
_NON_MODEL_ID_ARCH_RECV_RE = re.compile(
    r"(?:^|\.)(?:arch|architecture|architectureFamily|ggufArch|modelArch|generalArch|quant|quantization)$",
    re.I,
)
KT_FAMILY_LITERAL_MATCH_RE = re.compile(
    rf"(?P<recv>[A-Za-z_][A-Za-z0-9_.]*){_KT_STR_TRANSFORM_CHAIN}\s*\??\.\s*"
    rf"(?:{_KT_STRING_MATCH_METHODS}|equals)\s*\(\s*\"[^\"]*(?:{_MODEL_FAMILY_LIT})",
    re.I,
)

_CPP_MODEL_ID_IDENT = r"\b(?:model_?id|modelId|j_model_id|model_key|model_slug)\b"
CPP_MODEL_ID_CSTR_FN_RE = re.compile(
    rf"\b(?:std::)?(?:strn?cmp|strn?casecmp|strstr|strcasestr)\s*\([^;\n]*{_CPP_MODEL_ID_IDENT}"
)
CPP_MODEL_ID_STDSTR_FN_RE = re.compile(
    rf"(?:{_CPP_MODEL_ID_IDENT}|std::string(?:_view)?\s*\(\s*{_CPP_MODEL_ID_IDENT}\s*\))"
    r"\s*(?:\.|->)\s*(?:starts_with|rfind|find|compare)\s*\("
)
CPP_FAMILY_CSTR_FN_RE = re.compile(
    rf"\b(?:std::)?(?:strn?cmp|strn?casecmp|strstr|strcasestr)\s*\((?P<args>[^;\n]*\"[^\"]*(?:{_MODEL_FAMILY_LIT})[^\"]*\")",
    re.I,
)
_CPP_ARCH_ARG_RE = re.compile(
    r"\b(?:arch|architecture|gguf_arch|model_arch|general_arch|path|file_?name|dir_?name)\b",
    re.I,
)

C_STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')


@dataclasses.dataclass(frozen=True)
class Violation:
    rule: str
    location: str
    message: str


@dataclasses.dataclass(frozen=True)
class DiffLine:
    path: str
    line_no: int
    text: str


@dataclasses.dataclass(frozen=True)
class OuterDiffEvent:
    path: str
    kind: str  # "+" or "-"
    line_no: int
    text: str


def strip_c_like_comments_full(text: str) -> str:
    """Remove /* ... */ and // ... comments while preserving line counts."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str: Optional[str] = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_line_comments(line: str) -> str:
    """Fallback single-line comment stripper when the full file is unavailable."""
    stripped = line.lstrip()
    if stripped.startswith("/*") and "*/" not in stripped:
        return ""
    s = re.sub(r"/\*.*?\*/", "", line)
    # Strip // outside double quotes.
    in_dq = False
    escaped = False
    for idx, ch in enumerate(s):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_dq:
            escaped = True
            continue
        if ch == '"':
            in_dq = not in_dq
            continue
        if not in_dq and ch == "/" and idx + 1 < len(s) and s[idx + 1] == "/":
            return s[:idx]
    return s


def strip_string_literals(line: str) -> str:
    return C_STRING_LIT_RE.sub('""', line)


def is_cpp_file(rel_path: str) -> bool:
    return Path(rel_path).suffix.lower() in CPP_EXTS


def is_test_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    name = parts[-1] if parts else ""
    if "tests" in parts or "test" in parts:
        return True
    if name.startswith("test-") or name.startswith("test_"):
        return True
    return False


# ---------------------------------------------------------------------------
# Repo-wide invariant checks
# ---------------------------------------------------------------------------

def check_build_gradle_legacy_packaging(repo_root: Path) -> List[Violation]:
    rel = "Android-App/MobiInfer-Android/app/build.gradle.kts"
    path = repo_root / rel
    if not path.is_file():
        return [Violation("build_gradle_legacy_packaging", rel, "file not found")]

    text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
    violations: List[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if LEGACY_PACKAGING_FALSE_RE.search(line):
            violations.append(
                Violation(
                    "build_gradle_legacy_packaging",
                    f"{rel}:{lineno}",
                    "useLegacyPackaging must stay true (false breaks FastRPC DSP skel loading)",
                )
            )
    if not LEGACY_PACKAGING_TRUE_RE.search(text):
        violations.append(
            Violation(
                "build_gradle_legacy_packaging",
                rel,
                "missing `useLegacyPackaging = true` in packaging.jniLibs",
            )
        )
    return violations


def check_manifest_fgs_exported(repo_root: Path) -> List[Violation]:
    rel = "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml"
    path = repo_root / rel
    if not path.is_file():
        return [Violation("manifest_fgs_not_exported", rel, "file not found")]

    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        return [Violation("manifest_fgs_not_exported", rel, f"invalid XML: {exc}")]

    violations: List[Violation] = []
    fgs_attr = f"{ANDROID_NS}foregroundServiceType"
    exported_attr = f"{ANDROID_NS}exported"
    name_attr = f"{ANDROID_NS}name"

    for service in tree.getroot().findall(".//service"):
        if fgs_attr not in service.attrib:
            continue
        exported = service.attrib.get(exported_attr)
        svc_name = service.attrib.get(name_attr, "<unnamed>")
        if exported != "false":
            violations.append(
                Violation(
                    "manifest_fgs_not_exported",
                    rel,
                    f"foreground service `{svc_name}` must declare android:exported=\"false\" (found {exported!r})",
                )
            )
    return violations


def check_probe_process_guards(repo_root: Path) -> List[Violation]:
    """Keep the Tier 1 service isolated and keep probe callbacks out of app setup."""
    manifest_rel = "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml"
    app_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt"
    manifest = repo_root / manifest_rel
    app = repo_root / app_rel
    violations: List[Violation] = []
    if not manifest.is_file():
        violations.append(Violation("probe_process_guards", manifest_rel, "file not found"))
    else:
        try:
            services = ET.parse(manifest).getroot().findall(".//service")
            expected_services = {
                ".CapabilityProbeHexagonService": ":probe_htp",
                ".CapabilityProbeVulkanService": ":probe_vk",
            }
            for service_name, process_name in expected_services.items():
                probe = next(
                    (item for item in services if item.attrib.get(f"{ANDROID_NS}name") == service_name),
                    None,
                )
                if probe is None:
                    violations.append(Violation(
                        "probe_process_guards", manifest_rel,
                        f"missing isolated capability service {service_name}",
                    ))
                    continue
                expected = {
                    f"{ANDROID_NS}process": process_name,
                    f"{ANDROID_NS}exported": "false",
                }
                for key, value in expected.items():
                    if probe.attrib.get(key) != value:
                        violations.append(Violation(
                            "probe_process_guards", manifest_rel,
                            f"{service_name} must declare {key}={value!r}",
                        ))
        except ET.ParseError as exc:
            violations.append(Violation("probe_process_guards", manifest_rel, f"invalid XML: {exc}"))
    if not app.is_file():
        violations.append(Violation("probe_process_guards", app_rel, "file not found"))
    else:
        text = app.read_text(encoding="utf-8", errors="replace")
        if not re.search(
                r"override\s+fun\s+onCreate\(\)\s*\{\s*"
                r"super\.onCreate\(\)\s*"
                r"probeProcess\s*=\s*isProbeProcess\(\)\s*"
                r"if\s*\(probeProcess\)\s*return",
                text,
                re.S,
        ):
            violations.append(Violation(
                "probe_process_guards", app_rel,
                "onCreate must call super then return before main-process initialization in :probe",
            ))
        for method in ("onTrimMemory", "onLowMemory"):
            match = re.search(rf"override\s+fun\s+{method}\b.*?\{{(.*?)\n\s*\}}", text, re.S)
            if not match or not re.search(r"if\s*\(probeProcess\)\s*return", match.group(1)):
                violations.append(Violation(
                    "probe_process_guards", app_rel,
                    f"{method} must return immediately in :probe",
                ))
    return violations


def _extract_printf_specs(text: str) -> List[str]:
    return [m.group(0) for m in PRINTF_FMT_RE.finditer(text) if m.group(0) != "%%"]


def _format_signature(specs: List[str]) -> Tuple[str, Tuple[str, ...]]:
    has_unindexed = any("$" not in s for s in specs)
    if has_unindexed and len(specs) >= 2:
        return ("ordered", tuple(specs))
    return ("multiset", tuple(sorted(specs)))


def check_strings_xml_parity(repo_root: Path) -> List[Violation]:
    res_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/res"
    overlay_locales = sorted(p.parent.name for p in res_dir.glob("values-*/strings.xml"))
    if not overlay_locales:
        return [
            Violation(
                "strings_xml_locale_parity",
                "Android-App/MobiInfer-Android/app/src/main/res",
                "no locale overlay values-*/strings.xml files found",
            )
        ]
    locales = ("values", *overlay_locales)
    violations: List[Violation] = []
    parsed: Dict[str, Dict[str, List[str]]] = {}
    non_translatable: set[str] = set()

    for loc in locales:
        rel = f"Android-App/MobiInfer-Android/app/src/main/res/{loc}/strings.xml"
        path = res_dir / loc / "strings.xml"
        if not path.is_file():
            violations.append(Violation("strings_xml_locale_parity", rel, "file not found"))
            continue
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            violations.append(Violation("strings_xml_locale_parity", rel, f"invalid XML: {exc}"))
            continue

        root = tree.getroot()
        seen: Dict[str, List[str]] = {}
        for el in root.findall("string"):
            name = el.attrib.get("name", "").strip()
            if not name:
                violations.append(
                    Violation("strings_xml_locale_parity", rel, "<string> missing name attribute")
                )
                continue
            if name in seen:
                violations.append(
                    Violation("strings_xml_locale_parity", rel, f"duplicate string key `{name}`")
                )
                continue
            if loc == "values" and el.attrib.get("translatable") == "false":
                non_translatable.add(name)
                continue
            text = "".join(el.itertext())
            seen[name] = _extract_printf_specs(text)
        parsed[loc] = seen

    if len(parsed) != len(locales):
        return violations

    base_keys = set(parsed["values"].keys())
    for loc in overlay_locales:
        rel = f"Android-App/MobiInfer-Android/app/src/main/res/{loc}/strings.xml"
        loc_keys = set(parsed[loc].keys()) - non_translatable
        missing = sorted(base_keys - loc_keys)
        extra = sorted(loc_keys - base_keys)
        if missing:
            sample = ", ".join(missing[:10])
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            violations.append(
                Violation(
                    "strings_xml_locale_parity",
                    rel,
                    f"missing {len(missing)} key(s) present in values/strings.xml: {sample}{suffix}",
                )
            )
        if extra:
            sample = ", ".join(extra[:10])
            suffix = f" (+{len(extra) - 10} more)" if len(extra) > 10 else ""
            violations.append(
                Violation(
                    "strings_xml_locale_parity",
                    rel,
                    f"extra {len(extra)} key(s) absent from values/strings.xml: {sample}{suffix}",
                )
            )
        for key in sorted(base_keys & loc_keys):
            base_specs = parsed["values"][key]
            loc_specs = parsed[loc][key]
            if _format_signature(base_specs) != _format_signature(loc_specs):
                violations.append(
                    Violation(
                        "strings_xml_locale_parity",
                        rel,
                        f"format specifier mismatch for `{key}`: values={base_specs} vs {loc}={loc_specs}",
                    )
                )

    return violations


def check_kotlin_jni_visibility(repo_root: Path) -> List[Violation]:
    java_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/java"
    if not java_dir.is_dir():
        return [
            Violation(
                "kotlin_jni_visibility",
                "Android-App/MobiInfer-Android/app/src/main/java",
                "directory not found",
            )
        ]

    kt_files = sorted(java_dir.rglob("*.kt"))
    if not kt_files:
        return [
            Violation(
                "kotlin_jni_visibility",
                "Android-App/MobiInfer-Android/app/src/main/java",
                "no Kotlin source files found",
            )
        ]

    violations: List[Violation] = []
    for path in kt_files:
        rel = path.relative_to(repo_root).as_posix()
        text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(text.splitlines(), 1):
            if INTERNAL_EXTERNAL_FUN_RE.search(line):
                violations.append(
                    Violation(
                        "kotlin_jni_visibility",
                        f"{rel}:{lineno}",
                        "forbidden `internal external fun` (Kotlin mangles internal JNI symbol names)",
                    )
                )
    return violations


# Backward-compatible alias for callers/tests referencing the previous name.
check_llama_engine_jni_visibility = check_kotlin_jni_visibility


def _is_scrollview_tag(tag: str) -> bool:
    short = tag.rsplit(".", 1)[-1]
    return short in ("ScrollView", "NestedScrollView")


def _is_disallowed_recyclerview_tag(tag: str) -> bool:
    short = tag.rsplit(".", 1)[-1]
    if short == "ExpandedRecyclerView":
        return False
    return short == "RecyclerView"


def check_layout_recyclerview_in_scrollview(repo_root: Path) -> List[Violation]:
    res_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/res"
    if not res_dir.is_dir():
        return [
            Violation(
                "layout_recyclerview_in_scrollview",
                "Android-App/MobiInfer-Android/app/src/main/res",
                "directory not found",
            )
        ]

    violations: List[Violation] = []
    height_attr = f"{ANDROID_NS}layout_height"
    id_attr = f"{ANDROID_NS}id"

    layout_files = sorted(
        p
        for d in res_dir.iterdir()
        if d.is_dir() and (d.name == "layout" or d.name.startswith("layout-"))
        for p in d.glob("*.xml")
    )
    if not layout_files:
        return [
            Violation(
                "layout_recyclerview_in_scrollview",
                "Android-App/MobiInfer-Android/app/src/main/res",
                "no layout XML files found",
            )
        ]

    for path in layout_files:
        rel = path.relative_to(repo_root).as_posix()
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            violations.append(
                Violation("layout_recyclerview_in_scrollview", rel, f"invalid XML: {exc}")
            )
            continue

        def walk(elem: ET.Element, inside_scroll: bool) -> None:
            if inside_scroll and _is_disallowed_recyclerview_tag(elem.tag):
                height = elem.attrib.get(height_attr, "")
                if not FIXED_DP_RE.match(height) or height == "0dp":
                    view_id = elem.attrib.get(id_attr, "<no-id>")
                    violations.append(
                        Violation(
                            "layout_recyclerview_in_scrollview",
                            rel,
                            f"RecyclerView `{view_id}` inside ScrollView has non-fixed height `{height}` "
                            "(use ExpandedRecyclerView or a fixed non-zero dp height)",
                        )
                    )
            next_inside = inside_scroll or _is_scrollview_tag(elem.tag)
            for child in elem:
                walk(child, next_inside)

        walk(tree.getroot(), False)

    return violations


def check_imagegen_abi_test_present(repo_root: Path) -> List[Violation]:
    rel = "tools/imagegen/test_image_policy.cpp"
    path = repo_root / rel
    if not path.is_file():
        return [Violation("imagegen_abi_layout", rel, "file not found")]
    text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
    if "imagegen_gen_params" not in text or "static_assert" not in text or "offsetof" not in text:
        return [
            Violation(
                "imagegen_abi_layout",
                rel,
                "missing static_assert/offsetof ABI layout guards for imagegen_gen_params",
            )
        ]
    return []


def check_env_parser_no_atoi(repo_root: Path) -> List[Violation]:
    violations: List[Violation] = []
    for rel in ENV_PARSER_NO_ATOI_FILES:
        path = repo_root / rel
        if not path.is_file():
            violations.append(
                Violation("env_parser_no_atoi", rel, "file not found")
            )
            continue
        text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(text.splitlines(), 1):
            code = strip_string_literals(line)
            if ATOI_CALL_RE.search(code):
                violations.append(
                    Violation(
                        "env_parser_no_atoi",
                        f"{rel}:{lineno}",
                        "forbidden atoi/atol/atoll in env parser (use checked strtol/strtoll helper)",
                    )
                )
    return violations


def _strip_kotlin_comments_and_strings(text: str) -> str:
    """Strip Kotlin comments and string/char literals while preserving line numbers."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        # Block comment (supports Kotlin nesting)
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                    continue
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                    continue
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        # Triple-quoted raw string
        if text[i : i + 3] == '"""':
            i += 3
            while i < n:
                if text[i : i + 3] == '"""':
                    i += 3
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            out.append('""')
            continue
        # Normal double-quoted string or char literal
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    if text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if c == "\n":
                    out.append("\n")
                    i += 1
                    break
                if c == quote:
                    i += 1
                    break
                i += 1
            out.append('""' if quote == '"' else "''")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_kotlin_comments_preserving_strings(text: str) -> str:
    """Remove Kotlin comments while retaining literals for policy scans."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                    continue
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                    continue
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if text[i : i + 3] == '"""':
            end = text.find('"""', i + 3)
            if end < 0:
                out.append(text[i:])
                break
            out.append(text[i : end + 3])
            i = end + 3
            continue
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                if text[i] == "\n":
                    break
                i += 1
            out.append(text[start:i])
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _tokenize_kotlin(cleaned: str) -> List[Tuple[int, str]]:
    """Tokenize comment/string-stripped Kotlin text into (1-based lineno, token_text) pairs."""
    tokens: List[Tuple[int, str]] = []
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        for m in KOTLIN_TOKEN_RE.finditer(line):
            tokens.append((lineno, m.group(0)))
    return tokens


def _skip_balanced_tokens(
    tokens: Sequence[Tuple[int, str]], start_idx: int, open_tok: str, close_tok: str
) -> Optional[int]:
    """Return index of matching `close_tok` starting at `start_idx` (where tokens[start_idx][1] == open_tok)."""
    n = len(tokens)
    if start_idx >= n or tokens[start_idx][1] != open_tok:
        return None
    depth = 1
    i = start_idx + 1
    while i < n and depth > 0:
        t = tokens[i][1]
        if t == open_tok:
            depth += 1
        elif t == close_tok:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _is_fun_suspend(tokens: Sequence[Tuple[int, str]], fun_idx: int) -> bool:
    """Walk backwards over modifiers and annotations preceding `fun` at `fun_idx`."""
    i = fun_idx - 1
    while i >= 0:
        tok = tokens[i][1]
        if tok == "suspend":
            return True
        if tok in KOTLIN_FUN_MODIFIERS:
            i -= 1
            continue
        # Skip annotation arguments like `@Suppress("UNUSED")`
        if tok == ")":
            depth = 1
            j = i - 1
            while j >= 0 and depth > 0:
                if tokens[j][1] == ")":
                    depth += 1
                elif tokens[j][1] == "(":
                    depth -= 1
                j -= 1
            # Expect `@AnnName` immediately before `(`
            if j >= 1 and tokens[j - 1][1] == "@":
                i = j - 2
                continue
            break
        # Skip bare annotation like `@JvmStatic` or `@OptIn`
        if i >= 1 and tokens[i - 1][1] == "@":
            i -= 2
            continue
        break
    return False


def _scan_kotlin_fun_body_start(
    tokens: Sequence[Tuple[int, str]], fun_idx: int
) -> Tuple[Optional[str], Optional[int]]:
    """Classify the body start of `fun` at `fun_idx` as ('brace', idx), ('expr', idx), or (None, None).

    Bodyless declarations (e.g., interface / abstract `suspend fun`) return (None, None)
    without leaking scope past the declaration.
    """
    n = len(tokens)
    if fun_idx + 1 < n and tokens[fun_idx + 1][1] == "interface":
        return None, None

    i = fun_idx + 1
    seen_params = False
    last_lineno = tokens[fun_idx][0]

    # Skip optional generic type parameter list `<T : Foo>` before receiver/name.
    if i < n and tokens[i][1] == "<":
        end_ang = _skip_balanced_tokens(tokens, i, "<", ">")
        if end_ang is None:
            return None, None
        last_lineno = tokens[end_ang][0]
        i = end_ang + 1

    while i < n:
        ln, tok = tokens[i]
        if tok == "(":
            end_par = _skip_balanced_tokens(tokens, i, "(", ")")
            if end_par is None:
                return None, None
            if not seen_params:
                seen_params = True
            last_lineno = tokens[end_par][0]
            i = end_par + 1
            continue
        if tok == "<":
            end_ang = _skip_balanced_tokens(tokens, i, "<", ">")
            if end_ang is not None:
                last_lineno = tokens[end_ang][0]
                i = end_ang + 1
                continue
        if tok == "{":
            if seen_params:
                return "brace", i
            return None, None
        if tok == "=":
            if seen_params:
                return "expr", i
            return None, None
        if tok in ("}", ";"):
            return None, None
        if seen_params:
            if tok in KOTLIN_DECL_STARTERS:
                return None, None
            if tok == "@" and ln > last_lineno:
                return None, None
        last_lineno = ln
        i += 1
    return None, None


def _scan_kotlin_coro_builder_brace(
    tokens: Sequence[Tuple[int, str]], builder_idx: int
) -> Optional[int]:
    """Return the token index of the trailing `{` owned by a coroutine builder call, or None.

    Distinguishes coroutine builders with a trailing lambda (`scope.launch(...) { ... }`,
    `scope.launch(CoroutineExceptionHandler { ... }) { ... }`) from plain calls without a
    trailing block (e.g., `ActivityResultLauncher.launch(permission)`).
    """
    n = len(tokens)
    if builder_idx > 0 and tokens[builder_idx - 1][1] in (
        "@",
        "fun",
        "val",
        "var",
        "class",
        "object",
        "interface",
        "typealias",
    ):
        return None

    i = builder_idx + 1
    # Skip optional generic type arguments `<T>`
    if i < n and tokens[i][1] == "<":
        end_ang = _skip_balanced_tokens(tokens, i, "<", ">")
        if end_ang is None:
            return None
        i = end_ang + 1

    if i < n and tokens[i][1] == "{":
        return i
    if i < n and tokens[i][1] == "(":
        end_par = _skip_balanced_tokens(tokens, i, "(", ")")
        if end_par is None:
            return None
        nxt = end_par + 1
        if nxt < n and tokens[nxt][1] == "{":
            return nxt
    return None


def _analyze_kotlin_coro_scopes_detailed(text: str) -> Tuple[List[int], set[int], set[int]]:
    """Scan Kotlin source for coroutine scopes, bare runCatching calls, and coro catch lines.

    Returns (bad_run_catching_lines, coro_scope_lines, coro_catch_lines) (all 1-based).
    Uses a lookahead token pass so:
      - plain non-block `.launch(arg)` calls (e.g., ActivityResultLauncher) never leak scope;
      - bodyless interface/abstract `suspend fun` declarations never leak past `}` or into
        subsequent classes;
      - coroutine builders with lambdas inside `(...)` (e.g., CoroutineExceptionHandler { ... })
        only mark the true trailing coroutine body `{ ... }`;
      - multi-branch expression-body `suspend fun` (`= if/else`, `= try/catch/finally`, `= when`)
        stays inside coroutine scope across all branches.
    """
    cleaned = _strip_kotlin_comments_and_strings(text)
    tokens = _tokenize_kotlin(cleaned)
    n = len(tokens)

    # Pre-tag exact `{` and `=` token indices that introduce coroutine/non-coroutine scopes.
    brace_scope_override: Dict[int, bool] = {}
    expr_body_start: Dict[int, bool] = {}

    for idx, (_, tok) in enumerate(tokens):
        if tok == "fun":
            kind, target_idx = _scan_kotlin_fun_body_start(tokens, idx)
            if kind == "brace" and target_idx is not None:
                brace_scope_override[target_idx] = _is_fun_suspend(tokens, idx)
            elif kind == "expr" and target_idx is not None:
                expr_body_start[target_idx] = _is_fun_suspend(tokens, idx)
        elif tok in KOTLIN_CORO_BUILDERS:
            brace_idx = _scan_kotlin_coro_builder_brace(tokens, idx)
            if brace_idx is not None:
                brace_scope_override[brace_idx] = True

    bad_lines: List[int] = []
    coro_lines: set[int] = set()
    coro_catch_lines: set[int] = set()
    # Unified LIFO scope stack:
    #   ("brace", Optional[bool])
    #   ("expr", base_brace_depth: int, base_paren_depth: int, is_coro: bool)
    frames: List[Tuple[str, object]] = []
    brace_depth = 0
    paren_depth = 0
    paren_is_cond_stack: List[bool] = []
    prev_was_cond_rparen = False

    def is_currently_coro() -> bool:
        for fkind, fdata in reversed(frames):
            if fkind == "brace":
                if fdata is True:
                    return True
                if fdata is False:
                    return False
            else:
                _, _, is_coro = fdata  # type: ignore[misc]
                return bool(is_coro)
        return False

    def pop_finished_expr_frames_before(
        cur_ln: int, prev_ln: int, prev_tok: str, cur_tok: str, after_cond_rparen: bool
    ) -> None:
        while frames and frames[-1][0] == "expr":
            base_bd, base_pd, _ = frames[-1][1]  # type: ignore[misc]
            if brace_depth > base_bd or paren_depth > base_pd:
                break
            if brace_depth < base_bd or cur_tok in ("}", ";"):
                frames.pop()
                continue
            if cur_tok in KOTLIN_DECL_STARTERS:
                frames.pop()
                continue
            if cur_ln > prev_ln:
                if (
                    not after_cond_rparen
                    and prev_tok not in KOTLIN_EXPR_LINE_CONT_PREV
                    and cur_tok not in KOTLIN_EXPR_LINE_CONT_NEXT
                ):
                    frames.pop()
                    continue
            break

    prev_ln = 0
    prev_tok = ""
    for idx, (lineno, tok) in enumerate(tokens):
        pop_finished_expr_frames_before(lineno, prev_ln, prev_tok, tok, prev_was_cond_rparen)
        prev_was_cond_rparen = False

        if idx in expr_body_start:
            is_coro = expr_body_start[idx]
            frames.append(("expr", (brace_depth, paren_depth, is_coro)))
            if is_coro:
                coro_lines.add(lineno)
            prev_ln, prev_tok = lineno, tok
            continue

        if tok == "{":
            brace_depth += 1
            override = brace_scope_override.get(idx)
            frames.append(("brace", override))
            if override is True or (override is None and is_currently_coro()):
                coro_lines.add(lineno)
            prev_ln, prev_tok = lineno, tok
            continue

        if tok == "}":
            # Pop any inner expr frames belonging to this brace level, then the brace frame itself.
            while frames and frames[-1][0] == "expr":
                frames.pop()
            if frames and frames[-1][0] == "brace":
                frames.pop()
            brace_depth = max(0, brace_depth - 1)
            # If closing this `{ ... }` returned to an outer expr-body's base depth, keep the expr
            # frame alive ONLY if the immediately following token continues the expression
            # (e.g., `else`, `catch`, `finally`, `.`, `?.`, `?:`, binary operator).
            next_tok = tokens[idx + 1][1] if idx + 1 < n else ""
            while frames and frames[-1][0] == "expr":
                base_bd, base_pd, _ = frames[-1][1]  # type: ignore[misc]
                if brace_depth == base_bd and paren_depth == base_pd:
                    if next_tok not in KOTLIN_EXPR_CONT_AFTER_RBRACE:
                        frames.pop()
                        continue
                break
            prev_ln, prev_tok = lineno, tok
            continue

        if tok == "(":
            paren_depth += 1
            paren_is_cond_stack.append(prev_tok in ("if", "when", "while"))
        elif tok == ")":
            paren_depth = max(0, paren_depth - 1)
            prev_was_cond_rparen = paren_is_cond_stack.pop() if paren_is_cond_stack else False

        in_coro = is_currently_coro()
        if in_coro:
            coro_lines.add(lineno)
            if tok == "catch":
                coro_catch_lines.add(lineno)
            if (
                tok == "runCatching"
                and (idx == 0 or tokens[idx - 1][1] != "@")
            ):
                # Check that `runCatching` is called (with optional `<...>` then `(` or `{`).
                j = idx + 1
                if j < n and tokens[j][1] == "<":
                    end_ang = _skip_balanced_tokens(tokens, j, "<", ">")
                    if end_ang is not None:
                        j = end_ang + 1
                if j < n and tokens[j][1] in ("(", "{"):
                    if not bad_lines or bad_lines[-1] != lineno:
                        bad_lines.append(lineno)

        prev_ln, prev_tok = lineno, tok

    return bad_lines, coro_lines, coro_catch_lines


def _analyze_kotlin_coro_scopes(text: str) -> Tuple[List[int], set[int]]:
    """Return (bad_run_catching_lines, coro_scope_lines) using 1-based line numbers."""
    bad_lines, coro_lines, _ = _analyze_kotlin_coro_scopes_detailed(text)
    return bad_lines, coro_lines


def _find_kotlin_suspend_run_catching(text: str) -> List[int]:
    """Return 1-based line numbers of bare runCatching inside suspend/coroutine blocks."""
    bad_lines, _ = _analyze_kotlin_coro_scopes(text)
    return bad_lines


def check_kotlin_suspend_run_catching(repo_root: Path) -> List[Violation]:
    java_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/java"
    if not java_dir.is_dir():
        return [
            Violation(
                "kotlin_suspend_run_catching",
                "Android-App/MobiInfer-Android/app/src/main/java",
                "directory not found",
            )
        ]

    kt_files = sorted(java_dir.rglob("*.kt"))
    if not kt_files:
        return [
            Violation(
                "kotlin_suspend_run_catching",
                "Android-App/MobiInfer-Android/app/src/main/java",
                "no Kotlin source files found",
            )
        ]

    violations: List[Violation] = []
    for path in kt_files:
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno in _find_kotlin_suspend_run_catching(text):
            violations.append(
                Violation(
                    "kotlin_suspend_run_catching",
                    f"{rel}:{lineno}",
                    "bare runCatching inside suspend/coroutine block swallows CancellationException; "
                    "use runCatchingNonCancellation",
                )
            )
    return violations


def check_sampling_defaults_parity(repo_root: Path) -> List[Violation]:
    """Verify sampling defaults stay single-sourced across C++ moe_config.h and Kotlin."""
    cpp_rel = "Android-App/MobiInfer-Android/app/src/main/cpp/moe_config.h"
    temp_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SamplingTemperature.kt"
    bridge_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ServerFirstChatBridge.kt"

    cpp_path = repo_root / cpp_rel
    temp_path = repo_root / temp_rel
    bridge_path = repo_root / bridge_rel
    missing = [
        Violation("sampling_defaults_parity", rel, "file not found")
        for rel, path in ((cpp_rel, cpp_path), (temp_rel, temp_path), (bridge_rel, bridge_path))
        if not path.is_file()
    ]
    if missing:
        return missing

    cpp_text = strip_c_like_comments_full(cpp_path.read_text(encoding="utf-8", errors="replace"))
    temp_text = strip_c_like_comments_full(temp_path.read_text(encoding="utf-8", errors="replace"))
    bridge_text = strip_c_like_comments_full(bridge_path.read_text(encoding="utf-8", errors="replace"))

    violations: List[Violation] = []

    def parse_num(text: str, pattern: str, rel: str, label: str) -> Optional[float]:
        m = re.search(pattern, text)
        if not m:
            violations.append(
                Violation("sampling_defaults_parity", rel, f"missing expected constant `{label}`")
            )
            return None
        return float(m.group(1))

    cpp_vals = {
        "temp_default": parse_num(cpp_text, r"\bkSamplingTempDefault\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingTempDefault"),
        "temp_min": parse_num(cpp_text, r"\bkSamplingTempMin\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingTempMin"),
        "temp_max": parse_num(cpp_text, r"\bkSamplingTempMax\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingTempMax"),
        "interactive_top_k": parse_num(cpp_text, r"\bkSamplingInteractiveTopK\s*=\s*([0-9]+)\b", cpp_rel, "kSamplingInteractiveTopK"),
        "interactive_top_p": parse_num(cpp_text, r"\bkSamplingInteractiveTopP\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingInteractiveTopP"),
        "interactive_repeat_penalty": parse_num(cpp_text, r"\bkSamplingInteractiveRepeatPenalty\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingInteractiveRepeatPenalty"),
        "greedy_seed": parse_num(cpp_text, r"\bkSamplingGreedySeed\s*=\s*([0-9]+)u?\b", cpp_rel, "kSamplingGreedySeed"),
    }

    # Verify resolve_effective_sampling() greedy branch constants as well.
    m_greedy = re.search(
        r"resolve_effective_sampling\s*\([^)]*\)\s*\{.*?if\s*\(\s*eff_temp\s*<=\s*0\.0f\s*\)\s*\{([^}]*)\}",
        cpp_text,
        re.S,
    )
    if not m_greedy:
        violations.append(
            Violation("sampling_defaults_parity", cpp_rel, "could not locate greedy branch in resolve_effective_sampling()")
        )
    else:
        gbody = m_greedy.group(1)
        cpp_vals["greedy_top_k"] = parse_num(gbody, r"\bout\.top_k\s*=\s*([0-9]+)\b", cpp_rel, "greedy out.top_k")
        cpp_vals["greedy_top_p"] = parse_num(gbody, r"\bout\.top_p\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "greedy out.top_p")
        cpp_vals["greedy_repeat_penalty"] = parse_num(gbody, r"\bout\.penalty_repeat\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "greedy out.penalty_repeat")

    kt_vals = {
        "temp_default": parse_num(temp_text, r"\bconst\s+val\s+DEFAULT\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", temp_rel, "SamplingTemperature.DEFAULT"),
        "temp_min": parse_num(temp_text, r"\bconst\s+val\s+MIN\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", temp_rel, "SamplingTemperature.MIN"),
        "temp_max": parse_num(temp_text, r"\bconst\s+val\s+MAX\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", temp_rel, "SamplingTemperature.MAX"),
        "greedy_top_k": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_GREEDY_TOP_K\s*=\s*([0-9]+)\b", bridge_rel, "SAMPLING_GREEDY_TOP_K"),
        "greedy_top_p": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_GREEDY_TOP_P\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_GREEDY_TOP_P"),
        "greedy_repeat_penalty": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_GREEDY_REPEAT_PENALTY\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_GREEDY_REPEAT_PENALTY"),
        "interactive_top_k": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_INTERACTIVE_TOP_K\s*=\s*([0-9]+)\b", bridge_rel, "SAMPLING_INTERACTIVE_TOP_K"),
        "interactive_top_p": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_INTERACTIVE_TOP_P\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_INTERACTIVE_TOP_P"),
        "interactive_repeat_penalty": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_INTERACTIVE_REPEAT_PENALTY\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_INTERACTIVE_REPEAT_PENALTY"),
        "greedy_seed": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_DEFAULT_SEED\s*=\s*([0-9]+)L?\b", bridge_rel, "SAMPLING_DEFAULT_SEED"),
    }

    for key, cval in cpp_vals.items():
        kval = kt_vals.get(key)
        if cval is not None and kval is not None and abs(cval - kval) > 1e-6:
            violations.append(
                Violation(
                    "sampling_defaults_parity",
                    bridge_rel,
                    f"sampling default `{key}` drifted: moe_config.h={cval} vs Kotlin={kval}",
                )
            )

    return violations


def _strip_cmake_comments(text: str) -> str:
    """Strip CMake # line comments while preserving quoted strings and line counts."""
    out_lines: List[str] = []
    for line in text.splitlines():
        in_dq = False
        escaped = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_dq:
                escaped = True
                continue
            if ch == '"':
                in_dq = not in_dq
                continue
            if not in_dq and ch == "#":
                cut = idx
                break
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _extract_cmake_calls(cmake_no_comments: str, func_names: Iterable[str]) -> List[Tuple[str, str]]:
    """Return list of (func_name, raw_args_text) for balanced CMake function calls."""
    names_pat = "|".join(re.escape(fn) for fn in func_names)
    call_re = re.compile(rf"\b({names_pat})\s*\(")
    calls: List[Tuple[str, str]] = []
    n = len(cmake_no_comments)
    pos = 0
    while True:
        m = call_re.search(cmake_no_comments, pos)
        if not m:
            break
        fn_name = m.group(1)
        start = m.end()
        depth = 1
        in_dq = False
        escaped = False
        i = start
        while i < n and depth > 0:
            ch = cmake_no_comments[i]
            if escaped:
                escaped = False
            elif ch == "\\" and in_dq:
                escaped = True
            elif ch == '"':
                in_dq = not in_dq
            elif not in_dq:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            i += 1
        calls.append((fn_name, cmake_no_comments[start : i - 1]))
        pos = i
    return calls


def _cmake_tokens(raw_args: str) -> List[str]:
    tokens = re.findall(r'"[^"]*"|\S+', raw_args)
    return [t[1:-1] if len(t) >= 2 and t[0] == '"' and t[-1] == '"' else t for t in tokens]


def _parse_cmake_list_var(cmake_no_comments: str, var_name: str) -> Optional[List[str]]:
    """Return ordered tokens from `set(<var_name> ...)` plus `list(APPEND <var_name> ...)`."""
    found = False
    items: List[str] = []
    for fn, raw_args in _extract_cmake_calls(cmake_no_comments, ("set", "list")):
        toks = _cmake_tokens(raw_args)
        if fn == "set" and toks and toks[0] == var_name:
            found = True
            items = toks[1:]
        elif fn == "list" and len(toks) >= 2 and toks[0] == "APPEND" and toks[1] == var_name:
            found = True
            items.extend(toks[2:])
    return items if found else None


def _parse_registered_ctests(cmake_no_comments: str) -> Tuple[Dict[str, str], set[str]]:
    """Parse registered CTest names -> label and fixture-gated CTest names from tests/CMakeLists.txt."""
    body = re.sub(
        r"\bfunction\s*\([^)]*\).*?\bendfunction\s*\([^)]*\)",
        "",
        cmake_no_comments,
        flags=re.S | re.I,
    )
    tests: Dict[str, str] = {}
    fixture_tests: set[str] = set()

    # Track foreach expansions used in tests/CMakeLists.txt
    moe_runtime_cases = _parse_cmake_list_var(body, "moe_runtime_cases") or []
    foreach_vars: Dict[str, List[str]] = {}
    for _, raw_args in _extract_cmake_calls(body, ("foreach",)):
        toks = _cmake_tokens(raw_args)
        if len(toks) >= 4 and toks[1] == "IN" and toks[2] == "ITEMS":
            foreach_vars[toks[0]] = toks[3:]
        elif len(toks) >= 2 and toks[1] != "IN":
            foreach_vars[toks[0]] = toks[1:]

    # Track one-off `set(LLAMA_TEST_NAME ...)` and `get_filename_component(TEST_TARGET ... NAME_WE)`
    simple_vars: Dict[str, str] = {}
    for fn, raw_args in _extract_cmake_calls(
        body,
        ("set", "get_filename_component", "llama_build_and_test", "llama_test", "llama_test_cmd", "add_test", "set_tests_properties"),
    ):
        toks = _cmake_tokens(raw_args)
        if not toks:
            continue
        if fn == "set" and len(toks) == 2 and toks[0] in ("LLAMA_TEST_NAME", "TEST_TARGET"):
            simple_vars[toks[0]] = toks[1]
            continue
        if fn == "get_filename_component" and len(toks) >= 3 and toks[0] == "TEST_TARGET" and toks[2] == "NAME_WE":
            simple_vars["TEST_TARGET"] = Path(toks[1]).stem
            continue
        if fn == "set_tests_properties":
            if "PROPERTIES" in toks:
                pidx = toks.index("PROPERTIES")
                prop_tokens = toks[pidx + 1 :]
                if "FIXTURES_REQUIRED" in prop_tokens or "FIXTURES_SETUP" in prop_tokens:
                    for tname in toks[:pidx]:
                        fixture_tests.add(tname)
            continue

        label = "main"
        if "LABEL" in toks:
            lidx = toks.index("LABEL")
            if lidx + 1 < len(toks):
                label = toks[lidx + 1]

        raw_name = ""
        if fn == "add_test":
            if "NAME" in toks:
                nidx = toks.index("NAME")
                if nidx + 1 < len(toks):
                    raw_name = toks[nidx + 1]
            else:
                raw_name = toks[0]
        elif "NAME" in toks:
            nidx = toks.index("NAME")
            if nidx + 1 < len(toks):
                raw_name = toks[nidx + 1]
        elif fn == "llama_build_and_test":
            raw_name = simple_vars.pop("LLAMA_TEST_NAME", Path(toks[0]).stem)
        elif fn == "llama_test":
            raw_name = toks[0]

        if not raw_name:
            continue

        # Expand known template variables (${probe}, ${test}, ${TEST_TARGET}, test-load-mode-${mode})
        if raw_name == "${probe}":
            for case in moe_runtime_cases:
                tests[f"test-moe-{case}"] = label
        elif raw_name == "${TEST_TARGET}" and "TEST_TARGET" in simple_vars:
            tests[simple_vars["TEST_TARGET"]] = label
        elif "${" in raw_name:
            m_var = re.search(r"\$\{([A-Za-z0-9_]+)\}", raw_name)
            if m_var and m_var.group(1) in foreach_vars:
                vname = m_var.group(1)
                for val in foreach_vars[vname]:
                    tests[raw_name.replace(f"${{{vname}}}", val)] = label
        else:
            tests[raw_name] = label

    return tests, fixture_tests


def _parse_bash_array(script_text: str, array_name: str) -> Optional[List[str]]:
    m = re.search(
        rf"^\s*{re.escape(array_name)}=\((.*?)\n\s*\)",
        script_text,
        re.M | re.S,
    )
    if not m:
        return None
    items: List[str] = []
    for raw_line in m.group(1).splitlines():
        code = raw_line.split("#", 1)[0].strip()
        if not code:
            continue
        for tok in code.split():
            items.append(tok.strip("\"'"))
    return items


def check_ctest_and_host_test_registration(repo_root: Path) -> List[Violation]:
    """G7: Enforce single-source CTest labels, zero orphan host CTests, and L0 host script wiring."""
    violations: List[Violation] = []
    cmake_rel = "tests/CMakeLists.txt"
    reg_rel = "scripts/run-regression-suite.sh"
    wf_rel = ".github/workflows/regression.yml"
    sdcpp_wf_rel = ".github/workflows/sdcpp-imagegen.yml"

    cmake_path = repo_root / cmake_rel
    reg_path = repo_root / reg_rel
    wf_path = repo_root / wf_rel
    for rel, path in ((cmake_rel, cmake_path), (reg_rel, reg_path), (wf_rel, wf_path)):
        if not path.is_file():
            violations.append(Violation("ctest_and_host_test_registration", rel, "file not found"))
    if violations:
        return violations

    cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
    cmake_clean = _strip_cmake_comments(cmake_raw)
    reg_text = reg_path.read_text(encoding="utf-8", errors="replace")
    wf_text = wf_path.read_text(encoding="utf-8", errors="replace")

    # 1. Verify single-source CTest label selector (no dual drifting ^test-(...) regexes).
    if HARDCODED_CTEST_REGEX_RE.search(reg_text):
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                reg_rel,
                "hardcoded `DEFAULT_CTEST_REGEX='^test-(...'` forbidden; use CTest label `mobi-l0`",
            )
        )
    if "mobi-l0" not in reg_text or not re.search(r"DEFAULT_CTEST_LABEL\s*=\s*['\"]\^?mobi-l0\$?['\"]", reg_text):
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                reg_rel,
                "missing `DEFAULT_CTEST_LABEL='^mobi-l0$'` single-source CTest label selector",
            )
        )
    if HARDCODED_CTEST_REGEX_RE.search(wf_text):
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                wf_rel,
                "hardcoded `REGEX='^test-(...'` forbidden; select ASan tests via CTest label `mobi-asan`",
            )
        )
    if "mobi-asan" not in wf_text:
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                wf_rel,
                "missing `mobi-asan` CTest label selector in host-asan-ubsan job",
            )
        )

    # 2. Verify MOBI_L0_CTESTS & MOBI_L0_NO_ASAN_CTESTS integrity in tests/CMakeLists.txt.
    l0_list = _parse_cmake_list_var(cmake_clean, "MOBI_L0_CTESTS")
    no_asan_list = _parse_cmake_list_var(cmake_clean, "MOBI_L0_NO_ASAN_CTESTS")
    if not l0_list:
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                cmake_rel,
                "missing non-empty `set(MOBI_L0_CTESTS ...)` CTest label registry",
            )
        )
        return violations
    if "LABELS mobi-l0" not in cmake_clean or "LABELS mobi-asan" not in cmake_clean:
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                cmake_rel,
                "tests/CMakeLists.txt must assign both `LABELS mobi-l0` and `LABELS mobi-asan`",
            )
        )

    l0_seen: set[str] = set()
    for name in l0_list:
        if name in l0_seen:
            violations.append(
                Violation(
                    "ctest_and_host_test_registration",
                    cmake_rel,
                    f"duplicate test `{name}` in MOBI_L0_CTESTS",
                )
            )
        l0_seen.add(name)

    if no_asan_list:
        for name in no_asan_list:
            if name not in l0_seen:
                violations.append(
                    Violation(
                        "ctest_and_host_test_registration",
                        cmake_rel,
                        f"`{name}` in MOBI_L0_NO_ASAN_CTESTS is not listed in MOBI_L0_CTESTS",
                    )
                )

    registered_tests, fixture_tests = _parse_registered_ctests(cmake_clean)
    for name in sorted(l0_seen - set(registered_tests.keys())):
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                cmake_rel,
                f"stale test `{name}` listed in MOBI_L0_CTESTS but not registered as a CTest",
            )
        )

    for tname, label in sorted(registered_tests.items()):
        if tname in l0_seen:
            continue
        if label in ("model", "python") or tname in fixture_tests:
            continue
        if tname in UPSTREAM_NON_L0_CTESTS:
            continue
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                cmake_rel,
                f"registered host CTest `{tname}` is not in MOBI_L0_CTESTS "
                "(add it to MOBI_L0_CTESTS, or label it `model`/`python` if non-offline)",
            )
        )

    # 3. Verify zero orphan tests/test-*.{cpp,c} files on disk.
    tests_dir = repo_root / "tests"
    if tests_dir.is_dir():
        for src in sorted(tests_dir.iterdir()):
            if not src.is_file() or not src.name.startswith("test-") or src.suffix not in (".cpp", ".c"):
                continue
            if src.name in UPSTREAM_UNWIRED_TEST_SOURCES:
                continue
            if src.name in cmake_clean or src.stem in registered_tests:
                continue
            violations.append(
                Violation(
                    "ctest_and_host_test_registration",
                    f"tests/{src.name}",
                    "orphan test source file not registered in tests/CMakeLists.txt",
                )
            )

    # 4. Verify pure-host Hexagon and Android C++ scripts are wired into L0.
    hex_dir = repo_root / "ggml/src/ggml-hexagon/tests"
    hex_registered = _parse_bash_array(reg_text, "HEXAGON_HOST_TEST_SCRIPTS")
    if hex_registered is None:
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                reg_rel,
                "missing `HEXAGON_HOST_TEST_SCRIPTS=(...)` array",
            )
        )
    elif not hex_dir.is_dir():
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                "ggml/src/ggml-hexagon/tests",
                "directory not found",
            )
        )
    else:
        hex_reg_set = set(hex_registered)
        for rel in sorted(hex_reg_set):
            if not (repo_root / rel).is_file():
                violations.append(
                    Violation(
                        "ctest_and_host_test_registration",
                        reg_rel,
                        f"HEXAGON_HOST_TEST_SCRIPTS references missing file `{rel}`",
                    )
                )
        sdcpp_wf_text = (
            (repo_root / sdcpp_wf_rel).read_text(encoding="utf-8", errors="replace")
            if (repo_root / sdcpp_wf_rel).is_file()
            else ""
        )
        hex_scripts = sorted(hex_dir.glob("run-*.sh"))
        if not hex_scripts:
            violations.append(
                Violation(
                    "ctest_and_host_test_registration",
                    "ggml/src/ggml-hexagon/tests",
                    "no run-*.sh test scripts found",
                )
            )
        for script_path in hex_scripts:
            rel = script_path.relative_to(repo_root).as_posix()
            stxt = script_path.read_text(encoding="utf-8", errors="replace")
            if HEXAGON_SIM_SCRIPT_RE.search(stxt):
                continue
            if SDCPP_SUBMODULE_SCRIPT_RE.search(stxt):
                if script_path.name not in sdcpp_wf_text:
                    violations.append(
                        Violation(
                            "ctest_and_host_test_registration",
                            rel,
                            f"sdcpp-dependent Hexagon host script not wired into {sdcpp_wf_rel}",
                        )
                    )
                continue
            if rel not in hex_reg_set:
                violations.append(
                    Violation(
                        "ctest_and_host_test_registration",
                        rel,
                        "pure-host Hexagon test script missing from HEXAGON_HOST_TEST_SCRIPTS in "
                        f"{reg_rel}",
                    )
                )

    android_cpp_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/cpp/tests"
    android_cpp_registered = _parse_bash_array(reg_text, "ANDROID_CPP_HOST_TEST_SCRIPTS")
    if android_cpp_registered is None:
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                reg_rel,
                "missing `ANDROID_CPP_HOST_TEST_SCRIPTS=(...)` array",
            )
        )
    elif not android_cpp_dir.is_dir():
        violations.append(
            Violation(
                "ctest_and_host_test_registration",
                "Android-App/MobiInfer-Android/app/src/main/cpp/tests",
                "directory not found",
            )
        )
    else:
        android_reg_set = set(android_cpp_registered)
        for rel in sorted(android_reg_set):
            if not (repo_root / rel).is_file():
                violations.append(
                    Violation(
                        "ctest_and_host_test_registration",
                        reg_rel,
                        f"ANDROID_CPP_HOST_TEST_SCRIPTS references missing file `{rel}`",
                    )
                )
        android_scripts = sorted(android_cpp_dir.glob("run-*.sh"))
        if not android_scripts:
            violations.append(
                Violation(
                    "ctest_and_host_test_registration",
                    "Android-App/MobiInfer-Android/app/src/main/cpp/tests",
                    "no run-*.sh test scripts found",
                )
            )
        for script_path in android_scripts:
            rel = script_path.relative_to(repo_root).as_posix()
            if rel not in android_reg_set:
                violations.append(
                    Violation(
                        "ctest_and_host_test_registration",
                        rel,
                        "pure-host Android C++ test script missing from ANDROID_CPP_HOST_TEST_SCRIPTS in "
                        f"{reg_rel}",
                    )
                )

    return violations


def check_workflow_yaml_integrity(repo_root: Path) -> List[Violation]:
    """G1: reject folded multi-line `run:` scalars (missing `|`) and `|| true <cmd>`."""
    wf_dir = repo_root / ".github/workflows"
    if not wf_dir.is_dir():
        return []

    violations: List[Violation] = []
    wf_files = sorted(
        list(wf_dir.glob("*.yml")) + list(wf_dir.glob("*.yaml"))
    )
    for path in wf_files:
        rel = path.relative_to(repo_root).as_posix()
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        n = len(lines)
        i = 0
        while i < n:
            raw = lines[i]
            # Reject leading tabs in YAML indentation.
            if raw.startswith("\t") or re.match(r"^ +\t", raw):
                violations.append(
                    Violation(
                        "workflow_yaml_integrity",
                        f"{rel}:{i + 1}",
                        "tab character in YAML indentation is invalid",
                    )
                )
            m = YAML_RUN_KEY_RE.match(raw)
            if not m:
                i += 1
                continue

            indent = len(m.group(1))
            # If the line starts with `- run:`, effective key indent includes `- `.
            stripped_lead = raw.lstrip(" ")
            if stripped_lead.startswith("- "):
                key_indent = indent + 2
            else:
                key_indent = indent
            val = m.group(2).strip()

            if not val:
                # Empty value on `run:` line -> distinguish `defaults:\n  run:\n    working-directory: ...`
                # (a valid GitHub Actions mapping) from an indented shell command missing `|`.
                j = i + 1
                while j < n and (not lines[j].strip() or lines[j].lstrip().startswith("#")):
                    j += 1
                if j < n:
                    next_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                    if next_indent > key_indent and not re.match(
                        r"^\s*(?:shell|working-directory)\s*:", lines[j]
                    ):
                        violations.append(
                            Violation(
                                "workflow_yaml_integrity",
                                f"{rel}:{i + 1}",
                                "`run:` spans indented lines without block scalar indicator (`|` or `>`)",
                            )
                        )
                i += 1
                continue

            if YAML_BLOCK_SCALAR_RE.match(val):
                # Inside a proper block scalar: scan its indented body for `|| true <cmd>`.
                j = i + 1
                while j < n:
                    if not lines[j].strip():
                        j += 1
                        continue
                    cur_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                    if cur_indent <= key_indent:
                        break
                    line_no_comment = re.sub(r"(^|\s)#.*$", "", lines[j])
                    if YAML_OR_TRUE_SWALLOW_RE.search(line_no_comment):
                        violations.append(
                            Violation(
                                "workflow_yaml_integrity",
                                f"{rel}:{j + 1}",
                                "suspicious `|| true <cmd>` silently swallows command after `true`",
                            )
                        )
                    j += 1
                i = j
                continue

            # Single-line plain/quoted scalar `run: <cmd>`:
            if YAML_OR_TRUE_SWALLOW_RE.search(val):
                violations.append(
                    Violation(
                        "workflow_yaml_integrity",
                        f"{rel}:{i + 1}",
                        "suspicious `|| true <cmd>` silently swallows command after `true`",
                    )
                )

            # Check whether a more-indented line immediately follows a non-block `run:`:
            # YAML silently folds that line onto the same command with a space!
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and not lines[j].lstrip().startswith("#"):
                next_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                if next_indent > key_indent:
                    violations.append(
                        Violation(
                            "workflow_yaml_integrity",
                            f"{rel}:{i + 1}",
                            "`run:` uses a non-block scalar folded across multiple lines (missing `|`); "
                            f"line {j + 1} is silently appended to line {i + 1}",
                        )
                    )
            i += 1

    return violations


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_patch_added_file(patch_path: Path, target: str) -> Optional[bytes]:
    """Extract one newly-added file from a git-format patch without normalizing bytes."""
    lines = patch_path.read_bytes().splitlines(keepends=True)
    marker = f"+++ b/{target}".encode("utf-8")
    start: Optional[int] = None
    for index, line in enumerate(lines):
        if line.rstrip(b"\r\n") == marker:
            start = index + 1
            break
    if start is None:
        return None

    content: List[bytes] = []
    for line in lines[start:]:
        if line.startswith(b"diff --git "):
            break
        if line.startswith(b"@@ "):
            continue
        if line.startswith(b"+"):
            content.append(line[1:])
            continue
        if line.startswith(b"\\ No newline"):
            continue
        # A new-file patch must not contain context or removed lines in this section.
        break
    return b"".join(content)


SDCPP_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
SDCPP_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SDCPP_V2_DIR_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SDCPP_V2_PATCH_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*\.patch$")
SDCPP_NUMERIC_PREFIX_RE = re.compile(r"^[0-9]+-")
SDCPP_VALID_OVERLAY_MODES = frozenset({"100644", "100755"})
SDCPP_ALLOWED_ROOT_META = frozenset({".gitattributes"})
SDCPP_MODEL_FORBIDDEN_TARGET_RE = re.compile(
    r"^(?:ggml/|include/|examples/|src/core/|src/pipeline/|src/conditioning/|"
    r"src/model_loader|src/model_manager|src/device_residency_manager|"
    r"src/model_io/|src/runtime/|src/tokenizers/|src/stable-diffusion\.cpp$)"
)


def _sdcpp_strip_toml_comment(line: str) -> str:
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "#":
                return line[:idx]
    return line


def _sdcpp_split_toml_array_items(inner: str) -> List[str]:
    items: List[str] = []
    cur: List[str] = []
    in_str = False
    escaped = False
    for ch in inner:
        if in_str:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == ",":
                tok = "".join(cur).strip()
                if not tok:
                    raise ValueError("empty element or leading comma in TOML array")
                items.append(tok)
                cur = []
            elif ch in "[]":
                raise ValueError("nested TOML arrays unsupported")
            else:
                cur.append(ch)
    if in_str:
        raise ValueError("unterminated string in TOML array")
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _sdcpp_parse_toml_minimal(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    current: Dict[str, Any] = root
    lines = text.splitlines()
    i = 0

    def parse_scalar(raw: str) -> Any:
        s = raw.strip()
        if s == "true":
            return True
        if s == "false":
            return False
        if s.startswith('"'):
            val = json.loads(s)
            if not isinstance(val, str):
                raise ValueError("expected string")
            return val
        if re.fullmatch(r"[+-]?[0-9]+", s):
            return int(s)
        raise ValueError(f"unsupported TOML value {s!r}")

    while i < len(lines):
        stripped = _sdcpp_strip_toml_comment(lines[i]).strip()
        i += 1
        if not stripped:
            continue
        if stripped.startswith("[[") and stripped.endswith("]]"):
            name = stripped[2:-2].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"invalid table name {name!r}")
            existing = root.get(name)
            if existing is None:
                arr: List[Dict[str, Any]] = []
                root[name] = arr
            elif isinstance(existing, list):
                arr = existing
            else:
                raise ValueError(f"table {name!r} is not an array table")
            entry: Dict[str, Any] = {}
            arr.append(entry)
            current = entry
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            name = stripped[1:-1].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"invalid table name {name!r}")
            if name in root:
                raise ValueError(f"duplicate table {name!r}")
            tbl: Dict[str, Any] = {}
            root[name] = tbl
            current = tbl
            continue
        if "=" not in stripped:
            raise ValueError(f"expected key = value: {stripped!r}")
        k, v = [p.strip() for p in stripped.split("=", 1)]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", k):
            raise ValueError(f"invalid key {k!r}")
        if k in current:
            raise ValueError(f"duplicate key {k!r}")
        if v.startswith("["):
            buf = v
            while True:
                in_str = False
                escaped = False
                close_idx = -1
                for idx_c, ch in enumerate(buf):
                    if in_str:
                        if escaped:
                            escaped = False
                        elif ch == "\\":
                            escaped = True
                        elif ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "]":
                            close_idx = idx_c
                            break
                if close_idx != -1:
                    if buf[close_idx + 1 :].strip():
                        raise ValueError(f"unexpected trailing text after TOML array: {buf[close_idx + 1 :]!r}")
                    inner = buf[1:close_idx]
                    tokens = _sdcpp_split_toml_array_items(inner)
                    current[k] = [parse_scalar(tok) for tok in tokens]
                    break
                if i >= len(lines):
                    raise ValueError("unterminated TOML array")
                nxt = _sdcpp_strip_toml_comment(lines[i]).strip()
                i += 1
                if nxt:
                    buf += " " + nxt
        else:
            current[k] = parse_scalar(v)
    return root


def _sdcpp_parse_toml(text: str) -> Dict[str, Any]:
    if _stdlib_tomllib is not None:
        return _stdlib_tomllib.loads(text)
    return _sdcpp_parse_toml_minimal(text)


def _sdcpp_validate_rel_posix_path(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return "must be a non-empty string"
    if "\\" in value or "\0" in value or value.startswith("/") or value.endswith("/"):
        return f"must be a clean relative POSIX path: {value!r}"
    for part in value.split("/"):
        if part in ("", ".", ".."):
            return f"path traversal or empty component in {value!r}"
    return None


def _sdcpp_validate_owned_prefix(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return "must be a non-empty string"
    if "\\" in value or "\0" in value or value.startswith("/"):
        return f"must be a relative POSIX prefix: {value!r}"
    trimmed = value[:-1] if value.endswith("/") else value
    if not trimmed:
        return "bare '/' prefix is forbidden"
    for part in trimmed.split("/"):
        if part in ("", ".", ".."):
            return f"path traversal or empty component in {value!r}"
    return None


def _sdcpp_path_matches_prefix(target: str, prefix: str) -> bool:
    if prefix.endswith("/") or prefix.endswith(("_", "-")):
        return target.startswith(prefix)
    if PurePosixPath(prefix).suffix:
        return target == prefix
    return target == prefix or target.startswith(
        (prefix + ".", prefix + "_", prefix + "-", prefix + "/")
    )


def _sdcpp_unquote_path(raw: str) -> str:
    p = raw.strip()
    if p.startswith('"') and p.endswith('"'):
        try:
            decoded = json.loads(p)
            if isinstance(decoded, str):
                return decoded
        except json.JSONDecodeError:
            pass
    return p


def _sdcpp_strip_strict_ab_prefix(raw: str, expected_prefix: str) -> Tuple[str, Optional[str]]:
    head = raw.strip()
    if "\t" in head:
        head = head.split("\t", 1)[0].strip()
    p = _sdcpp_unquote_path(head)
    if p == "/dev/null":
        return "", None
    if not p.startswith(expected_prefix):
        return "", f"non-standard patch path prefix: expected {expected_prefix!r} or '/dev/null', got {p!r}"
    rel = p[len(expected_prefix):]
    err = _sdcpp_validate_rel_posix_path(rel)
    if err:
        return "", err
    return rel, None


def _sdcpp_parse_diff_git_header(rest: str) -> Tuple[str, str, Optional[str]]:
    s = rest.strip()
    if s.startswith('"'):
        i = 1
        escaped = False
        while i < len(s):
            ch = s[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                break
            i += 1
        if i >= len(s) or s[i] != '"':
            return "", "", f"malformed quoted diff --git header: {rest!r}"
        a_tok = s[: i + 1]
        b_tok = s[i + 1 :].strip()
        if not b_tok:
            return "", "", f"malformed diff --git header: {rest!r}"
        a_p, err_a = _sdcpp_strip_strict_ab_prefix(a_tok, "a/")
        b_p, err_b = _sdcpp_strip_strict_ab_prefix(b_tok, "b/")
        return a_p, b_p, err_a or err_b

    if s.endswith('"'):
        m = re.match(r'^(\S+)\s+(".*")$', s)
        if not m:
            return "", "", f"malformed diff --git header: {rest!r}"
        a_p, err_a = _sdcpp_strip_strict_ab_prefix(m.group(1), "a/")
        b_p, err_b = _sdcpp_strip_strict_ab_prefix(m.group(2), "b/")
        return a_p, b_p, err_a or err_b

    if not s.startswith("a/"):
        return "", "", f"non-standard diff --git header: expected 'a/' prefix, got {rest!r}"
    if (len(s) - 1) % 2 == 0:
        half = (len(s) - 1) // 2
        if s[half : half + 3] == " b/" and s[2:half] == s[half + 3 :]:
            a_p = s[2:half]
            err = _sdcpp_validate_rel_posix_path(a_p)
            return ("" if err else a_p), ("" if err else a_p), err
    seps: List[int] = []
    start = 2
    while True:
        pos = s.find(" b/", start)
        if pos == -1:
            break
        seps.append(pos)
        start = pos + 1
    if len(seps) != 1:
        return "", "", f"ambiguous or non-standard diff --git header: {rest!r}"
    a_p = s[2 : seps[0]]
    b_p = s[seps[0] + 3 :]
    err_a = _sdcpp_validate_rel_posix_path(a_p)
    err_b = _sdcpp_validate_rel_posix_path(b_p)
    return ("" if err_a else a_p), ("" if err_b else b_p), err_a or err_b


def _sdcpp_extract_patch_targets(patch_path: Path) -> Tuple[List[str], List[str]]:
    targets: set[str] = set()
    errors: List[str] = []
    in_hunk = False
    in_binary = False
    old_rem = 0
    new_rem = 0

    for line in patch_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if in_hunk:
            consumed = False
            if line.startswith(" ") or (line == "" and old_rem > 0 and new_rem > 0):
                old_rem -= 1
                new_rem -= 1
                consumed = True
            elif line.startswith("-"):
                old_rem -= 1
                consumed = True
            elif line.startswith("+"):
                new_rem -= 1
                consumed = True
            elif line.startswith("\\"):
                consumed = True
            else:
                in_hunk = False
            if in_hunk and old_rem <= 0 and new_rem <= 0:
                in_hunk = False
            if consumed:
                continue
        if in_binary:
            if line.startswith("diff --git "):
                in_binary = False
            else:
                continue
        if line.startswith("@@ "):
            m = HUNK_HEADER_RE.match(line)
            if m:
                old_rem = int(m.group(2)) if m.group(2) is not None else 1
                new_rem = int(m.group(4)) if m.group(4) is not None else 1
                in_hunk = (old_rem > 0 or new_rem > 0)
            continue
        if line == "GIT binary patch":
            in_binary = True
            continue
        if line.startswith("diff --git "):
            a_p, b_p, err = _sdcpp_parse_diff_git_header(line[len("diff --git ") :])
            if err:
                errors.append(err)
            if a_p:
                targets.add(a_p)
            if b_p:
                targets.add(b_p)
        elif line.startswith("--- "):
            p, err = _sdcpp_strip_strict_ab_prefix(line[4:], "a/")
            if err:
                errors.append(err)
            elif p:
                targets.add(p)
        elif line.startswith("+++ "):
            p, err = _sdcpp_strip_strict_ab_prefix(line[4:], "b/")
            if err:
                errors.append(err)
            elif p:
                targets.add(p)
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            p = _sdcpp_unquote_path(line.split(" ", 2)[2])
            err = _sdcpp_validate_rel_posix_path(p)
            if err:
                errors.append(err)
            else:
                targets.add(p)
    return sorted(targets), errors


def _check_sdcpp_patch_lock_integrity_v2(
    repo_root: Path, patch_dir: Path, rel_lock: str, source_lock: Dict[str, Any]
) -> List[Violation]:
    violations: List[Violation] = []
    rule = "sdcpp_patch_lock_integrity"

    for field in ("sd_commit", "ggml_commit", "base_tree"):
        val = source_lock.get(field)
        if not isinstance(val, str) or not SDCPP_HEX40_RE.match(val):
            violations.append(Violation(rule, rel_lock, f"invalid {field}: {val!r}"))

    mode = source_lock.get("source_tree_mode")
    if mode not in ("derived", "pinned"):
        violations.append(Violation(rule, rel_lock, f"invalid source_tree_mode: {mode!r}"))
    elif mode == "pinned":
        st = source_lock.get("source_tree")
        if not isinstance(st, str) or not SDCPP_HEX40_RE.match(st):
            violations.append(Violation(rule, rel_lock, f"invalid pinned source_tree: {st!r}"))
    elif "source_tree" in source_lock:
        violations.append(Violation(rule, rel_lock, "source_tree must not be present in derived mode"))

    # Reject any symlinks or non-regular filesystem entries under patches/sdcpp/.
    for cur_root, subdirs, files in os.walk(patch_dir, followlinks=False):
        cur_p = Path(cur_root)
        for name in list(subdirs) + list(files):
            entry = cur_p / name
            try:
                st_mode = entry.lstat().st_mode
            except OSError as exc:
                violations.append(Violation(rule, entry.relative_to(repo_root).as_posix(), f"stat failed: {exc}"))
                continue
            if stat.S_ISLNK(st_mode):
                violations.append(Violation(rule, entry.relative_to(repo_root).as_posix(), "symlink forbidden in patches/sdcpp"))
                if name in subdirs:
                    subdirs.remove(name)
            elif not (stat.S_ISDIR(st_mode) or stat.S_ISREG(st_mode)):
                violations.append(Violation(rule, entry.relative_to(repo_root).as_posix(), "non-regular entry forbidden"))

    series_toml_name = source_lock.get("series_toml_file", "series.toml")
    if not isinstance(series_toml_name, str) or "/" in series_toml_name or "\\" in series_toml_name or series_toml_name in ("", ".", ".."):
        violations.append(Violation(rule, rel_lock, f"invalid series_toml_file: {series_toml_name!r}"))
        return violations

    series_toml_path = patch_dir / series_toml_name
    rel_series_toml = f"patches/sdcpp/{series_toml_name}"
    if not series_toml_path.is_file() or series_toml_path.is_symlink():
        violations.append(Violation(rule, rel_series_toml, "file not found"))
        return violations

    expected_toml_sha = source_lock.get("series_toml_sha256")
    actual_toml_sha = _sha256_file(series_toml_path)
    if expected_toml_sha != actual_toml_sha:
        violations.append(
            Violation(rule, rel_lock, f"series_toml_sha256 mismatch: lock={expected_toml_sha!r}, actual={actual_toml_sha}")
        )

    try:
        series_cfg = _sdcpp_parse_toml(series_toml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        violations.append(Violation(rule, rel_series_toml, f"invalid TOML: {exc}"))
        return violations

    if series_cfg.get("schema_version") != 2:
        violations.append(Violation(rule, rel_series_toml, f"unsupported schema_version: {series_cfg.get('schema_version')!r}"))
        return violations

    raw_layers = series_cfg.get("layers")
    models_cfg = series_cfg.get("models")
    if not isinstance(raw_layers, list) or not raw_layers or not isinstance(models_cfg, dict):
        violations.append(Violation(rule, rel_series_toml, "must declare non-empty [[layers]] and [models]"))
        return violations

    discovered: List[Tuple[str, Path, bool]] = []
    explicit_dirs: set[str] = set()
    seen_layer_ids: set[str] = set()
    for idx, entry in enumerate(raw_layers):
        if not isinstance(entry, dict):
            violations.append(Violation(rule, rel_series_toml, f"layers[{idx}] must be a table"))
            continue
        lid = entry.get("id")
        lpath = entry.get("path")
        lmode = entry.get("mode")
        if not isinstance(lid, str) or not SDCPP_V2_DIR_NAME_RE.match(lid) or SDCPP_NUMERIC_PREFIX_RE.match(lid):
            violations.append(Violation(rule, rel_series_toml, f"invalid layer id (numeric prefixes forbidden): {lid!r}"))
            continue
        if not isinstance(lpath, str) or not SDCPP_V2_DIR_NAME_RE.match(lpath) or SDCPP_NUMERIC_PREFIX_RE.match(lpath):
            violations.append(Violation(rule, rel_series_toml, f"invalid layer path (numeric prefixes forbidden): {lpath!r}"))
            continue
        if lmode != "explicit":
            violations.append(Violation(rule, rel_series_toml, f"layers[{idx}].mode must be 'explicit'"))
            continue
        if lid in seen_layer_ids:
            violations.append(Violation(rule, rel_series_toml, f"duplicate layer id {lid!r}"))
            continue
        if lpath in explicit_dirs:
            violations.append(Violation(rule, rel_series_toml, f"duplicate layer path {lpath!r}"))
            continue
        ldir = patch_dir / lpath
        if not ldir.is_dir() or ldir.is_symlink():
            violations.append(Violation(rule, f"patches/sdcpp/{lpath}", "declared layer directory missing"))
            continue
        seen_layer_ids.add(lid)
        explicit_dirs.add(lpath)
        discovered.append((lid, ldir, False))

    models_root_name = models_cfg.get("root")
    if (
        not isinstance(models_root_name, str)
        or not SDCPP_V2_DIR_NAME_RE.match(models_root_name)
        or SDCPP_NUMERIC_PREFIX_RE.match(models_root_name)
    ):
        violations.append(Violation(rule, rel_series_toml, f"invalid models.root: {models_root_name!r}"))
        return violations
    if models_root_name in explicit_dirs:
        violations.append(Violation(rule, rel_series_toml, f"models.root {models_root_name!r} collides with explicit layer path"))
        return violations
    if models_cfg.get("discovery") != "lexicographic_disjoint":
        violations.append(Violation(rule, rel_series_toml, "models.discovery must be 'lexicographic_disjoint'"))

    models_root = patch_dir / models_root_name
    if not models_root.is_dir() or models_root.is_symlink():
        violations.append(Violation(rule, f"patches/sdcpp/{models_root_name}", "models root directory missing"))
        return violations

    allowed_root_files = {"source.lock", series_toml_name, *SDCPP_ALLOWED_ROOT_META}
    allowed_root_dirs = explicit_dirs | {models_root_name}
    for entry in sorted(patch_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.is_symlink():
            if entry.name not in allowed_root_dirs:
                violations.append(Violation(rule, entry.relative_to(repo_root).as_posix(), "undeclared subdirectory in patches/sdcpp"))
        elif entry.is_file() and not entry.is_symlink():
            if entry.name not in allowed_root_files:
                violations.append(Violation(rule, entry.relative_to(repo_root).as_posix(), "undeclared file in patches/sdcpp"))

    for entry in sorted(models_root.iterdir(), key=lambda p: p.name):
        rel_m = entry.relative_to(repo_root).as_posix()
        if not entry.is_dir() or entry.is_symlink():
            violations.append(Violation(rule, rel_m, "undeclared non-directory entry under models/"))
            continue
        if not SDCPP_V2_DIR_NAME_RE.match(entry.name) or SDCPP_NUMERIC_PREFIX_RE.match(entry.name):
            violations.append(Violation(rule, rel_m, f"invalid model directory name (numeric prefixes forbidden): {entry.name!r}"))
            continue
        mlid = f"{models_root_name}/{entry.name}"
        if mlid in seen_layer_ids:
            violations.append(Violation(rule, rel_m, f"duplicate model layer id {mlid!r}"))
            continue
        seen_layer_ids.add(mlid)
        discovered.append((mlid, entry, True))

    model_targets: Dict[str, str] = {}
    seen_overlays: Dict[str, str] = {}
    for layer_id, layer_dir, is_model in discovered:
        rel_layer = layer_dir.relative_to(repo_root).as_posix()
        lt_path = layer_dir / "layer.toml"
        ser_path = layer_dir / "series"
        lk_path = layer_dir / "lock.json"
        missing_meta = False
        for req_p in (lt_path, ser_path, lk_path):
            if not req_p.is_file() or req_p.is_symlink():
                violations.append(Violation(rule, req_p.relative_to(repo_root).as_posix(), "required layer file not found"))
                missing_meta = True
        if missing_meta:
            continue

        try:
            lt_cfg = _sdcpp_parse_toml(lt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            violations.append(Violation(rule, lt_path.relative_to(repo_root).as_posix(), f"invalid TOML: {exc}"))
            continue

        if lt_cfg.get("layer_id") != layer_id:
            violations.append(Violation(rule, lt_path.relative_to(repo_root).as_posix(), f"layer_id mismatch: expected {layer_id!r}"))
        raw_prefixes = lt_cfg.get("owned_prefixes")
        if not isinstance(raw_prefixes, list) or not raw_prefixes:
            violations.append(Violation(rule, lt_path.relative_to(repo_root).as_posix(), "owned_prefixes must be a non-empty string list"))
            continue
        valid_prefixes: List[str] = []
        for pref in raw_prefixes:
            perr = _sdcpp_validate_owned_prefix(pref)
            if perr:
                violations.append(
                    Violation(rule, lt_path.relative_to(repo_root).as_posix(), f"invalid owned_prefix {pref!r}: {perr}")
                )
                continue
            if is_model and SDCPP_MODEL_FORBIDDEN_TARGET_RE.match(pref):
                violations.append(
                    Violation(rule, lt_path.relative_to(repo_root).as_posix(), f"model layer declares forbidden owned_prefix {pref!r}")
                )
            valid_prefixes.append(pref)
        owned_prefixes = tuple(valid_prefixes)

        series_entries = [
            ln.strip()
            for ln in ser_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        seen_p: set[str] = set()
        for pname in series_entries:
            if not SDCPP_V2_PATCH_NAME_RE.match(pname) or SDCPP_NUMERIC_PREFIX_RE.match(pname):
                violations.append(Violation(rule, ser_path.relative_to(repo_root).as_posix(), f"invalid v2 patch name {pname!r}"))
            if pname in seen_p:
                violations.append(Violation(rule, ser_path.relative_to(repo_root).as_posix(), f"duplicate patch {pname!r}"))
            seen_p.add(pname)

        allowed_layer_files = {"layer.toml", "series", "lock.json", *seen_p}
        for entry in sorted(layer_dir.iterdir(), key=lambda p: p.name):
            rel_e = entry.relative_to(repo_root).as_posix()
            if entry.is_dir() and not entry.is_symlink():
                if entry.name != "overlays":
                    violations.append(Violation(rule, rel_e, "undeclared subdirectory in layer"))
            elif entry.is_file() and not entry.is_symlink():
                if entry.name not in allowed_layer_files:
                    violations.append(Violation(rule, rel_e, "undeclared file in layer"))

        try:
            llock = json.loads(lk_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            violations.append(Violation(rule, lk_path.relative_to(repo_root).as_posix(), f"invalid JSON: {exc}"))
            continue
        rel_lk = lk_path.relative_to(repo_root).as_posix()
        if not isinstance(llock, dict) or llock.get("lock_version") != 2 or llock.get("layer_id") != layer_id:
            violations.append(Violation(rule, rel_lk, "invalid lock_version or layer_id"))
            continue

        if llock.get("layer_toml_sha256") != _sha256_file(lt_path):
            violations.append(Violation(rule, rel_lk, "layer_toml_sha256 mismatch"))
        if llock.get("series_sha256") != _sha256_file(ser_path):
            violations.append(Violation(rule, rel_lk, "series_sha256 mismatch"))

        locked_patches = llock.get("patches")
        if not isinstance(locked_patches, list):
            violations.append(Violation(rule, rel_lk, "`patches` must be an array"))
            locked_patches = []
        locked_pnames = [item.get("name") for item in locked_patches if isinstance(item, dict)]
        if locked_pnames != series_entries:
            violations.append(Violation(rule, rel_lk, "lock.json patches do not match layer series order and names"))

        layer_targets: set[str] = set()
        for idx, pname in enumerate(series_entries):
            pp = layer_dir / pname
            if not pp.is_file() or pp.is_symlink():
                violations.append(Violation(rule, ser_path.relative_to(repo_root).as_posix(), f"missing patch {pname!r}"))
                continue
            if idx < len(locked_patches) and isinstance(locked_patches[idx], dict):
                if locked_patches[idx].get("sha256") != _sha256_file(pp):
                    violations.append(Violation(rule, f"{rel_lk}:{pname}", "patch sha256 mismatch"))
            ptargets, perrors = _sdcpp_extract_patch_targets(pp)
            for perr in perrors:
                violations.append(Violation(rule, pp.relative_to(repo_root).as_posix(), perr))
            if not ptargets and not perrors:
                violations.append(Violation(rule, pp.relative_to(repo_root).as_posix(), "patch references no target files"))
            for tgt in ptargets:
                if is_model and SDCPP_MODEL_FORBIDDEN_TARGET_RE.match(tgt):
                    violations.append(Violation(rule, pp.relative_to(repo_root).as_posix(), f"model patch touches forbidden target {tgt!r}"))
                if not any(_sdcpp_path_matches_prefix(tgt, pref) for pref in owned_prefixes):
                    violations.append(Violation(rule, pp.relative_to(repo_root).as_posix(), f"target {tgt!r} outside owned_prefixes"))
                layer_targets.add(tgt)

        locked_overlays = llock.get("overlays")
        if not isinstance(locked_overlays, list):
            violations.append(Violation(rule, rel_lk, "`overlays` must be an array"))
            locked_overlays = []
        overlays_dir = layer_dir / "overlays"
        disk_overlays: Dict[str, Tuple[str, Path]] = {}
        if overlays_dir.is_dir() and not overlays_dir.is_symlink():
            for cur_root, subdirs, files in os.walk(overlays_dir, followlinks=False):
                cur_p = Path(cur_root)
                if not subdirs and not files:
                    violations.append(Violation(rule, cur_p.relative_to(repo_root).as_posix(), "empty directory forbidden in overlays/"))
                for fname in sorted(files):
                    fp = cur_p / fname
                    if fp.is_symlink():
                        continue
                    rel_ov = fp.relative_to(overlays_dir).as_posix()
                    st_m = fp.lstat().st_mode
                    fmode = "100755" if (st_m & stat.S_IXUSR) else "100644"
                    disk_overlays[rel_ov] = (fmode, fp)

        locked_ov_paths = [item.get("path") for item in locked_overlays if isinstance(item, dict)]
        if locked_ov_paths != sorted(p for p in locked_ov_paths if isinstance(p, str)):
            violations.append(Violation(rule, rel_lk, "overlays must be sorted in ASCII path order"))
        if sorted(disk_overlays.keys()) != locked_ov_paths:
            violations.append(Violation(rule, rel_lk, "lock.json overlays do not match files under overlays/"))

        for item in locked_overlays:
            if not isinstance(item, dict):
                violations.append(Violation(rule, rel_lk, "overlay entry must be an object"))
                continue
            ov_rel = item.get("path")
            ov_mode = item.get("mode")
            ov_sha = item.get("sha256")
            ov_err = _sdcpp_validate_rel_posix_path(ov_rel)
            if ov_err or ov_mode not in SDCPP_VALID_OVERLAY_MODES:
                violations.append(Violation(rule, rel_lk, f"invalid overlay entry {item!r}: {ov_err or 'bad mode'}"))
                continue
            assert isinstance(ov_rel, str)
            if is_model and SDCPP_MODEL_FORBIDDEN_TARGET_RE.match(ov_rel):
                violations.append(Violation(rule, f"{rel_layer}/overlays/{ov_rel}", f"model overlay touches forbidden target {ov_rel!r}"))
            if not any(_sdcpp_path_matches_prefix(ov_rel, pref) for pref in owned_prefixes):
                violations.append(Violation(rule, f"{rel_layer}/overlays/{ov_rel}", f"overlay {ov_rel!r} outside owned_prefixes"))
            prev_ov_owner = seen_overlays.get(ov_rel)
            if prev_ov_owner is not None:
                violations.append(
                    Violation(rule, f"{rel_layer}/overlays/{ov_rel}", f"duplicate overlay path also declared by {prev_ov_owner!r}")
                )
            else:
                for existing_ov, existing_owner in seen_overlays.items():
                    if existing_ov.startswith(ov_rel + "/") or ov_rel.startswith(existing_ov + "/"):
                        violations.append(
                            Violation(
                                rule,
                                f"{rel_layer}/overlays/{ov_rel}",
                                f"overlay path collides with {existing_ov!r} declared by {existing_owner!r}",
                            )
                        )
                seen_overlays[ov_rel] = layer_id
            layer_targets.add(ov_rel)
            if ov_rel in disk_overlays:
                disk_mode, disk_fp = disk_overlays[ov_rel]
                if disk_mode != ov_mode:
                    violations.append(Violation(rule, f"{rel_lk}:{ov_rel}", f"overlay mode mismatch: disk={disk_mode} lock={ov_mode}"))
                if _sha256_file(disk_fp) != ov_sha:
                    violations.append(Violation(rule, f"{rel_lk}:{ov_rel}", "overlay sha256 mismatch"))

        if is_model:
            for tgt in sorted(layer_targets):
                prev = model_targets.get(tgt)
                if prev is not None and prev != layer_id:
                    violations.append(
                        Violation(rule, rel_layer, f"cross-model overlap on {tgt!r} with {prev!r}")
                    )
                model_targets[tgt] = layer_id

    abi_rel = "src/moe/sd_moe_abi.h"
    abi_path = repo_root / abi_rel
    mirrored_overlay_rel = "patches/sdcpp/sdcpp-pipeline/overlays/include/sd_moe_provider.h"
    mirrored_overlay = repo_root / mirrored_overlay_rel
    if not abi_path.is_file():
        violations.append(Violation(rule, abi_rel, "file not found"))
    elif not mirrored_overlay.is_file():
        violations.append(Violation(rule, mirrored_overlay_rel, "file not found"))
    elif mirrored_overlay.read_bytes() != abi_path.read_bytes():
        violations.append(
            Violation(
                rule,
                abi_rel,
                f"src/moe/sd_moe_abi.h differs byte-for-byte from {mirrored_overlay_rel}",
            )
        )

    return violations


def check_sdcpp_patch_lock_integrity(repo_root: Path) -> List[Violation]:
    """G2: keep the sdcpp patch series/layers, lock metadata, and mirrored ABI in sync."""
    rel_lock = "patches/sdcpp/source.lock"
    lock_path = repo_root / rel_lock
    if not lock_path.is_file():
        return [Violation("sdcpp_patch_lock_integrity", rel_lock, "file not found")]
    try:
        source_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [Violation("sdcpp_patch_lock_integrity", rel_lock, f"invalid JSON: {exc}")]
    if not isinstance(source_lock, dict):
        return [Violation("sdcpp_patch_lock_integrity", rel_lock, "source.lock must be a JSON object")]

    if source_lock.get("prepare_version", 1) == 2:
        return _check_sdcpp_patch_lock_integrity_v2(repo_root, lock_path.parent, rel_lock, source_lock)

    rel_series = "patches/sdcpp/series"
    series_path = repo_root / rel_series
    violations: List[Violation] = []
    if not series_path.is_file():
        return [Violation("sdcpp_patch_lock_integrity", rel_series, "file not found")]

    series_entries = [
        line.strip()
        for line in series_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    locked_patches = source_lock.get("patches")
    if not isinstance(locked_patches, list):
        violations.append(
            Violation("sdcpp_patch_lock_integrity", rel_lock, "`patches` must be an ordered JSON array")
        )
        locked_patches = []
    locked_names = [item.get("name") for item in locked_patches if isinstance(item, dict)]
    if locked_names != series_entries:
        violations.append(
            Violation(
                "sdcpp_patch_lock_integrity",
                rel_lock,
                "source.lock patches do not exactly match patches/sdcpp/series order and names",
            )
        )

    expected_series_sha = source_lock.get("series_sha256")
    actual_series_sha = _sha256_file(series_path)
    if expected_series_sha != actual_series_sha:
        violations.append(
            Violation(
                "sdcpp_patch_lock_integrity",
                rel_lock,
                f"series_sha256 mismatch: lock={expected_series_sha!r}, actual={actual_series_sha}",
            )
        )

    patch_dir = series_path.parent
    listed_names = set(series_entries)
    disk_names = {path.name for path in patch_dir.glob("*.patch")}
    for orphan in sorted(disk_names - listed_names):
        violations.append(
            Violation(
                "sdcpp_patch_lock_integrity",
                f"{patch_dir.relative_to(repo_root).as_posix()}/{orphan}",
                "patch file is not listed in patches/sdcpp/series",
            )
        )
    for missing in sorted(listed_names - disk_names):
        violations.append(
            Violation(
                "sdcpp_patch_lock_integrity",
                rel_series,
                f"series references missing patch `{missing}`",
            )
        )

    if len(locked_patches) == len(series_entries):
        for name, item in zip(series_entries, locked_patches):
            if not isinstance(item, dict):
                violations.append(
                    Violation("sdcpp_patch_lock_integrity", rel_lock, f"patch entry for `{name}` is not an object")
                )
                continue
            patch_path = patch_dir / name
            if not patch_path.is_file():
                continue
            expected_sha = item.get("sha256")
            actual_sha = _sha256_file(patch_path)
            if expected_sha != actual_sha:
                violations.append(
                    Violation(
                        "sdcpp_patch_lock_integrity",
                        f"{rel_lock}:{name}",
                        f"sha256 mismatch: lock={expected_sha!r}, actual={actual_sha}",
                    )
                )

    abi_rel = "src/moe/sd_moe_abi.h"
    abi_path = repo_root / abi_rel
    patch_60 = patch_dir / "60-sd-moe-context.patch"
    if not abi_path.is_file():
        violations.append(Violation("sdcpp_patch_lock_integrity", abi_rel, "file not found"))
    elif not patch_60.is_file():
        violations.append(
            Violation("sdcpp_patch_lock_integrity", "patches/sdcpp/60-sd-moe-context.patch", "file not found")
        )
    else:
        mirrored = _extract_patch_added_file(patch_60, "include/sd_moe_provider.h")
        if mirrored is None:
            violations.append(
                Violation(
                    "sdcpp_patch_lock_integrity",
                    "patches/sdcpp/60-sd-moe-context.patch",
                    "missing added include/sd_moe_provider.h payload",
                )
            )
        elif mirrored != abi_path.read_bytes():
            violations.append(
                Violation(
                    "sdcpp_patch_lock_integrity",
                    abi_rel,
                    "src/moe/sd_moe_abi.h differs byte-for-byte from patch 60 include/sd_moe_provider.h",
                )
            )
    return violations


def _jni_encode_name(value: str) -> str:
    encoded: List[str] = []
    for char in value:
        if char == ".":
            encoded.append("_")
        elif char == "_":
            encoded.append("_1")
        elif char == ";":
            encoded.append("_2")
        elif char == "[":
            encoded.append("_3")
        elif char.isascii() and (char.isalnum()):
            encoded.append(char)
        else:
            encoded.append(f"_0{ord(char):04x}")
    return "".join(encoded)


def _kotlin_jni_symbols(path: Path, repo_root: Path) -> Tuple[set[str], List[Violation]]:
    rel = path.relative_to(repo_root).as_posix()
    package_match = re.search(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_.]*)", path.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    package = package_match.group(1) if package_match else ""
    cleaned = _strip_kotlin_comments_and_strings(path.read_text(encoding="utf-8", errors="replace"))
    tokens = _tokenize_kotlin(cleaned)
    class_opens: Dict[int, str] = {}
    class_keywords = {"class", "interface", "object"}
    identifiers = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for index, (_, token) in enumerate(tokens):
        if token not in class_keywords:
            continue
        name: Optional[str] = None
        depth = 0
        for probe in range(index + 1, len(tokens)):
            probe_token = tokens[probe][1]
            if probe_token in ("(", "[", "<"):
                depth += 1
            elif probe_token in (")", "]", ">"):
                depth = max(0, depth - 1)
            elif probe_token == "{" and depth == 0:
                if name is not None:
                    class_opens[probe] = name
                break
            elif depth == 0 and identifiers.match(probe_token) and name is None:
                # `companion object {}` has no binary class name at this scope.
                if token == "object" and probe_token == "companion":
                    continue
                name = probe_token
            elif depth == 0 and probe_token in (";", "="):
                break

    symbols: set[str] = set()
    violations: List[Violation] = []
    scopes: List[Optional[str]] = []
    for index, (_, token) in enumerate(tokens):
        if token == "{":
            scopes.append(class_opens.get(index))
        elif token == "}":
            if scopes:
                scopes.pop()
        elif token == "external" and index + 2 < len(tokens) and tokens[index + 1][1] == "fun":
            method = tokens[index + 2][1]
            if not identifiers.match(method):
                continue
            class_names = [scope for scope in scopes if scope]
            if not class_names:
                class_names = [path.stem + "Kt"]
            binary_name = "$".join(class_names)
            qualified = f"{package}.{binary_name}" if package else binary_name
            symbols.add(f"Java_{_jni_encode_name(qualified)}_{_jni_encode_name(method)}")
    return symbols, violations


def check_kotlin_cpp_jni_symbol_parity(repo_root: Path) -> List[Violation]:
    """G4: keep Kotlin external methods and C++ JNI exports one-to-one."""
    java_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/java"
    cpp_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/cpp"
    violations: List[Violation] = []
    kotlin_symbols: set[str] = set()
    if not java_dir.is_dir():
        violations.append(Violation("jni_symbol_parity", java_dir.relative_to(repo_root).as_posix(), "directory not found"))
    else:
        for path in sorted(java_dir.rglob("*.kt")):
            symbols, symbol_violations = _kotlin_jni_symbols(path, repo_root)
            kotlin_symbols.update(symbols)
            violations.extend(symbol_violations)

    cpp_symbols: set[str] = set()
    if not cpp_dir.is_dir():
        violations.append(Violation("jni_symbol_parity", cpp_dir.relative_to(repo_root).as_posix(), "directory not found"))
    else:
        for path in sorted(cpp_dir.rglob("*")):
            if not path.is_file() or not is_cpp_file(path.name):
                continue
            text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
            code = strip_string_literals(text)
            cpp_symbols.update(re.findall(r"\bJava_com_mobiinfer_demo_[A-Za-z0-9_]+(?=\s*\()", code))

    for symbol in sorted(kotlin_symbols - cpp_symbols):
        violations.append(
            Violation("jni_symbol_parity", "Android-App/MobiInfer-Android/app/src/main", f"Kotlin external method has no C++ export `{symbol}`")
        )
    for symbol in sorted(cpp_symbols - kotlin_symbols):
        violations.append(
            Violation("jni_symbol_parity", "Android-App/MobiInfer-Android/app/src/main/cpp", f"C++ JNI export has no Kotlin external method `{symbol}`")
        )

    source_root = repo_root / "Android-App/MobiInfer-Android/app/src"
    if source_root.is_dir():
        for path in sorted(source_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".java", ".kt", ".xml"}:
                continue
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            raw_lines = raw_text.splitlines()
            text = raw_text
            if path.suffix.lower() in {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}:
                text = strip_c_like_comments_full(text)
            elif path.suffix.lower() in {".java", ".kt"}:
                if is_test_path(path.relative_to(repo_root).as_posix()):
                    continue
                text = _strip_kotlin_comments_preserving_strings(text)
            for lineno, line in enumerate(text.splitlines(), 1):
                raw_line = raw_lines[lineno - 1] if lineno <= len(raw_lines) else line
                if ANDROID_DATA_PATH_RE.search(line) and not _has_line_or_prev_comment(
                    raw_line, raw_lines, lineno, ALLOW_ANDROID_DATA_PATH_COMMENT_RE
                ):
                    violations.append(
                        Violation(
                            "no_hardcoded_android_data_path",
                            f"{path.relative_to(repo_root).as_posix()}:{lineno}",
                            "hard-coded /data/user/0/ or /data/data/ path, inject Context.filesDir instead",
                        )
                    )
    return violations


def check_gradle_v86_inputs_and_kleidiai(repo_root: Path) -> List[Violation]:
    """G10: verify buildGgmlCpu_v86 stages into build/, declares source inputs, and forwards KLEIDIAI_SRC."""
    rel = "Android-App/MobiInfer-Android/app/build.gradle.kts"
    path = repo_root / rel
    if not path.is_file():
        return []

    text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r'tasks\.register\s*\(\s*"buildGgmlCpu_v86"\s*\)\s*\{', text)
    if not m:
        return []

    # Extract balanced task block starting at `{`.
    start_idx = m.end() - 1
    depth = 0
    end_idx = len(text)
    for pos in range(start_idx, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = pos + 1
                break
    block = text[start_idx:end_idx]
    task_line = text[: m.start()].count("\n") + 1

    violations: List[Violation] = []
    if re.search(r'src/main/jniLibs/[^\n"]*libggml-cpu-v86\.so', block):
        violations.append(
            Violation(
                "gradle_v86_task_hygiene",
                f"{rel}:{task_line}",
                "buildGgmlCpu_v86 must stage output under build/ (not src/main/jniLibs/) "
                "so `./gradlew clean` removes stale artifacts",
            )
        )
    if not re.search(r"\binputs\.(?:dir|file|files)\s*\(", block):
        violations.append(
            Violation(
                "gradle_v86_task_hygiene",
                f"{rel}:{task_line}",
                "buildGgmlCpu_v86 must declare C++/CMake source inputs (`inputs.dir`/`inputs.files`) "
                "to prevent permanent UP-TO-DATE stale libggml-cpu-v86.so",
            )
        )
    if "KLEIDIAI_SRC" not in block or "FETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD" not in block:
        violations.append(
            Violation(
                "gradle_v86_task_hygiene",
                f"{rel}:{task_line}",
                "buildGgmlCpu_v86 must forward `KLEIDIAI_SRC` via "
                "`-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD=` for offline builds",
            )
        )

    return violations


def check_no_mutable_static_and_gradle_ssot(repo_root: Path) -> List[Violation]:
    """G10: enforce static-state ratchets and one Android toolchain source of truth."""
    rel = "Android-App/MobiInfer-Android/app/build.gradle.kts"
    path = repo_root / rel
    violations: List[Violation] = []
    if not path.is_file():
        violations.append(Violation("gradle_toolchain_ssot", rel, "file not found"))
    else:
        text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
        env_sources = re.findall(r"System\.getenv\s*\(\s*[\"']HEXAGON_TOOLS_ROOT[\"']\s*\)", text)
        if len(env_sources) != 1:
            violations.append(
                Violation(
                    "gradle_toolchain_ssot",
                    rel,
                    "HEXAGON_TOOLS_ROOT must have exactly one environment lookup",
                )
            )
        # Read the selected versions from Gradle so an upgrade only edits one file.
        for name, value_pattern in (
            ("MOBI_NDK_VERSION", r"\d+(?:\.\d+)+"),
            ("MOBI_CMAKE_VERSION", r"\d+(?:\.\d+)+"),
            ("MOBI_HEXAGON_TOOLS_RELATIVE", r"tools/HEXAGON_Tools"),
        ):
            values = re.findall(
                rf'\bprivate\s+(?:const\s+)?val\s+{name}\s*=\s*"({value_pattern})"', text
            )
            if len(values) != 1 or len(re.findall(rf"(?<![\w.]){re.escape(values[0])}(?![\w.])", text)) != 1:
                violations.append(
                    Violation("gradle_toolchain_ssot", rel, f"{name} must have exactly one literal source")
                )
        if not re.search(r"\bndkVersion\s*=\s*MOBI_NDK_VERSION\b", text):
            violations.append(
                Violation("gradle_toolchain_ssot", rel, "android.ndkVersion must consume MOBI_NDK_VERSION")
            )

    server_dir = repo_root / "tools/server"
    if server_dir.is_dir():
        for server_path in sorted(server_dir.glob("*.cpp")) + sorted(server_dir.glob("*.h")):
            text = strip_c_like_comments_full(server_path.read_text(encoding="utf-8", errors="replace"))
            if "httplib::Server" in text and "set_exception_handler" not in text:
                violations.append(
                    Violation(
                        "server_exception_handler",
                        server_path.relative_to(repo_root).as_posix(),
                        "httplib::Server usage must register set_exception_handler",
                    )
                )
    return violations


def check_no_raw_newstringutf(repo_root: Path) -> List[Violation]:
    """G3: forbid raw NewStringUTF() and bare Get*ArrayElements() in Android JNI C++."""
    cpp_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/cpp"
    if not cpp_dir.is_dir():
        return []

    violations: List[Violation] = []
    for path in sorted(cpp_dir.rglob("*")):
        if not path.is_file() or not is_cpp_file(path.name):
            continue
        rel = path.relative_to(repo_root).as_posix()
        if is_test_path(rel):
            continue
        text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
        is_guard_hdr = rel.endswith("/jni_guard.h")
        for lineno, line in enumerate(text.splitlines(), 1):
            code = strip_string_literals(line)
            if RAW_NEW_STRING_UTF_RE.search(code):
                violations.append(
                    Violation(
                        "no_raw_newstringutf",
                        f"{rel}:{lineno}",
                        "raw env->NewStringUTF() aborts under CheckJNI on 4-byte UTF-8/Emoji; "
                        "use jni_utf8::new_jstring()",
                    )
                )
            if not is_guard_hdr and RAW_GET_ARRAY_ELEMENTS_RE.search(code):
                violations.append(
                    Violation(
                        "no_raw_jni_array_elements",
                        f"{rel}:{lineno}",
                        "bare Get*ArrayElements() leaks or crashes on exception/early return; "
                        "use ScopedJni*ArrayElements from jni_guard.h",
                    )
                )
    return violations


def check_no_hexagon_arch_upward_clamp(repo_root: Path) -> List[Violation]:
    """Reject legacy mappings and upward fallback while allowing valid v73 devices."""
    violations: List[Violation] = []
    upward_value = r"(?:HexagonHtpArch::V73|HexagonArch\.V73|V73|73)\b"
    legacy = r"\bSM(?:8350|8450|8475)\b"
    legacy_map = re.compile(
        rf"(?:{legacy}[^;\n{{}}]{{0,100}}{upward_value}|"
        rf"{upward_value}[^;\n{{}}]{{0,100}}{legacy})", re.I,
    )
    legacy_return = re.compile(
        rf"{legacy}[^;{{}}]{{0,180}}\{{?\s*return\s+{upward_value}", re.I,
    )
    low_arch = re.compile(r"\b(?:arch|opt_arch|raw_arch|hexagon_arch)\s*<=?\s*(?:73|V73)\b", re.I)
    promoted = re.compile(rf"(?:\breturn\b|(?<![=<>!])=|\?|(?<!:):)\s*{upward_value}", re.I)
    failed_probe = re.compile(
        r"\b(?:query|detect|probe|fallback|unknown|failed|failure|htpdrv_get_arch)\b|"
        r"\b(?:err|rc)\s*!=\s*0\b", re.I,
    )

    for directory, subdirs, filenames in os.walk(repo_root):
        # Build directories can contain entire exports of unpatched third-party code.
        subdirs[:] = sorted(d for d in subdirs if d not in {
            ".git", ".gradle", ".cxx", "build", "third_party", "test", "tests",
        })
        for name in sorted(filenames):
            path = Path(directory) / name
            rel = path.relative_to(repo_root).as_posix()
            is_patch = rel.startswith("patches/sdcpp/") and path.suffix == ".patch"
            if not (is_cpp_file(name) or path.suffix == ".kt" or is_patch):
                continue
            if path.is_symlink() or is_test_path(rel):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "73" not in text:
                continue
            added = set()
            if is_patch:
                # Keep context to recognise the enclosing condition, but only
                # report newly introduced code, never deleted or context lines.
                patch = text.splitlines()
                added = {i for i, line in enumerate(patch) if line.startswith("+") and not line.startswith("+++")}
                text = "\n".join(line[1:] if line.startswith((" ", "+")) else "" for line in patch)
            lines = strip_c_like_comments_full(text).splitlines()
            for index, raw in enumerate(lines):
                if "73" not in raw or (is_patch and index not in added):
                    continue
                window = "\n".join(lines[max(0, index - 4):index + 1])
                code = strip_string_literals(raw)
                reason = None
                if legacy_map.search(raw) or (promoted.search(code) and legacy_return.search(window)):
                    reason = "SM8350/SM8450/SM8475 must never map to v73"
                elif promoted.search(code):
                    # A preceding low-arch branch can already have returned
                    # before a valid v73 equality check in the next branch.
                    before = strip_string_literals("\n".join(lines[max(0, index - 4):index]))
                    previous = re.split(r"\}|\breturn\b[^;]*;|\belse\b", before)[-1] + "\n" + code
                    if low_arch.search(previous):
                        reason = "an architecture below v73 must not be promoted to v73"
                    elif failed_probe.search(code) or (
                        re.search(r"\b(?:opt_arch|raw_arch|hexagon_arch)\s*=", code)
                        and failed_probe.search(previous)
                    ):
                        reason = "probe/query failure must not fall back upward to v73"
                if reason:
                    violations.append(Violation("no_hexagon_arch_upward_clamp", f"{rel}:{index + 1}", reason))
    return violations


def _match_duplicate_ram_threshold(code: str) -> Optional[str]:
    """Return a diagnostic message if `code` duplicates a physical RAM tier threshold."""
    if not code.strip() or not _may_contain_ram_threshold(code):
        return None
    if RAM_TIER_CONST_DEF_RE.search(code):
        return (
            "duplicate RAM tier threshold constant outside `common/ram_tier.h` / `RamTier.kt` "
            "(reuse `mobiinfer::RamTier` / `RamTier.fromBytes`)"
        )
    if RAM_TIER_BYTE_LITERAL_RE.search(code) or RAM_TIER_GIB_EXPR_RE.search(code):
        return (
            "hardcoded 5-band physical RAM cutoff literal outside `common/ram_tier.h` / `RamTier.kt` "
            "(reuse `mobiinfer::RamTier` / `RamTier.fromBytes`)"
        )
    if (
        RAM_GB_CMP_RE.search(code)
        or RAM_MB_CMP_RE.search(code)
        or RAM_BYTES_CMP_RE.search(code)
        or RAM_DIV_CMP_RE.search(code)
    ):
        return (
            "hardcoded physical RAM tier comparison outside `common/ram_tier.h` / `RamTier.kt` "
            "(delegate to `mobiinfer::ram_tier_from_bytes` / `RamTier.fromBytes` or add `// ci-allow-ram-threshold`)"
        )
    return None


def check_no_duplicate_ram_thresholds(repo_root: Path) -> List[Violation]:
    """Keep 5-band physical RAM tier thresholds in one SSOT (`common/ram_tier.h` & `RamTier.kt`)."""
    violations: List[Violation] = []

    cpp_ssot = repo_root / RAM_TIER_CPP_SSOT
    kt_ssot = repo_root / RAM_TIER_KT_SSOT
    if not cpp_ssot.is_file():
        violations.append(
            Violation("no_duplicate_ram_thresholds", RAM_TIER_CPP_SSOT, "RAM tier SSOT file not found")
        )
    if not kt_ssot.is_file():
        violations.append(
            Violation("no_duplicate_ram_thresholds", RAM_TIER_KT_SSOT, "RAM tier SSOT file not found")
        )
    if cpp_ssot.is_file() and kt_ssot.is_file():
        cpp_text = strip_c_like_comments_full(cpp_ssot.read_text(encoding="utf-8", errors="replace"))
        kt_text = _strip_kotlin_comments_and_strings(kt_ssot.read_text(encoding="utf-8", errors="replace"))
        for cpp_name, kt_name in (
            ("kRamTier6GbBytes", "SIX_GB"),
            ("kRamTier12GbBytes", "TWELVE_GB"),
            ("kRamTier16GbBytes", "SIXTEEN_GB"),
            ("kRamTier24GbBytes", "TWENTY_FOUR_GB"),
        ):
            m_cpp = re.search(rf"\b{cpp_name}\s*=\s*([0-9_]+)", cpp_text)
            m_kt = re.search(rf"\b{kt_name}\s*=\s*([0-9_]+)", kt_text)
            if not m_cpp:
                violations.append(
                    Violation(
                        "no_duplicate_ram_thresholds",
                        RAM_TIER_CPP_SSOT,
                        f"missing SSOT threshold constant `{cpp_name}`",
                    )
                )
            if not m_kt:
                violations.append(
                    Violation(
                        "no_duplicate_ram_thresholds",
                        RAM_TIER_KT_SSOT,
                        f"missing SSOT threshold constant `{kt_name}`",
                    )
                )
            if m_cpp and m_kt:
                v_cpp = int(m_cpp.group(1).replace("_", ""))
                v_kt = int(m_kt.group(1).replace("_", ""))
                if v_cpp != v_kt:
                    violations.append(
                        Violation(
                            "no_duplicate_ram_thresholds",
                            RAM_TIER_KT_SSOT,
                            f"RAM tier SSOT mismatch: {RAM_TIER_CPP_SSOT}:{cpp_name}={v_cpp} vs "
                            f"{RAM_TIER_KT_SSOT}:{kt_name}={v_kt}",
                        )
                    )

    skip_dirs = {
        ".git", ".gradle", ".cxx", "build", "third_party", "vendor",
        "test", "tests", "androidTest", "docs", "scripts", "exps",
    }
    for directory, subdirs, filenames in os.walk(repo_root):
        at_root = Path(directory) == repo_root
        subdirs[:] = sorted(
            d for d in subdirs if d not in skip_dirs and not (at_root and d == "models")
        )
        for name in sorted(filenames):
            path = Path(directory) / name
            rel = path.relative_to(repo_root).as_posix()
            is_patch = rel.startswith("patches/sdcpp/") and path.suffix == ".patch"
            is_kt = path.suffix == ".kt"
            is_java = path.suffix == ".java"
            if not (is_cpp_file(name) or is_kt or is_java or is_patch):
                continue
            if path.is_symlink() or is_test_path(rel) or name.endswith(("Test.kt", "Test.java")):
                continue
            if rel in RAM_TIER_SSOT_FILES:
                continue

            raw_text = path.read_text(encoding="utf-8", errors="replace")
            if not _may_contain_ram_threshold(raw_text):
                continue

            raw_lines = raw_text.splitlines()
            added_indices: Optional[set[int]] = None
            if is_patch:
                added_indices = {
                    i for i, ln in enumerate(raw_lines) if ln.startswith("+") and not ln.startswith("+++")
                }
                recon = "\n".join(ln[1:] if ln.startswith((" ", "+")) else "" for ln in raw_lines)
                clean_lines = strip_c_like_comments_full(recon).splitlines()
            elif is_kt:
                clean_lines = _strip_kotlin_comments_and_strings(raw_text).splitlines()
            else:
                clean_lines = strip_c_like_comments_full(raw_text).splitlines()

            for idx, clean in enumerate(clean_lines):
                if added_indices is not None and idx not in added_indices:
                    continue
                code = clean if is_kt else strip_string_literals(clean)
                reason = _match_duplicate_ram_threshold(code)
                if not reason:
                    continue
                raw_line = raw_lines[idx] if idx < len(raw_lines) else clean
                if is_patch and raw_line.startswith("+"):
                    raw_line = raw_line[1:]
                if _has_line_or_prev_comment(raw_line, raw_lines, idx + 1, ALLOW_RAM_THRESHOLD_COMMENT_RE):
                    continue
                violations.append(Violation("no_duplicate_ram_thresholds", f"{rel}:{idx + 1}", reason))

    return violations


def _match_kotlin_model_id_prefix_branching(code: str, *, strict_scope: bool, include_bare_id: bool) -> Optional[str]:
    """Return diagnostic message if a comment-stripped Kotlin/Java line branches on model ID strings."""
    if not code.strip():
        return None
    if strict_scope or include_bare_id:
        if KT_STRICT_ID_PREFIX_METHOD_RE.search(code):
            return (
                "hardcoded model-ID prefix/substring branching forbidden "
                "(declare requirements in ModelCapabilitySpec instead)"
            )
    elif KT_MODEL_ID_PREFIX_METHOD_RE.search(code):
        return (
            "hardcoded model-ID prefix/substring branching forbidden "
            "(declare requirements in ModelCapabilitySpec instead)"
        )

    if strict_scope and KT_STRICT_ID_LITERAL_EQ_RE.search(code):
        return (
            "hardcoded model-ID string literal comparison forbidden in capability/compatibility modules "
            "(declare requirements in ModelCapabilitySpec instead)"
        )
    if KT_MODEL_ID_FAMILY_EQ_RE.search(code):
        return (
            "hardcoded model-ID family string comparison forbidden "
            "(declare requirements in ModelCapabilitySpec instead)"
        )

    for m in KT_FAMILY_LITERAL_MATCH_RE.finditer(code):
        recv = m.group("recv")
        if not strict_scope and _NON_MODEL_ID_ARCH_RECV_RE.search(recv):
            continue
        return (
            "hardcoded model-family string prefix/substring branching forbidden "
            "(declare requirements in ModelCapabilitySpec instead)"
        )
    return None


def _match_cpp_model_id_prefix_branching(code: str) -> Optional[str]:
    """Return diagnostic message if a comment-stripped C/C++ line branches on model ID strings."""
    if not code.strip():
        return None
    if CPP_MODEL_ID_CSTR_FN_RE.search(code) or CPP_MODEL_ID_STDSTR_FN_RE.search(code):
        return (
            "hardcoded C/C++ model-ID prefix/substring branching forbidden "
            "(route capability checks through declarative ModelCapabilitySpec / C ABI profile)"
        )
    for m in CPP_FAMILY_CSTR_FN_RE.finditer(code):
        if _CPP_ARCH_ARG_RE.search(m.group("args")):
            continue
        return (
            "hardcoded C/C++ model-family string matching forbidden "
            "(route capability checks through declarative ModelCapabilitySpec / C ABI profile)"
        )
    return None


def _check_diff_model_id_prefix_branching(
    repo_root: Path,
    added_lines: Sequence[DiffLine],
    cache: Dict[str, List[str]],
    stripped_cache: Dict[str, List[str]],
    *,
    skip_strict_files: bool = False,
) -> List[Violation]:
    """Diff-ratchet guard blocking new model-ID prefix/substring branching in Android Java/C++."""
    violations: List[Violation] = []
    kotlin_app_prefix = "Android-App/MobiInfer-Android/app/src/main/java/"
    android_cpp_prefix = "Android-App/MobiInfer-Android/app/src/main/cpp/"
    kotlin_preserve_cache: Dict[str, List[str]] = {}

    for dl in added_lines:
        path = dl.path.replace("\\", "/")
        loc = f"{path}:{dl.line_no}"
        name = Path(path).name
        if is_test_path(path) or name.endswith(("Test.kt", "Test.java")):
            continue

        is_strict = path.startswith(CAPABILITY_PACKAGE_PREFIX) or path == RUNTIME_MODEL_COMPAT_REL
        if skip_strict_files and is_strict:
            continue

        if path.startswith(kotlin_app_prefix) and path.endswith((".kt", ".java")):
            flines = _load_file_lines(repo_root, path, cache)
            if path not in kotlin_preserve_cache:
                if flines:
                    kotlin_preserve_cache[path] = _strip_kotlin_comments_preserving_strings(
                        "\n".join(flines)
                    ).split("\n")
                else:
                    kotlin_preserve_cache[path] = []
            cleaned_lines = kotlin_preserve_cache[path]
            if 1 <= dl.line_no <= len(cleaned_lines):
                code = cleaned_lines[dl.line_no - 1]
            else:
                code = _strip_kotlin_comments_preserving_strings(dl.text)

            reason = _match_kotlin_model_id_prefix_branching(
                code,
                strict_scope=is_strict,
                include_bare_id=(is_strict or path == MODEL_INFO_REL),
            )
            if reason and (
                is_strict
                or not _has_line_or_prev_comment(dl.text, flines, dl.line_no, ALLOW_MODEL_ID_COMMENT_RE)
            ):
                violations.append(Violation("diff_no_new_model_id_prefix_branching", loc, reason))
            continue

        if path.startswith(android_cpp_prefix) and is_cpp_file(path):
            flines = _load_file_lines(repo_root, path, cache)
            stripped_flines = _load_stripped_file_lines(flines, path, stripped_cache)
            if 1 <= dl.line_no <= len(stripped_flines):
                code = stripped_flines[dl.line_no - 1]
            else:
                code = strip_line_comments(dl.text)

            reason = _match_cpp_model_id_prefix_branching(code)
            if reason and not _has_line_or_prev_comment(
                dl.text, flines, dl.line_no, ALLOW_MODEL_ID_COMMENT_RE
            ):
                violations.append(Violation("diff_no_new_model_id_prefix_branching", loc, reason))

    return violations


def check_no_new_model_id_prefix_branching(
    repo_root: Path,
    base_ref: Optional[str] = None,
    *,
    added_lines: Optional[Sequence[DiffLine]] = None,
    file_cache: Optional[Dict[str, List[str]]] = None,
) -> List[Violation]:
    """Enforce zero model-ID prefix branching in capability/ & RuntimeModelCompatibility.kt,
    and (when `base_ref` or `added_lines` is provided) ratchet Android Java/C++ diffs.
    """
    violations: List[Violation] = []

    cap_dir = repo_root / CAPABILITY_PACKAGE_PREFIX
    if not cap_dir.is_dir():
        violations.append(
            Violation(
                "no_model_id_prefix_branching",
                CAPABILITY_PACKAGE_PREFIX.rstrip("/"),
                "capability package directory not found",
            )
        )
        strict_files: List[Path] = []
    else:
        strict_files = sorted(
            p for p in cap_dir.rglob("*") if p.is_file() and p.suffix in (".kt", ".java")
        )
        if not strict_files:
            violations.append(
                Violation(
                    "no_model_id_prefix_branching",
                    CAPABILITY_PACKAGE_PREFIX.rstrip("/"),
                    "no Kotlin/Java source files found under capability/",
                )
            )

    runtime_compat_path = repo_root / RUNTIME_MODEL_COMPAT_REL
    if not runtime_compat_path.is_file():
        violations.append(
            Violation(
                "no_model_id_prefix_branching",
                RUNTIME_MODEL_COMPAT_REL,
                "file not found",
            )
        )
    else:
        strict_files.append(runtime_compat_path)

    for path in strict_files:
        rel = path.relative_to(repo_root).as_posix()
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        cleaned = _strip_kotlin_comments_preserving_strings(raw_text)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            reason = _match_kotlin_model_id_prefix_branching(
                line, strict_scope=True, include_bare_id=True
            )
            if reason:
                violations.append(Violation("no_model_id_prefix_branching", f"{rel}:{lineno}", reason))

    if added_lines is None and base_ref:
        diff_text = git_diff_against_base(repo_root, base_ref)
        added_lines = parse_added_diff_lines(diff_text)

    if added_lines is not None:
        cache: Dict[str, List[str]] = file_cache if file_cache is not None else {}
        stripped_cache: Dict[str, List[str]] = {}
        violations.extend(
            _check_diff_model_id_prefix_branching(
                repo_root, added_lines, cache, stripped_cache, skip_strict_files=True
            )
        )

    return violations


def run_repo_invariants(repo_root: Path) -> List[Violation]:
    violations: List[Violation] = []
    violations.extend(check_build_gradle_legacy_packaging(repo_root))
    violations.extend(check_manifest_fgs_exported(repo_root))
    violations.extend(check_probe_process_guards(repo_root))
    violations.extend(check_strings_xml_parity(repo_root))
    violations.extend(check_kotlin_jni_visibility(repo_root))
    violations.extend(check_layout_recyclerview_in_scrollview(repo_root))
    violations.extend(check_imagegen_abi_test_present(repo_root))
    violations.extend(check_env_parser_no_atoi(repo_root))
    violations.extend(check_kotlin_suspend_run_catching(repo_root))
    violations.extend(check_sampling_defaults_parity(repo_root))
    violations.extend(check_workflow_yaml_integrity(repo_root))
    violations.extend(check_gradle_v86_inputs_and_kleidiai(repo_root))
    violations.extend(check_sdcpp_patch_lock_integrity(repo_root))
    violations.extend(check_kotlin_cpp_jni_symbol_parity(repo_root))
    violations.extend(check_no_mutable_static_and_gradle_ssot(repo_root))
    violations.extend(check_no_hexagon_arch_upward_clamp(repo_root))
    violations.extend(check_no_duplicate_ram_thresholds(repo_root))
    violations.extend(check_no_new_model_id_prefix_branching(repo_root))

    violations.extend(check_no_raw_newstringutf(repo_root))
    violations.extend(check_ctest_and_host_test_registration(repo_root))
    return violations


# ---------------------------------------------------------------------------
# Diff-ratchet checks (newly added '+' lines only)
# ---------------------------------------------------------------------------

def parse_diff_events(diff_text: str) -> List[OuterDiffEvent]:
    events: List[OuterDiffEvent] = []
    old_file = ""
    new_file = ""
    old_line = 0
    new_line = 0
    in_hunk = False
    old_rem = 0
    new_rem = 0

    for raw in diff_text.splitlines():
        if not in_hunk:
            if raw.startswith("diff --git "):
                old_file = ""
                new_file = ""
                continue
            if raw.startswith("--- "):
                path = raw[4:].strip().split("\t", 1)[0]
                if path.startswith("a/"):
                    path = path[2:]
                old_file = "" if path == "/dev/null" else path
                continue
            if raw.startswith("+++ "):
                path = raw[4:].strip().split("\t", 1)[0]
                if path.startswith("b/"):
                    path = path[2:]
                new_file = "" if path == "/dev/null" else path
                continue
            if raw.startswith("@@ "):
                m = HUNK_HEADER_RE.match(raw)
                if m:
                    old_line = int(m.group(1))
                    old_rem = int(m.group(2)) if m.group(2) is not None else 1
                    new_line = int(m.group(3))
                    new_rem = int(m.group(4)) if m.group(4) is not None else 1
                    in_hunk = (old_rem > 0 or new_rem > 0)
                continue
            continue

        if raw.startswith("+"):
            if new_file:
                events.append(OuterDiffEvent(new_file, "+", new_line, raw[1:]))
            new_line += 1
            new_rem -= 1
        elif raw.startswith("-"):
            target_old = old_file or new_file
            if target_old:
                events.append(OuterDiffEvent(target_old, "-", old_line, raw[1:]))
            old_line += 1
            old_rem -= 1
        elif raw.startswith(" ") or (raw == "" and old_rem > 0 and new_rem > 0):
            old_line += 1
            new_line += 1
            old_rem -= 1
            new_rem -= 1
        elif raw.startswith("\\"):
            # "\ No newline at end of file" does not consume hunk line counts.
            continue
        else:
            # Unexpected header line ends hunk gracefully.
            in_hunk = False
            if raw.startswith("diff --git "):
                old_file = ""
                new_file = ""
            continue

        if old_rem <= 0 and new_rem <= 0:
            in_hunk = False

    return events


def parse_added_diff_lines(diff_text: str) -> List[DiffLine]:
    return [
        DiffLine(ev.path, ev.line_no, ev.text)
        for ev in parse_diff_events(diff_text)
        if ev.kind == "+"
    ]


def _load_file_lines(repo_root: Path, rel_path: str, cache: Dict[str, List[str]]) -> List[str]:
    if rel_path not in cache:
        path = repo_root / rel_path
        if path.is_file():
            cache[rel_path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            cache[rel_path] = []
    return cache[rel_path]


def _load_stripped_file_lines(
    flines: Sequence[str], rel_path: str, stripped_cache: Dict[str, List[str]]
) -> List[str]:
    if rel_path not in stripped_cache:
        if flines:
            stripped_cache[rel_path] = strip_c_like_comments_full("\n".join(flines)).split("\n")
        else:
            stripped_cache[rel_path] = []
    return stripped_cache[rel_path]


def _context_window(flines: Sequence[str], line_no: int, before: int = 40, after: int = 10) -> str:
    if not flines:
        return ""
    idx = max(0, min(len(flines) - 1, line_no - 1))
    lo = max(0, idx - before)
    hi = min(len(flines), idx + after + 1)
    return "\n".join(flines[lo:hi])


def _enclosing_llama_context_method(flines: Sequence[str], line_no: int) -> Optional[str]:
    if not flines:
        return None
    idx = max(0, min(len(flines) - 1, line_no - 1))
    for k in range(idx, -1, -1):
        raw = flines[k]
        m = CONTEXT_METHOD_HDR_RE.match(raw)
        if m:
            return m.group(1)
        if raw.startswith("}") and k < idx:
            return None
    return None


def _is_unchecked_sched_reserve(code_line: str, stripped_flines: Sequence[str], line_no: int) -> bool:
    if not UNCHECKED_SCHED_RESERVE_LINE_RE.match(code_line):
        return False
    # Check whether the previous non-empty, non-comment line continues a condition/assignment.
    if stripped_flines:
        idx = max(0, min(len(stripped_flines) - 1, line_no - 1))
        for k in range(idx - 1, max(-1, idx - 6), -1):
            prev = stripped_flines[k].strip()
            if not prev:
                continue
            if CHECKED_PREV_LINE_END_RE.search(prev):
                return False
            break
    return True


def _has_line_or_prev_comment(
    raw_line: str, flines: Sequence[str], line_no: int, pattern: re.Pattern[str]
) -> bool:
    if pattern.search(raw_line):
        return True
    if flines and line_no >= 2:
        prev_idx = min(len(flines) - 1, line_no - 2)
        if pattern.search(flines[prev_idx]):
            return True
    return False


def _active_pp_conditions(stripped_flines: Sequence[str], line_no: int) -> List[Tuple[str, List[str]]]:
    """Track active enclosing #if/#ifdef/#ifndef/#elif/#else/#endif frames at 1-based `line_no`."""
    stack: List[Tuple[str, List[str]]] = []
    limit = min(len(stripped_flines), max(0, line_no - 1))
    i = 0
    while i < limit:
        raw = stripped_flines[i]
        joined = raw
        while joined.rstrip().endswith("\\") and i + 1 < limit:
            i += 1
            joined = joined.rstrip()[:-1] + " " + stripped_flines[i]
        m = PP_DIRECTIVE_RE.match(joined)
        if m:
            kind = m.group(1)
            expr = m.group(2).strip()
            if kind == "if":
                stack.append((expr, []))
            elif kind == "ifdef":
                sym = expr.split()[0] if expr else ""
                stack.append((f"defined({sym})", []))
            elif kind == "ifndef":
                sym = expr.split()[0] if expr else ""
                stack.append((f"!defined({sym})", []))
            elif kind == "elif":
                if stack:
                    prev_active, priors = stack.pop()
                    stack.append((expr, priors + ([prev_active] if prev_active else [])))
                else:
                    stack.append((expr, []))
            elif kind == "else":
                if stack:
                    prev_active, priors = stack.pop()
                    stack.append(("", priors + ([prev_active] if prev_active else [])))
                else:
                    stack.append(("", []))
            elif kind == "endif":
                if stack:
                    stack.pop()
        i += 1
    return stack


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps_whole = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    wraps_whole = False
                    break
        if wraps_whole and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_op(expr: str, op: str) -> List[str]:
    """Split `expr` on top-level 2-char operator (`||` or `&&`) outside parentheses."""
    parts: List[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and expr[i : i + len(op)] == op:
            parts.append(expr[start:i].strip())
            i += len(op)
            start = i
            continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _pp_expr_satisfies(expr: str, leaf_pred) -> bool:
    """Evaluate whether a C preprocessor `#if` expression guarantees `leaf_pred`.

    Handles arbitrary nested parentheses, conjunction (`&&`: any branch suffices), and
    disjunction (`||`: every branch must satisfy `leaf_pred`, preventing bypasses such as
    `#if !defined(__ANDROID__) || defined(ENABLE_URING)`).
    """
    s = _strip_outer_parens(expr)
    if not s:
        return False
    or_parts = _split_top_level_op(s, "||")
    if len(or_parts) > 1:
        return all(_pp_expr_satisfies(p, leaf_pred) for p in or_parts)
    and_parts = _split_top_level_op(s, "&&")
    if len(and_parts) > 1:
        return any(_pp_expr_satisfies(p, leaf_pred) for p in and_parts)
    return bool(leaf_pred(s))


def _is_pure_android_cond(expr: str) -> bool:
    s = _strip_outer_parens(expr)
    return bool(re.fullmatch(r"(?:defined\s*\(\s*__ANDROID__\s*\)|defined\s+__ANDROID__)", s))


def _is_non_android_pp_guarded(active_frames: Sequence[Tuple[str, List[str]]]) -> bool:
    for active_expr, prior_exprs in active_frames:
        if active_expr and _pp_expr_satisfies(
            active_expr, lambda leaf: bool(NOT_DEFINED_ANDROID_RE.fullmatch(leaf))
        ):
            return True
        if any(_is_pure_android_cond(p) for p in prior_exprs):
            return True
    return False


def _is_android_api26_pp_guarded(active_frames: Sequence[Tuple[str, List[str]]]) -> bool:
    if _is_non_android_pp_guarded(active_frames):
        return True
    for active_expr, _ in active_frames:
        if active_expr and _pp_expr_satisfies(
            active_expr,
            lambda leaf: bool(
                ANDROID_API26_GUARD_RE.search(leaf) or NOT_DEFINED_ANDROID_RE.fullmatch(leaf)
            ),
        ):
            return True
    return False


def _local_function_window(stripped_flines: Sequence[str], line_no: int, before: int = 40, after: int = 5) -> str:
    """Return local lines around `line_no`, stopping backwards at an enclosing top-level `}`."""
    if not stripped_flines:
        return ""
    idx = max(0, min(len(stripped_flines) - 1, line_no - 1))
    lo = max(0, idx - before)
    start = idx
    for k in range(idx - 1, lo - 1, -1):
        if stripped_flines[k].startswith("}"):
            break
        start = k
    hi = min(len(stripped_flines), idx + after + 1)
    return "\n".join(stripped_flines[start:hi])


def _kotlin_catch_handles_cancellation(cleaned_lines: Sequence[str], line_no: int) -> bool:
    """Return True if a broad Kotlin catch at 1-based `line_no` preserves CancellationException."""
    if not (1 <= line_no <= len(cleaned_lines)):
        return False
    idx = line_no - 1

    # 1. Preceding sibling `catch (...: CancellationException)` on the same `try` statement.
    for k in range(idx - 1, max(-1, idx - 25), -1):
        prev = cleaned_lines[k]
        if KOTLIN_CANCEL_CATCH_RE.search(prev):
            return True
        if re.search(r"\btry\s*\{", prev):
            break

    # 2. Scan the catch block body from its opening `{` to matching `}`.
    catch_var = ""
    m_var = re.search(r"\bcatch\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", cleaned_lines[idx])
    if m_var:
        catch_var = m_var.group(1)

    body_parts: List[str] = []
    started = False
    depth = 0
    for k in range(idx, min(len(cleaned_lines), idx + 60)):
        seg = cleaned_lines[k]
        if k == idx:
            m_c = KOTLIN_BROAD_CATCH_RE.search(seg)
            if m_c:
                seg = seg[m_c.end() :]
        for ch in seg:
            if ch == "{":
                depth += 1
                started = True
                body_parts.append(ch)
            elif ch == "}":
                depth -= 1
                body_parts.append(ch)
                if started and depth <= 0:
                    break
            elif started:
                body_parts.append(ch)
        body_parts.append("\n")
        if started and depth <= 0:
            break

    body = "".join(body_parts)
    if "CancellationException" in body:
        return True
    if catch_var and re.search(rf"\bthrow\s+{re.escape(catch_var)}\b", body):
        return True
    return False


def _is_kotlin_activity_or_service(rel_path: str, cleaned_text: str) -> bool:
    name = Path(rel_path).name
    if re.search(r"(?:Activity|Service)\.kt$", name):
        return True
    return bool(KOTLIN_ACTIVITY_OR_SERVICE_CLASS_RE.search(cleaned_text))


def _build_patch_file_index(
    flines: Sequence[str],
) -> Tuple[List[Tuple[str, List[str], List[str]]], Dict[int, Tuple[int, int]]]:
    """Pre-index a `.patch` file in O(N) for fast per-line context lookup (hunk-aware)."""
    sections: List[Tuple[str, List[str], List[str]]] = []
    line_map: Dict[int, Tuple[int, int]] = {}
    cur_target = ""
    cur_raw: List[str] = []
    cur_map_entries: List[Tuple[int, int]] = []
    in_hunk = False
    old_rem = 0
    new_rem = 0

    def flush() -> None:
        nonlocal cur_target, cur_raw, cur_map_entries, in_hunk, old_rem, new_rem
        if cur_target and cur_raw:
            sec_idx = len(sections)
            stripped = strip_c_like_comments_full("\n".join(cur_raw)).split("\n")
            sections.append((cur_target, cur_raw, stripped))
            for patch_ln, recon_ln in cur_map_entries:
                line_map[patch_ln] = (sec_idx, recon_ln)
        cur_target = ""
        cur_raw = []
        cur_map_entries = []
        in_hunk = False
        old_rem = 0
        new_rem = 0

    for idx, ln in enumerate(flines):
        patch_ln = idx + 1
        if in_hunk:
            consumed = False
            if ln.startswith(" "):
                if cur_target:
                    cur_raw.append(ln[1:])
                old_rem -= 1
                new_rem -= 1
                consumed = True
            elif ln == "" and old_rem > 0 and new_rem > 0:
                if cur_target:
                    cur_raw.append("")
                old_rem -= 1
                new_rem -= 1
                consumed = True
            elif ln.startswith("+"):
                if cur_target:
                    cur_raw.append(ln[1:])
                    cur_map_entries.append((patch_ln, len(cur_raw)))
                new_rem -= 1
                consumed = True
            elif ln.startswith("-"):
                old_rem -= 1
                consumed = True
            elif ln.startswith("\\"):
                consumed = True
            else:
                in_hunk = False
            if in_hunk and old_rem <= 0 and new_rem <= 0:
                in_hunk = False
            if consumed:
                continue

        if ln.startswith("diff --git "):
            flush()
            continue
        if ln.startswith("+++ "):
            flush()
            p = ln[4:].strip().split("\t", 1)[0]
            if p.startswith("b/"):
                p = p[2:]
            if p != "/dev/null":
                cur_target = p
            continue
        if ln.startswith("@@ "):
            if cur_target:
                cur_raw.append("")
            m = HUNK_HEADER_RE.match(ln)
            if m:
                old_rem = int(m.group(2)) if m.group(2) is not None else 1
                new_rem = int(m.group(4)) if m.group(4) is not None else 1
                in_hunk = (old_rem > 0 or new_rem > 0)
            continue
    flush()
    return sections, line_map


def _patch_section_context(flines: Sequence[str], line_no: int) -> Tuple[str, List[str], List[str]]:
    """For a 1-based line inside a unified `.patch` file, return (target_path, raw_lines, stripped_lines).

    Reconstructs the target C/C++ hunk context up to `line_no` (context ' ' + added '+' lines)
    so comment stripping and `#if`/`#endif` preprocessor tracking work inside patches.
    """
    if not flines or not (1 <= line_no <= len(flines)):
        return "", [], []

    # Find enclosing `+++ b/<target>` header.
    header_idx = -1
    target_path = ""
    for k in range(line_no - 1, -1, -1):
        ln = flines[k]
        if ln.startswith("+++ "):
            p = ln[4:].strip().split("\t", 1)[0]
            if p.startswith("b/"):
                p = p[2:]
            if p != "/dev/null":
                target_path = p
                header_idx = k
            break
        if ln.startswith("diff --git "):
            break

    if header_idx < 0 or not target_path:
        return "", [], []

    raw_recon: List[str] = []
    for k in range(header_idx + 1, line_no):
        ln = flines[k]
        if ln.startswith("@@ "):
            raw_recon.append("")
        elif ln.startswith("+") and not ln.startswith("+++ "):
            raw_recon.append(ln[1:])
        elif ln.startswith(" "):
            raw_recon.append(ln[1:])
        elif ln == "":
            raw_recon.append("")
        # Removed '-' lines and '\ No newline' do not belong to the patched file.

    stripped_recon = strip_c_like_comments_full("\n".join(raw_recon)).split("\n") if raw_recon else []
    return target_path, raw_recon, stripped_recon


def _is_hexagon_vtable_def_line(code: str) -> bool:
    """Return True if `code` begins a Hexagon C-ABI vtable function definition.

    Requires an explicit return type before the function name and rejects C++
    class member definitions (`ClassName::fn(` / `ClassName::~ClassName(`),
    inline struct/class constructors/destructors, control-flow statements,
    typedef/using declarations, and assignment expressions.
    """
    m = HEXAGON_VTABLE_DEF_RE.search(code)
    if not m:
        return False
    stripped = code.strip()
    if stripped.startswith(("return ", "if ", "while ", "for ", "switch ", "typedef ", "using ")):
        return False
    prefix = code[: m.start()].strip()
    if not prefix or _CPP_CTOR_ONLY_PREFIX_RE.match(prefix):
        return False
    if _CPP_SCOPE_QUALIFIED_DEF_RE.search(prefix):
        return False
    if "=" in prefix or "(" in prefix or ")" in prefix:
        return False
    return bool(re.match(r'^(?:(?:static|inline|extern\s+"[^"]*")\s+)*[A-Za-z_:]', prefix))


def _find_boundary_functions(
    path: str, stripped_flines: Sequence[str]
) -> List[Tuple[int, int, str, List[str]]]:
    """Return list of (start_line_1based, end_line_1based, label, body_lines) for
    C-ABI / JNI / Hexagon-vtable boundary function definitions in `stripped_flines`.
    """
    n = len(stripped_flines)
    results: List[Tuple[int, int, str, List[str]]] = []
    i = 0
    while i < n:
        code = strip_string_literals(stripped_flines[i])
        stripped = code.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        is_boundary = False
        if BOUNDARY_FUNC_HEADER_RE.search(code):
            # Ignore `#define IMAGEGEN_API ...` (already skipped above) and bare typedef/using
            if not re.match(r"^\s*(?:typedef|using)\b", code):
                is_boundary = True
        elif (
            path.startswith("tools/imagegen/imagegen")
            and path.endswith(".cpp")
            and IMAGEGEN_EXPORT_DEF_RE.search(code)
        ):
            m_ig = IMAGEGEN_EXPORT_DEF_RE.search(code)
            ig_prefix = code[: m_ig.start()].strip() if m_ig else ""
            if (
                not stripped.startswith(("return ", "if ", "while ", "for "))
                and not _CPP_SCOPE_QUALIFIED_DEF_RE.search(ig_prefix)
            ):
                is_boundary = True
        elif (
            path.startswith("ggml/src/ggml-hexagon/ggml-hexagon")
            and path.endswith(".cpp")
            and _is_hexagon_vtable_def_line(code)
        ):
            is_boundary = True

        if not is_boundary:
            i += 1
            continue

        # Collect signature lines up to the opening '{' (abort on ';' declaration).
        sig_parts = [code]
        j = i
        open_line = -1
        is_decl = False
        while j < n and j < i + 12:
            line_j = strip_string_literals(stripped_flines[j])
            if j > i:
                sig_parts.append(line_j)
            brace_pos = line_j.find("{")
            semi_pos = line_j.find(";")
            if semi_pos != -1 and (brace_pos == -1 or semi_pos < brace_pos):
                is_decl = True
                break
            if brace_pos != -1:
                open_line = j
                break
            j += 1

        if is_decl or open_line == -1:
            i = j + 1
            continue

        sig_text = " ".join(p.strip() for p in sig_parts)
        if "(" not in sig_text:
            i = open_line + 1
            continue

        # Find matching closing brace starting from open_line.
        depth = 0
        started = False
        end_line = open_line
        body_lines: List[str] = []
        for k in range(open_line, n):
            line_k = strip_string_literals(stripped_flines[k])
            body_lines.append(line_k)
            for ch in line_k:
                if ch == "{":
                    depth += 1
                    started = True
                elif ch == "}":
                    depth -= 1
            if started and depth <= 0:
                end_line = k
                break

        if not started or depth > 0:
            i = open_line + 1
            continue

        m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig_text)
        label = m_name.group(1) if m_name else "boundary_fn"
        results.append((i + 1, end_line + 1, label, body_lines))
        i = end_line + 1

    return results


def _boundary_body_has_uncontained_throw(body_lines: Sequence[str]) -> bool:
    """Return True if a boundary function body contains a throwing C++ construct
    that is NOT covered by a top-level `try { ... } catch (...)` block or a
    recognized top-level containment wrapper (`jni_catch_all*` / `c_abi_catch_all*`).
    """
    full_body = "\n".join(body_lines)
    if not CPP_THROWING_CONSTRUCT_RE.search(full_body):
        return False

    # Check whether any top-level wrapper call wraps the function body.
    # Also scan brace depth to verify depth-1 `try { ... } catch (...)` blocks.
    depth = 0
    started = False
    has_depth1_wrapper = False
    # Track depth-1 try blocks: list of (start_idx, end_idx, has_catch_all)
    try_spans: List[List[object]] = []
    active_depth1_try: Optional[List[object]] = None
    pending_try_depth1 = False
    pending_catch_for: Optional[List[object]] = None
    throwing_line_indices: List[int] = []

    for idx, raw_line in enumerate(body_lines):
        # Skip the function signature prefix before the opening '{' on idx == 0.
        line = raw_line
        if idx == 0:
            brace_pos = line.find("{")
            if brace_pos != -1:
                line = line[brace_pos:]

        if depth == 1:
            if BOUNDARY_WRAPPER_CALL_RE.search(line):
                has_depth1_wrapper = True
            if re.search(r"\btry\b", line):
                pending_try_depth1 = True
            if pending_catch_for is not None and CATCH_ALL_RE.search(line):
                pending_catch_for[2] = True

        # Check if this line (excluding signature header before '{') has a throwing construct.
        check_part = line[1:] if (idx == 0 and line.startswith("{")) else line
        if CPP_THROWING_CONSTRUCT_RE.search(check_part):
            throwing_line_indices.append(idx)

        # Advance brace depth character-by-character, tracking depth-1 try/catch spans.
        for pos, ch in enumerate(line):
            if ch == "{":
                depth += 1
                started = True
                if depth == 2 and pending_try_depth1:
                    active_depth1_try = [idx, len(body_lines) - 1, False]
                    try_spans.append(active_depth1_try)
                    pending_try_depth1 = False
                    pending_catch_for = None
            elif ch == "}":
                if depth == 2 and active_depth1_try is not None:
                    active_depth1_try[1] = idx
                    pending_catch_for = active_depth1_try
                    active_depth1_try = None
                    # Check trailing text on same line for `catch (...)`
                    tail = line[pos + 1 :]
                    if CATCH_ALL_RE.search(tail):
                        pending_catch_for[2] = True
                elif depth == 2 and pending_catch_for is not None:
                    tail = line[pos + 1 :]
                    if CATCH_ALL_RE.search(tail):
                        pending_catch_for[2] = True
                    elif not re.search(r"\bcatch\b", tail):
                        # Next non-catch statement ends the try/catch chain.
                        pass
                depth -= 1

        if depth == 1 and started:
            # Handle `try` and `{` on the same line when `try {` appeared before `{`
            if active_depth1_try is None and pending_catch_for is not None:
                if CATCH_ALL_RE.search(line):
                    pending_catch_for[2] = True
                elif line.strip() and not re.search(r"\bcatch\b", line) and "}" not in line:
                    pending_catch_for = None

    if has_depth1_wrapper:
        return False

    # Every throwing line must fall inside a depth-1 try block that has catch (...).
    covered_spans = [(int(s[0]), int(s[1])) for s in try_spans if bool(s[2])]
    if not covered_spans:
        return True

    for t_idx in throwing_line_indices:
        if not any(lo <= t_idx <= hi for lo, hi in covered_spans):
            return True
    return False


def _check_diff_c_abi_exception_containment(
    repo_root: Path,
    added_lines: Sequence[DiffLine],
    cache: Dict[str, List[str]],
    stripped_cache: Dict[str, List[str]],
) -> List[Violation]:
    """G5: diff ratchet requiring top-level catch(...) or containment wrapper on
    newly added/modified C-ABI / JNI / Hexagon-vtable / ggml_map_custom* boundaries.
    """
    violations: List[Violation] = []
    added_by_file: Dict[str, List[int]] = collections.defaultdict(list)
    for dl in added_lines:
        path = dl.path.replace("\\", "/")
        if not is_cpp_file(path) or is_test_path(path):
            continue
        added_by_file[path].append(dl.line_no)

    for path, line_nos in added_by_file.items():
        flines = _load_file_lines(repo_root, path, cache)
        stripped_flines = _load_stripped_file_lines(flines, path, stripped_cache)
        if not stripped_flines:
            continue

        line_set = set(line_nos)
        for start_ln, end_ln, label, body_lines in _find_boundary_functions(path, stripped_flines):
            if not any(start_ln <= ln <= end_ln for ln in line_set):
                continue
            if _boundary_body_has_uncontained_throw(body_lines):
                violations.append(
                    Violation(
                        "diff_c_abi_exception_containment",
                        f"{path}:{start_ln}",
                        f"C-ABI/JNI boundary `{label}` contains throwing C++ constructs without "
                        "top-level `catch (...)` or `jni_catch_all`/`c_abi_catch_all` containment",
                    )
                )

        # Also check newly added ggml_map_custom* inline callback lambdas for uncontained throws.
        for ln in sorted(line_set):
            if not (1 <= ln <= len(stripped_flines)):
                continue
            code = strip_string_literals(stripped_flines[ln - 1])
            if not MAP_CUSTOM_CALL_RE.search(code):
                continue
            # Scan call expression up to matching ')' for an inline lambda `{ ... }`
            call_lines: List[str] = []
            paren_depth = 0
            saw_open = False
            for k in range(ln - 1, min(len(stripped_flines), ln + 60)):
                lk = strip_string_literals(stripped_flines[k])
                call_lines.append(lk)
                for ch in lk:
                    if ch == "(":
                        paren_depth += 1
                        saw_open = True
                    elif ch == ")":
                        paren_depth -= 1
                if saw_open and paren_depth <= 0:
                    break
            joined = "\n".join(call_lines)
            if "{" in joined and CPP_THROWING_CONSTRUCT_RE.search(joined):
                if not CATCH_ALL_RE.search(joined) and not BOUNDARY_WRAPPER_CALL_RE.search(joined):
                    violations.append(
                        Violation(
                            "diff_c_abi_exception_containment",
                            f"{path}:{ln}",
                            "ggml_map_custom* callback contains throwing C++ constructs without "
                            "`catch (...)` containment across pure-C ggml-cpu boundary",
                        )
                    )

    return violations


def _has_mutable_static_container(code: str) -> bool:
    """Match the declared object, excluding function return and parameter types."""
    if "static" not in code:
        return False
    for match in STATIC_CONTAINER_RE.finditer(code):
        specifiers = set(match["specifiers"].split())
        if "static" not in specifiers or specifiers.intersection({"thread_local", "const", "constexpr"}):
            continue
        tail = code[match.end():]
        if not tail or tail.startswith((";", "=", "{", "[", ",")):
            return True
        # Parentheses can also introduce a function signature. Require an
        # expression such as slots(8) or slots(buf.size()) for direct initialization.
        if re.match(r"\(\s*(?:[\d'\"{+-]|\w+\s*[.(])", tail):
            return True
    return False


def _build_patch_file_reloc_map(
    flines: Sequence[str],
) -> Dict[int, Tuple[str, str, str, str]]:
    """Pre-index a `.patch` file in O(N) mapping 1-based line_no -> (kind, target, raw, stripped).

    `kind` is '+' (post-image added line) or '-' (pre-image removed line).
    Comment stripping runs over the full reconstructed post-image / pre-image
    per section so block-comment lines resolve to empty stripped text and never
    grant relocation credit to live code.
    """
    result: Dict[int, Tuple[str, str, str, str]] = {}
    cur_target = ""
    post_raw: List[str] = []
    post_entries: List[Tuple[int, int]] = []
    pre_raw: List[str] = []
    pre_entries: List[Tuple[int, int]] = []
    in_hunk = False
    old_rem = 0
    new_rem = 0

    def flush() -> None:
        nonlocal cur_target, post_raw, post_entries, pre_raw, pre_entries, in_hunk, old_rem, new_rem
        if cur_target:
            if post_raw and post_entries:
                post_stripped = strip_c_like_comments_full("\n".join(post_raw)).split("\n")
                for patch_ln, r_ln in post_entries:
                    result[patch_ln] = ("+", cur_target, post_raw[r_ln - 1], post_stripped[r_ln - 1])
            if pre_raw and pre_entries:
                pre_stripped = strip_c_like_comments_full("\n".join(pre_raw)).split("\n")
                for patch_ln, r_ln in pre_entries:
                    result[patch_ln] = ("-", cur_target, pre_raw[r_ln - 1], pre_stripped[r_ln - 1])
        cur_target = ""
        post_raw = []
        post_entries = []
        pre_raw = []
        pre_entries = []
        in_hunk = False
        old_rem = 0
        new_rem = 0

    for idx, ln in enumerate(flines):
        patch_ln = idx + 1
        if in_hunk:
            consumed = False
            if ln.startswith(" "):
                if cur_target:
                    post_raw.append(ln[1:])
                    pre_raw.append(ln[1:])
                old_rem -= 1
                new_rem -= 1
                consumed = True
            elif ln == "" and old_rem > 0 and new_rem > 0:
                if cur_target:
                    post_raw.append("")
                    pre_raw.append("")
                old_rem -= 1
                new_rem -= 1
                consumed = True
            elif ln.startswith("+"):
                if cur_target:
                    post_raw.append(ln[1:])
                    post_entries.append((patch_ln, len(post_raw)))
                new_rem -= 1
                consumed = True
            elif ln.startswith("-"):
                if cur_target:
                    pre_raw.append(ln[1:])
                    pre_entries.append((patch_ln, len(pre_raw)))
                old_rem -= 1
                consumed = True
            elif ln.startswith("\\"):
                consumed = True
            else:
                in_hunk = False
            if in_hunk and old_rem <= 0 and new_rem <= 0:
                in_hunk = False
            if consumed:
                continue

        if ln.startswith("diff --git "):
            flush()
            continue
        if ln.startswith("+++ "):
            flush()
            p = ln[4:].strip().split("\t", 1)[0]
            if p.startswith("b/"):
                p = p[2:]
            if p != "/dev/null":
                cur_target = p
            continue
        if ln.startswith("@@ "):
            if cur_target:
                post_raw.append("")
                pre_raw.append("")
            m = HUNK_HEADER_RE.match(ln)
            if m:
                old_rem = int(m.group(2)) if m.group(2) is not None else 1
                new_rem = int(m.group(4)) if m.group(4) is not None else 1
                in_hunk = (old_rem > 0 or new_rem > 0)
            continue
    flush()
    return result


def parse_removed_sdcpp_net_lines(
    diff_text: str,
    repo_root: Optional[Path] = None,
    base_ref: Optional[str] = None,
) -> Dict[Tuple[str, str, str], int]:
    """Compute net removed (inner_target, raw_line, stripped_line) counts inside patches/sdcpp/.

    Used strictly so lossless relocation/flattening of pre-existing non-comment
    code lines across patches/sdcpp/**/*.patch and patches/sdcpp/**/overlays/**
    does not produce false diff-ratchet hits while any newly added, modified,
    uncommented, or duplicated line is still rejected.
    """
    counts: Dict[Tuple[str, str, str], int] = collections.defaultdict(int)
    base_file_cache: Dict[str, List[str]] = {}
    base_patch_map_cache: Dict[str, Dict[int, Tuple[str, str, str, str]]] = {}
    base_overlay_stripped_cache: Dict[str, List[str]] = {}

    def get_base_lines(rel_path: str) -> List[str]:
        if rel_path not in base_file_cache:
            if repo_root is not None and base_ref:
                proc = subprocess.run(
                    ["git", "-C", str(repo_root), "show", f"{base_ref}:{rel_path}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                    check=False,
                )
                base_file_cache[rel_path] = proc.stdout.splitlines() if proc.returncode == 0 else []
            else:
                base_file_cache[rel_path] = []
        return base_file_cache[rel_path]

    def get_base_patch_map(rel_path: str) -> Dict[int, Tuple[str, str, str, str]]:
        if rel_path not in base_patch_map_cache:
            bflines = get_base_lines(rel_path)
            base_patch_map_cache[rel_path] = _build_patch_file_reloc_map(bflines) if bflines else {}
        return base_patch_map_cache[rel_path]

    def get_base_overlay_stripped(rel_path: str) -> List[str]:
        if rel_path not in base_overlay_stripped_cache:
            bflines = get_base_lines(rel_path)
            base_overlay_stripped_cache[rel_path] = (
                strip_c_like_comments_full("\n".join(bflines)).split("\n") if bflines else []
            )
        return base_overlay_stripped_cache[rel_path]

    old_file = ""
    old_line = 0
    in_hunk = False
    old_rem = 0
    new_rem = 0

    # Synthetic fallback buffers (when base_ref is unavailable, e.g. --diff-file tests).
    # Reset strictly on EVERY outer `@@ ` hunk so inner_target can never leak across -U0 hunks.
    syn_patch_lines: List[str] = []
    syn_overlay_target = ""
    syn_overlay_lines: List[str] = []

    def flush_synthetic_hunk() -> None:
        nonlocal syn_patch_lines, syn_overlay_target, syn_overlay_lines
        if syn_patch_lines:
            reloc_map = _build_patch_file_reloc_map(syn_patch_lines)
            for kind, tgt, raw_ln, stripped_ln in reloc_map.values():
                if not stripped_ln.strip():
                    continue
                if kind == "+":
                    counts[(tgt, raw_ln, stripped_ln)] += 1
                else:
                    counts[(tgt, raw_ln, stripped_ln)] -= 1
            syn_patch_lines = []
        if syn_overlay_target and syn_overlay_lines:
            stripped_list = strip_c_like_comments_full("\n".join(syn_overlay_lines)).split("\n")
            for raw_ln, stripped_ln in zip(syn_overlay_lines, stripped_list):
                if stripped_ln.strip():
                    counts[(syn_overlay_target, raw_ln, stripped_ln)] += 1
            syn_overlay_target = ""
            syn_overlay_lines = []

    for raw in diff_text.splitlines():
        if not in_hunk:
            if raw.startswith("diff --git "):
                flush_synthetic_hunk()
                old_file = ""
                continue
            if raw.startswith("--- "):
                p = raw[4:].strip().split("\t", 1)[0]
                if p.startswith("a/"):
                    p = p[2:]
                old_file = "" if p == "/dev/null" else p.replace("\\", "/")
                continue
            if raw.startswith("@@ "):
                flush_synthetic_hunk()
                m = HUNK_HEADER_RE.match(raw)
                if m:
                    old_line = int(m.group(1))
                    old_rem = int(m.group(2)) if m.group(2) is not None else 1
                    new_rem = int(m.group(4)) if m.group(4) is not None else 1
                    in_hunk = (old_rem > 0 or new_rem > 0)
                continue
            continue

        if raw.startswith("-"):
            text = raw[1:]
            if old_file.startswith("patches/sdcpp/"):
                if "/overlays/" in old_file and is_cpp_file(old_file):
                    tgt = old_file.split("/overlays/", 1)[1]
                    base_stripped = get_base_overlay_stripped(old_file)
                    if 1 <= old_line <= len(base_stripped):
                        s_ln = base_stripped[old_line - 1]
                        if s_ln.strip():
                            counts[(tgt, text, s_ln)] += 1
                    else:
                        syn_overlay_target = tgt
                        syn_overlay_lines.append(text)
                elif old_file.endswith(".patch"):
                    pmap = get_base_patch_map(old_file)
                    if pmap:
                        entry = pmap.get(old_line)
                        if entry is not None:
                            kind, tgt, raw_ln, stripped_ln = entry
                            if stripped_ln.strip():
                                if kind == "+":
                                    counts[(tgt, raw_ln, stripped_ln)] += 1
                                else:
                                    counts[(tgt, raw_ln, stripped_ln)] -= 1
                    else:
                        syn_patch_lines.append(text)
            old_line += 1
            old_rem -= 1
        elif raw.startswith("+"):
            new_rem -= 1
        elif raw.startswith(" ") or (raw == "" and old_rem > 0 and new_rem > 0):
            old_line += 1
            old_rem -= 1
            new_rem -= 1
        elif raw.startswith("\\"):
            continue
        else:
            flush_synthetic_hunk()
            in_hunk = False
            if raw.startswith("diff --git "):
                old_file = ""
            continue

        if old_rem <= 0 and new_rem <= 0:
            flush_synthetic_hunk()
            in_hunk = False

    flush_synthetic_hunk()
    return {k: v for k, v in counts.items() if v > 0}


def _is_sdcpp_patch_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return norm.startswith("patches/sdcpp/") and norm.endswith(".patch")


def _sdcpp_overlay_inner_path(rel_path: str) -> Optional[str]:
    norm = rel_path.replace("\\", "/")
    if norm.startswith("patches/sdcpp/") and "/overlays/" in norm:
        return norm.split("/overlays/", 1)[1]
    return None


def _is_sdcpp_wire_protocol_file(inner_path: str) -> bool:
    norm = inner_path.replace("\\", "/")
    if norm in SDCPP_WIRE_PROTOCOL_EXACT:
        return True
    if norm.startswith("ggml/src/ggml-hexagon/htp/") and norm.endswith("-ops.h"):
        return True
    return False


def _index_inner_patch_lines(
    patch_lines: Sequence[str],
) -> Dict[int, Tuple[str, str, str, bool]]:
    """Map 1-based line numbers of a unified .patch file to inner diff metadata.

    Returns {patch_lineno: (inner_path, inner_kind, inner_text, in_block_comment)}
    for lines inside inner hunks, where inner_kind is '+', '-', or ' '.
    """
    info: Dict[int, Tuple[str, str, str, bool]] = {}
    cur_inner_file = ""
    in_hunk = False
    old_rem = 0
    new_rem = 0
    in_block_comment = False

    for lineno, raw in enumerate(patch_lines, 1):
        if not in_hunk:
            if raw.startswith("diff --git "):
                cur_inner_file = ""
                in_block_comment = False
                continue
            if raw.startswith("+++ "):
                p = raw[4:].strip().split("\t", 1)[0]
                if p.startswith("b/"):
                    p = p[2:]
                if p != "/dev/null":
                    cur_inner_file = p
                continue
            if raw.startswith("@@ "):
                m = HUNK_HEADER_RE.match(raw)
                if m:
                    old_rem = int(m.group(2)) if m.group(2) is not None else 1
                    new_rem = int(m.group(4)) if m.group(4) is not None else 1
                    in_hunk = (old_rem > 0 or new_rem > 0)
                    in_block_comment = False
                continue
            continue

        if raw.startswith("+"):
            body = raw[1:]
            started_in_bc = in_block_comment
            if not in_block_comment:
                stripped_lc = strip_line_comments(body)
                if "/*" in stripped_lc and "*/" not in stripped_lc[stripped_lc.find("/*") + 2 :]:
                    in_block_comment = True
            else:
                if "*/" in body:
                    in_block_comment = False
            if cur_inner_file:
                info[lineno] = (cur_inner_file, "+", body, started_in_bc)
            new_rem -= 1
        elif raw.startswith("-"):
            body = raw[1:]
            if cur_inner_file:
                info[lineno] = (cur_inner_file, "-", body, False)
            old_rem -= 1
        elif raw.startswith(" ") or (raw == "" and old_rem > 0 and new_rem > 0):
            body = raw[1:] if raw.startswith(" ") else ""
            started_in_bc = in_block_comment
            if not in_block_comment:
                stripped_lc = strip_line_comments(body)
                if "/*" in stripped_lc and "*/" not in stripped_lc[stripped_lc.find("/*") + 2 :]:
                    in_block_comment = True
            else:
                if "*/" in body:
                    in_block_comment = False
            if cur_inner_file:
                info[lineno] = (cur_inner_file, " ", body, started_in_bc)
            old_rem -= 1
            new_rem -= 1
        elif raw.startswith("\\"):
            continue
        else:
            in_hunk = False
            in_block_comment = False
            if raw.startswith("diff --git "):
                cur_inner_file = ""
            continue

        if old_rem <= 0 and new_rem <= 0:
            in_hunk = False
            in_block_comment = False

    return info


def _strip_inner_patch_code_line(body: str, in_block_comment: bool) -> str:
    if in_block_comment:
        end_idx = body.find("*/")
        if end_idx < 0:
            return ""
        body = body[end_idx + 2 :]
    stripped = body.lstrip()
    if stripped.startswith("*") and not stripped.startswith("*/") and not re.match(r"^\*\s*[A-Za-z_][A-Za-z0-9_]*\s*=", stripped):
        return ""
    return strip_string_literals(strip_line_comments(body))


def _load_git_base_lines(
    repo_root: Path,
    rel_path: str,
    base_ref: Optional[str],
    base_cache: Dict[str, List[str]],
) -> List[str]:
    if rel_path in base_cache:
        return base_cache[rel_path]
    if not base_ref:
        base_cache[rel_path] = []
        return base_cache[rel_path]
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{base_ref}:{rel_path}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        check=False,
    )
    base_cache[rel_path] = proc.stdout.splitlines() if proc.returncode == 0 else []
    return base_cache[rel_path]


def _resolve_base_sdcpp_abi_version(
    repo_root: Path,
    base_ref: Optional[str],
) -> Optional[int]:
    if not base_ref:
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", base_ref, "--", "patches/sdcpp"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    versions: List[int] = []
    base_cache: Dict[str, List[str]] = {}
    for rel in proc.stdout.splitlines():
        norm = rel.replace("\\", "/")
        if _is_sdcpp_patch_path(norm):
            blines = _load_git_base_lines(repo_root, norm, base_ref, base_cache)
            if not blines:
                continue
            imap = _index_inner_patch_lines(blines)
            for inner_path, inner_kind, inner_body, _ in imap.values():
                if inner_kind == "+" and inner_path.replace("\\", "/") == "ggml/src/ggml-hexagon/htp/htp-ops.h":
                    m_abi = HTP_IMG_ABI_DEFINE_RE.match(inner_body)
                    if m_abi:
                        versions.append(int(m_abi.group(1)))
        elif _sdcpp_overlay_inner_path(norm) == "ggml/src/ggml-hexagon/htp/htp-ops.h":
            blines = _load_git_base_lines(repo_root, norm, base_ref, base_cache)
            for line in blines:
                m_abi = HTP_IMG_ABI_DEFINE_RE.match(line)
                if m_abi:
                    versions.append(int(m_abi.group(1)))
    return max(versions) if versions else None


def _nearest_inner_patch_target(flines: Sequence[str], approx_lineno: int) -> str:
    if not flines:
        return ""
    idx = min(max(approx_lineno, 1), len(flines)) - 1
    while idx >= 0:
        raw = flines[idx]
        if raw.startswith("+++ "):
            p = raw[4:].strip().split("\t", 1)[0]
            if p.startswith("b/"):
                p = p[2:]
            return "" if p == "/dev/null" else p.replace("\\", "/")
        if raw.startswith("diff --git "):
            parts = raw.split()
            if len(parts) >= 4 and parts[3].startswith("b/"):
                return parts[3][2:].replace("\\", "/")
            return ""
        idx -= 1
    return ""


def run_sdcpp_wire_abi_ratchet(
    repo_root: Path,
    added_lines: Sequence[DiffLine],
    file_cache: Optional[Dict[str, List[str]]] = None,
    diff_events: Optional[Sequence[OuterDiffEvent]] = None,
    removed_sdcpp_net: Optional[Dict[Tuple[str, str, str], int]] = None,
    base_ref: Optional[str] = None,
) -> List[Violation]:
    """Enforce HTP_IMG_IFACE_ABI_VERSION bump when patches/sdcpp modifies HTP wire-protocol files."""
    violations: List[Violation] = []
    cache: Dict[str, List[str]] = file_cache if file_cache is not None else {}
    base_cache: Dict[str, List[str]] = {}
    stripped_cache: Dict[str, List[str]] = {}
    remaining_removed: Dict[Tuple[str, str, str], int] = (
        dict(removed_sdcpp_net) if removed_sdcpp_net else {}
    )

    patch_added_by_file: Dict[str, List[DiffLine]] = collections.defaultdict(list)
    overlay_added_by_file: Dict[str, List[DiffLine]] = collections.defaultdict(list)
    for dl in added_lines:
        norm = dl.path.replace("\\", "/")
        if _is_sdcpp_patch_path(norm):
            patch_added_by_file[norm].append(dl)
        else:
            ov_inner = _sdcpp_overlay_inner_path(norm)
            if ov_inner is not None and _is_sdcpp_wire_protocol_file(ov_inner):
                overlay_added_by_file[norm].append(dl)

    patch_removed_by_file: Dict[str, List[OuterDiffEvent]] = collections.defaultdict(list)
    overlay_removed_by_file: Dict[str, List[OuterDiffEvent]] = collections.defaultdict(list)
    if diff_events is not None:
        for ev in diff_events:
            norm = ev.path.replace("\\", "/")
            if ev.kind != "-":
                continue
            if _is_sdcpp_patch_path(norm):
                patch_removed_by_file[norm].append(ev)
            else:
                ov_inner = _sdcpp_overlay_inner_path(norm)
                if ov_inner is not None and _is_sdcpp_wire_protocol_file(ov_inner):
                    overlay_removed_by_file[norm].append(ev)

    if (
        not patch_added_by_file
        and not patch_removed_by_file
        and not overlay_added_by_file
        and not overlay_removed_by_file
    ):
        return violations

    added_wire_items: List[Tuple[str, str, Tuple[str, str, str]]] = []
    removed_wire_items: List[Tuple[str, str, Tuple[str, str, str]]] = []
    inner_abi_old_versions: List[int] = []
    outer_abi_old_versions: List[int] = []
    abi_new_versions: List[int] = []
    abi_locations: List[str] = []

    for patch_path, dls in patch_added_by_file.items():
        flines = _load_file_lines(repo_root, patch_path, cache)
        if flines:
            inner_map = _index_inner_patch_lines(flines)
        else:
            synth_lines = [d.text for d in dls]
            raw_map = _index_inner_patch_lines(synth_lines)
            inner_map = {
                dls[idx - 1].line_no: val
                for idx, val in raw_map.items()
                if 1 <= idx <= len(dls)
            }

        for dl in dls:
            entry = inner_map.get(dl.line_no)
            if entry is None:
                continue
            inner_path, inner_kind, inner_body, in_bc = entry
            inner_norm = inner_path.replace("\\", "/")
            loc = f"{patch_path}:{dl.line_no} ({inner_norm})"

            if inner_norm == "ggml/src/ggml-hexagon/htp/htp-ops.h":
                m_abi = HTP_IMG_ABI_DEFINE_RE.match(inner_body)
                if m_abi:
                    ver = int(m_abi.group(1))
                    if inner_kind == "-":
                        inner_abi_old_versions.append(ver)
                        abi_locations.append(loc)
                    elif inner_kind == "+":
                        abi_new_versions.append(ver)
                        abi_locations.append(loc)
                    continue

            code = _strip_inner_patch_code_line(inner_body, in_bc)
            if not code.strip():
                continue

            if inner_kind in ("+", "-") and _is_sdcpp_wire_protocol_file(inner_norm):
                added_wire_items.append((loc, inner_norm, (inner_norm, inner_kind, inner_body)))

    for patch_path, evs in patch_removed_by_file.items():
        blines = _load_git_base_lines(repo_root, patch_path, base_ref, base_cache)
        if blines:
            old_inner_map = _index_inner_patch_lines(blines)
        else:
            synth_lines = [e.text for e in evs]
            raw_map = _index_inner_patch_lines(synth_lines)
            old_inner_map = {
                evs[idx - 1].line_no: val
                for idx, val in raw_map.items()
                if 1 <= idx <= len(evs)
            }
        cur_flines = _load_file_lines(repo_root, patch_path, cache) if not blines else []

        for ev in evs:
            entry = old_inner_map.get(ev.line_no)
            if entry is None and cur_flines and ev.text[:1] in ("+", "-") and not ev.text.startswith(("+++", "---")):
                inferred_target = _nearest_inner_patch_target(cur_flines, ev.line_no)
                if inferred_target:
                    entry = (inferred_target, ev.text[0], ev.text[1:], False)

            if entry is None:
                if ev.text.startswith("+"):
                    m_abi = HTP_IMG_ABI_DEFINE_RE.match(ev.text[1:])
                    if m_abi:
                        outer_abi_old_versions.append(int(m_abi.group(1)))
                        abi_locations.append(f"{patch_path}:{ev.line_no}")
                continue

            inner_path, inner_kind, inner_body, in_bc = entry
            inner_norm = inner_path.replace("\\", "/")
            loc = f"{patch_path}:{ev.line_no} ({inner_norm})"

            if inner_norm == "ggml/src/ggml-hexagon/htp/htp-ops.h" and inner_kind == "+":
                m_abi = HTP_IMG_ABI_DEFINE_RE.match(inner_body)
                if m_abi:
                    outer_abi_old_versions.append(int(m_abi.group(1)))
                    abi_locations.append(loc)
                    continue

            code = _strip_inner_patch_code_line(inner_body, in_bc)
            if not code.strip():
                continue

            if inner_kind in ("+", "-") and _is_sdcpp_wire_protocol_file(inner_norm):
                removed_wire_items.append((loc, inner_norm, (inner_norm, inner_kind, inner_body)))

    for ov_path, dls in overlay_added_by_file.items():
        ov_inner = _sdcpp_overlay_inner_path(ov_path) or ""
        flines = _load_file_lines(repo_root, ov_path, cache)
        stripped_flines = _load_stripped_file_lines(flines, ov_path, stripped_cache)
        for dl in dls:
            loc = f"{ov_path}:{dl.line_no} ({ov_inner})"
            if ov_inner == "ggml/src/ggml-hexagon/htp/htp-ops.h":
                m_abi = HTP_IMG_ABI_DEFINE_RE.match(dl.text)
                if m_abi:
                    abi_new_versions.append(int(m_abi.group(1)))
                    abi_locations.append(loc)
                    continue
            if 1 <= dl.line_no <= len(stripped_flines):
                stripped_line = stripped_flines[dl.line_no - 1]
            else:
                stripped_line = strip_line_comments(dl.text)
            code = strip_string_literals(stripped_line)
            if not code.strip():
                continue
            added_wire_items.append((loc, ov_inner, (ov_inner, "+", dl.text)))

    for ov_path, evs in overlay_removed_by_file.items():
        ov_inner = _sdcpp_overlay_inner_path(ov_path) or ""
        for ev in evs:
            loc = f"{ov_path}:{ev.line_no} ({ov_inner})"
            if ov_inner == "ggml/src/ggml-hexagon/htp/htp-ops.h":
                m_abi = HTP_IMG_ABI_DEFINE_RE.match(ev.text)
                if m_abi:
                    inner_abi_old_versions.append(int(m_abi.group(1)))
                    abi_locations.append(loc)
                    continue
            code = _strip_inner_patch_code_line(ev.text, False)
            if not code.strip():
                continue
            removed_wire_items.append((loc, ov_inner, (ov_inner, "+", ev.text)))

    # Net relocation cancellation: lossless moves of identical wire-protocol lines
    # across patches/overlays cancel 1-to-1, while any net addition, deletion, or
    # modification remains in wire_changes.
    rem_key_counts = collections.Counter(key for _, _, key in removed_wire_items)
    add_key_counts = collections.Counter(key for _, _, key in added_wire_items)
    wire_changes: List[Tuple[str, str]] = []
    for loc, inner_norm, key in added_wire_items:
        if rem_key_counts[key] > 0:
            rem_key_counts[key] -= 1
            continue
        if not removed_wire_items and remaining_removed and key[1] == "+":
            reloc_key = (inner_norm, key[2], strip_line_comments(key[2]))
            if remaining_removed.get(reloc_key, 0) > 0:
                remaining_removed[reloc_key] -= 1
                continue
        wire_changes.append((loc, inner_norm))
    for loc, inner_norm, key in removed_wire_items:
        if add_key_counts[key] > 0:
            add_key_counts[key] -= 1
            continue
        wire_changes.append((loc, inner_norm))

    abi_old_versions = inner_abi_old_versions + outer_abi_old_versions
    base_abi = _resolve_base_sdcpp_abi_version(repo_root, base_ref)

    # Pure lossless relocation of an identical ABI define across files with zero
    # net wire-protocol changes is not a downgrade.
    pure_abi_relocation = (
        not wire_changes
        and not inner_abi_old_versions
        and bool(outer_abi_old_versions)
        and collections.Counter(outer_abi_old_versions) == collections.Counter(abi_new_versions)
    )

    reported_abi_violation = False
    if abi_new_versions and not pure_abi_relocation:
        if not abi_old_versions:
            violations.append(
                Violation(
                    "diff_sdcpp_wire_abi_bump",
                    abi_locations[0],
                    "HTP_IMG_IFACE_ABI_VERSION must replace and strictly increment "
                    "the previous definition (adding a #define without removing the "
                    "prior version is rejected)",
                )
            )
            reported_abi_violation = True
        elif max(abi_new_versions) <= max(abi_old_versions) or (
            base_abi is not None and max(abi_new_versions) <= base_abi
        ):
            eff_old = max(abi_old_versions + ([base_abi] if base_abi is not None else []))
            violations.append(
                Violation(
                    "diff_sdcpp_wire_abi_bump",
                    abi_locations[0],
                    f"HTP_IMG_IFACE_ABI_VERSION must strictly increase "
                    f"(old={eff_old}, new={max(abi_new_versions)})",
                )
            )
            reported_abi_violation = True

    if wire_changes and not reported_abi_violation:
        bumped = bool(
            abi_new_versions
            and abi_old_versions
            and max(abi_new_versions) > max(abi_old_versions)
            and (base_abi is None or max(abi_new_versions) > base_abi)
        )
        if not bumped:
            first_loc, first_inner = wire_changes[0]
            violations.append(
                Violation(
                    "diff_sdcpp_wire_abi_bump",
                    first_loc,
                    f"wire-protocol file `{first_inner}` modified in patches/sdcpp without incrementing "
                    "HTP_IMG_IFACE_ABI_VERSION in ggml/src/ggml-hexagon/htp/htp-ops.h",
                )
            )

    return violations


def run_diff_ratchet(
    repo_root: Path,
    added_lines: Sequence[DiffLine],
    file_cache: Optional[Dict[str, List[str]]] = None,
    removed_sdcpp_net: Optional[Dict[Tuple[str, str, str], int]] = None,
    diff_events: Optional[Sequence[OuterDiffEvent]] = None,
    base_ref: Optional[str] = None,
) -> List[Violation]:
    violations: List[Violation] = []
    cache: Dict[str, List[str]] = file_cache if file_cache is not None else {}
    stripped_cache: Dict[str, List[str]] = {}
    patch_index_cache: Dict[str, Tuple[List[Tuple[str, List[str], List[str]]], Dict[int, Tuple[int, int]]]] = {}
    kotlin_coro_cache: Dict[str, Tuple[List[str], set[int], str]] = {}
    remaining_removed_sdcpp: Dict[Tuple[str, str, str], int] = (
        dict(removed_sdcpp_net) if removed_sdcpp_net else {}
    )
    android_jni_cpp_prefix = "Android-App/MobiInfer-Android/app/src/main/cpp/"

    setenv_prefixes = (
        "Android-App/MobiInfer-Android/app/src/main/cpp/",
        "ggml/src/ggml-hexagon/",
        "ggml/src/ggml-vulkan/",
        "tools/imagegen/",
        "tools/mtmd/",
        "tools/omni/",
        "tools/server/",
        "src/",
        "common/speculative",
    )
    abort_prefixes = (
        "ggml/src/ggml-hexagon/",
        "ggml/src/ggml-vulkan/",
        "tools/server/",
        "tools/imagegen/",
        "tools/mtmd/",
        "tools/omni/",
        "Android-App/MobiInfer-Android/app/src/main/cpp/",
        "src/",
        "common/speculative",
    )
    atoi_prefixes = (
        "src/",
        "ggml/src/ggml-hexagon/",
        "ggml/src/ggml-vulkan/",
        "common/",
        "tools/server/",
        "tools/imagegen/",
        "tools/mtmd/",
        "tools/omni/",
        "Android-App/MobiInfer-Android/app/src/main/cpp/",
    )
    getenv_prefixes = (
        "src/",
        "ggml/src/ggml-hexagon/",
        "tools/omni/",
        "tools/server/",
        "common/",
        "Android-App/MobiInfer-Android/app/src/main/cpp/",
    )
    android_reachable_prefixes = (
        "Android-App/",
        "src/",
        "ggml/",
        "common/",
        "tools/",
    )
    kotlin_app_prefix = "Android-App/MobiInfer-Android/app/src/main/java/"

    for dl in added_lines:
        path = dl.path.replace("\\", "/")
        loc = f"{path}:{dl.line_no}"

        # A. Diff ratchet inside patches/sdcpp/**/*.patch and patches/sdcpp/**/overlays/**/*.{c,cc,cpp,h,hpp}
        is_sdcpp_patch = path.startswith("patches/sdcpp/") and path.endswith(".patch")
        is_sdcpp_overlay = (
            path.startswith("patches/sdcpp/")
            and "/overlays/" in path
            and is_cpp_file(path)
        )
        if is_sdcpp_patch or is_sdcpp_overlay:
            if is_sdcpp_patch:
                if not dl.text.startswith("+") or dl.text.startswith("+++ "):
                    continue
                flines = _load_file_lines(repo_root, path, cache)
                if flines:
                    if path not in patch_index_cache:
                        patch_index_cache[path] = _build_patch_file_index(flines)
                    sections, line_map = patch_index_cache[path]
                    hit = line_map.get(dl.line_no)
                    if hit is None:
                        # Patch file exists on disk, so this line is outside any non-/dev/null C++ hunk
                        # (e.g., git format-patch commit message prose before the first `diff --git`).
                        continue
                    sec_idx, recon_lineno = hit
                    inner_target, raw_recon, stripped_recon = sections[sec_idx]
                    if not is_cpp_file(inner_target) or is_test_path(inner_target):
                        continue
                    raw_inner = raw_recon[recon_lineno - 1]
                    stripped_line = stripped_recon[recon_lineno - 1]
                    code = strip_string_literals(stripped_line)
                else:
                    # Fallback only when full patch file is unavailable on disk (synthetic diff-only test).
                    inner_target = ""
                    raw_recon = []
                    stripped_recon = []
                    raw_inner = dl.text[1:]
                    stripped_line = strip_line_comments(raw_inner)
                    code = strip_string_literals(stripped_line)
                    recon_lineno = 0
                scope_label = "patches/sdcpp/**/*.patch"
            else:
                inner_target = path.split("/overlays/", 1)[1]
                if is_test_path(inner_target):
                    continue
                flines = _load_file_lines(repo_root, path, cache)
                stripped_flines = _load_stripped_file_lines(flines, path, stripped_cache)
                raw_inner = dl.text
                if 1 <= dl.line_no <= len(stripped_flines):
                    stripped_line = stripped_flines[dl.line_no - 1]
                else:
                    stripped_line = strip_line_comments(raw_inner)
                code = strip_string_literals(stripped_line)
                raw_recon = flines
                stripped_recon = stripped_flines
                recon_lineno = dl.line_no
                scope_label = "patches/sdcpp/**/overlays/**"

            if not code.strip():
                continue

            if inner_target and remaining_removed_sdcpp:
                reloc_key = (inner_target, raw_inner, stripped_line)
                if remaining_removed_sdcpp.get(reloc_key, 0) > 0:
                    remaining_removed_sdcpp[reloc_key] -= 1
                    continue

            if NEW_ABORT_RE.search(code):
                violations.append(
                    Violation(
                        "diff_no_new_abort",
                        loc,
                        f"new GGML_ABORT()/abort() forbidden in {scope_label} (propagate error status instead)",
                    )
                )
            if BARE_SETENV_RE.search(code) and not _has_line_or_prev_comment(
                raw_inner, raw_recon, recon_lineno, ALLOW_ENV_COMMENT_RE
            ):
                violations.append(
                    Violation(
                        "diff_no_bare_setenv",
                        loc,
                        f"new bare setenv()/unsetenv() forbidden in {scope_label} "
                        "(use ScopedEnvGuard or add `// ci-allow-env` justification)",
                    )
                )
            if ATOI_CALL_RE.search(code):
                violations.append(
                    Violation(
                        "diff_no_new_atoi",
                        loc,
                        f"new atoi/atol/atoll forbidden in {scope_label} (use checked strtol/strtoll helper)",
                    )
                )
            if (
                inner_target.replace("\\", "/") not in SDCPP_GETENV_EXEMPT_FILES
                and RAW_GETENV_RE.search(code)
                and not _has_line_or_prev_comment(
                    raw_inner, raw_recon, recon_lineno, ALLOW_ENV_COMMENT_RE
                )
            ):
                violations.append(
                    Violation(
                        "diff_no_raw_getenv",
                        loc,
                        f"new raw getenv() forbidden in {scope_label} outside ggml-hexagon-sd-config.h "
                        "(read via config struct or add `// ci-allow-env` justification)",
                    )
                )
            if IO_URING_RE.search(code):
                active_pp = _active_pp_conditions(stripped_recon, recon_lineno)
                if not _is_non_android_pp_guarded(active_pp):
                    violations.append(
                        Violation(
                            "diff_no_android_io_uring",
                            loc,
                            f"io_uring is blocked by Android seccomp (EACCES); do not use in {scope_label}",
                        )
                    )
            if MALLOPT_CALL_RE.search(code):
                active_pp = _active_pp_conditions(stripped_recon, recon_lineno)
                local_ctx = _local_function_window(stripped_recon, recon_lineno)
                if not (_is_android_api26_pp_guarded(active_pp) or DLSYM_MALLOPT_RE.search(local_ctx)):
                    violations.append(
                        Violation(
                            "diff_no_unguarded_mallopt",
                            loc,
                            f"mallopt() in {scope_label} requires active `__ANDROID_API__ >= 26` guard "
                            "or `dlsym(..., \"mallopt\")`",
                        )
                    )
            ram_reason = _match_duplicate_ram_threshold(code)
            if ram_reason and not _has_line_or_prev_comment(
                raw_inner, raw_recon, recon_lineno, ALLOW_RAM_THRESHOLD_COMMENT_RE
            ):
                violations.append(Violation("diff_no_duplicate_ram_thresholds", loc, ram_reason))
            continue

        # B. Kotlin coroutine safety diff ratchets (G9) & RAM-tier SSOT ratchet
        if path.startswith(kotlin_app_prefix) and path.endswith((".kt", ".java")) and not is_test_path(path):
            if Path(path).name.endswith(("Test.kt", "Test.java")):
                continue
            flines = _load_file_lines(repo_root, path, cache)
            if path.endswith(".kt"):
                if path not in kotlin_coro_cache:
                    full_text = "\n".join(flines) if flines else dl.text
                    cleaned_text = _strip_kotlin_comments_and_strings(full_text)
                    _, _, coro_catch_lines = _analyze_kotlin_coro_scopes_detailed(full_text)
                    kotlin_coro_cache[path] = (cleaned_text.splitlines(), coro_catch_lines, cleaned_text)
                cleaned_lines, coro_catch_lines, cleaned_text = kotlin_coro_cache[path]
                if 1 <= dl.line_no <= len(cleaned_lines):
                    kt_code = cleaned_lines[dl.line_no - 1]
                else:
                    kt_code = _strip_kotlin_comments_and_strings(dl.text)
            else:
                stripped_flines = _load_stripped_file_lines(flines, path, stripped_cache)
                raw_java = stripped_flines[dl.line_no - 1] if 1 <= dl.line_no <= len(stripped_flines) else strip_line_comments(dl.text)
                kt_code = strip_string_literals(raw_java)
                cleaned_lines = []
                coro_catch_lines = set()
                cleaned_text = ""

            if not kt_code.strip():
                continue

            if path not in RAM_TIER_SSOT_FILES:
                ram_reason = _match_duplicate_ram_threshold(kt_code)
                if ram_reason and not _has_line_or_prev_comment(
                    dl.text, flines, dl.line_no, ALLOW_RAM_THRESHOLD_COMMENT_RE
                ):
                    violations.append(Violation("diff_no_duplicate_ram_thresholds", loc, ram_reason))

            if path.endswith(".kt") and (
                dl.line_no in coro_catch_lines
                and KOTLIN_BROAD_CATCH_RE.search(kt_code)
                and not _has_line_or_prev_comment(dl.text, flines, dl.line_no, ALLOW_CATCH_CANCEL_COMMENT_RE)
                and not _kotlin_catch_handles_cancellation(cleaned_lines, dl.line_no)
            ):
                violations.append(
                    Violation(
                        "diff_kotlin_coro_catch_cancellation",
                        loc,
                        "broad `catch (...: Exception|Throwable)` in suspend/coroutine block must rethrow "
                        "CancellationException (or catch CancellationException first)",
                    )
                )

            if path.endswith(".kt") and (
                _is_kotlin_activity_or_service(path, cleaned_text)
                and KOTLIN_COROUTINE_SCOPE_CTOR_RE.search(kt_code)
                and not _has_line_or_prev_comment(dl.text, flines, dl.line_no, ALLOW_CORO_SCOPE_COMMENT_RE)
            ):
                violations.append(
                    Violation(
                        "diff_kotlin_unmanaged_coroutine_scope",
                        loc,
                        "new unowned `CoroutineScope(...)` in Activity/Service forbidden "
                        "(use lifecycleScope, or add `// ci-allow-coroutine-scope` if cancelled in onDestroy)",
                    )
                )
            continue

        # C. C/C++ diff ratchets
        if not is_cpp_file(path):
            continue

        flines = _load_file_lines(repo_root, path, cache)
        stripped_flines = _load_stripped_file_lines(flines, path, stripped_cache)
        if 1 <= dl.line_no <= len(stripped_flines):
            raw_code_line = stripped_flines[dl.line_no - 1]
        else:
            raw_code_line = strip_line_comments(dl.text)

        code = strip_string_literals(raw_code_line)
        if not code.strip():
            continue

        in_tests = is_test_path(path)

        # 0. RAM tier SSOT diff ratchet across C/C++ production files
        if not in_tests and path not in RAM_TIER_SSOT_FILES:
            ram_reason = _match_duplicate_ram_threshold(code)
            if ram_reason and not _has_line_or_prev_comment(
                dl.text, flines, dl.line_no, ALLOW_RAM_THRESHOLD_COMMENT_RE
            ):
                violations.append(Violation("diff_no_duplicate_ram_thresholds", loc, ram_reason))

        # G10: new process-wide mutable containers and static getenv() values make
        # runtime configuration sticky and unsafe across co-resident sessions.
        if not in_tests and (path.startswith("src/") or path.startswith("tools/server/")):
            if _has_mutable_static_container(code):
                violations.append(
                    Violation(
                        "diff_no_mutable_static_container",
                        loc,
                        "new mutable static std::vector/std::map is forbidden in runtime paths "
                        "(use instance state or thread_local storage)",
                    )
                )
            getenv_match = STATIC_GETENV_RE.search(code)
            static_match = re.search(r"\bstatic\b", code)
            if getenv_match and static_match and static_match.start() < getenv_match.start():
                violations.append(
                    Violation(
                        "diff_no_static_getenv",
                        loc,
                        "static getenv() state is forbidden in src/ and tools/server/ "
                        "(use the configuration convergence module)",
                    )
                )

        # 1. No new bare setenv()/unsetenv() in runtime paths
        if (
            not in_tests
            and path.startswith(setenv_prefixes)
            and not path.endswith("/android_env_guard.h")
            and BARE_SETENV_RE.search(code)
            and not _has_line_or_prev_comment(dl.text, flines, dl.line_no, ALLOW_ENV_COMMENT_RE)
        ):
            violations.append(
                Violation(
                    "diff_no_bare_setenv",
                    loc,
                    "new bare setenv()/unsetenv() forbidden (use ScopedEnvGuard or add `// ci-allow-env` justification)",
                )
            )

        # 1b. No new raw getenv() across the 5 runtime trees outside the 8 config convergence modules
        if (
            not in_tests
            and path.startswith(getenv_prefixes)
            and path not in CONFIG_CONVERGENCE_GETENV_FILES
            and RAW_GETENV_RE.search(code)
            and not _has_line_or_prev_comment(dl.text, flines, dl.line_no, ALLOW_ENV_COMMENT_RE)
        ):
            violations.append(
                Violation(
                    "diff_no_raw_getenv",
                    loc,
                    "new raw getenv() forbidden outside the 8 authoritative config convergence modules "
                    "(route through the subsystem config header or add `// ci-allow-env` justification)",
                )
            )

        # 1c. No new atoi()/atol()/atoll() in non-test runtime paths
        if not in_tests and path.startswith(atoi_prefixes) and ATOI_CALL_RE.search(code):
            violations.append(
                Violation(
                    "diff_no_new_atoi",
                    loc,
                    "new atoi/atol/atoll forbidden in runtime path (use checked strtol/strtoll helper)",
                )
            )

        # 2. No new GGML_ABORT() or bare abort() in runtime paths
        if not in_tests and path.startswith(abort_prefixes) and NEW_ABORT_RE.search(code):
            violations.append(
                Violation(
                    "diff_no_new_abort",
                    loc,
                    "new GGML_ABORT()/abort() forbidden in runtime path (propagate error status instead)",
                )
            )

        # 3a. No new io_uring_setup / liburing in Android-reachable paths (active #if/#endif aware)
        if not in_tests and path.startswith(android_reachable_prefixes) and IO_URING_RE.search(code):
            active_pp = _active_pp_conditions(stripped_flines, dl.line_no)
            if path.startswith("Android-App/") or not _is_non_android_pp_guarded(active_pp):
                violations.append(
                    Violation(
                        "diff_no_android_io_uring",
                        loc,
                        "io_uring is blocked by Android seccomp (EACCES); do not use in Android-reachable paths",
                    )
                )

        # 3b. No new unguarded mallopt() without active __ANDROID_API__ >= 26 guard or local dlsym
        if not in_tests and path.startswith(android_reachable_prefixes) and MALLOPT_CALL_RE.search(code):
            active_pp = _active_pp_conditions(stripped_flines, dl.line_no)
            local_ctx = _local_function_window(stripped_flines, dl.line_no, before=40, after=5)
            guarded = bool(
                _is_android_api26_pp_guarded(active_pp)
                or DLSYM_MALLOPT_RE.search(local_ctx)
            )
            if not guarded:
                violations.append(
                    Violation(
                        "diff_no_unguarded_mallopt",
                        loc,
                        "mallopt() requires active `__ANDROID_API__ >= 26` guard or `dlsym(..., \"mallopt\")` (minSdk is 24)",
                    )
                )

        # 4. No new this->synchronize() / synchronize() inside llama_context::process_ubatch
        if path.startswith("src/llama-context") and path.endswith(".cpp") and CONTEXT_SYNC_CALL_RE.search(code):
            enclosing = _enclosing_llama_context_method(flines, dl.line_no)
            if enclosing == "process_ubatch":
                violations.append(
                    Violation(
                        "diff_no_sync_in_process_ubatch",
                        loc,
                        "synchronize() inside llama_context::process_ubatch corrupts prefill timing counters",
                    )
                )

        # 5. No new unchecked ggml_backend_sched_reserve() or reserve without reset
        if not in_tests and path not in SCHED_RESERVE_EXEMPT_FILES and SCHED_RESERVE_RE.search(code):
            if _is_unchecked_sched_reserve(code, stripped_flines, dl.line_no):
                violations.append(
                    Violation(
                        "diff_checked_sched_reserve",
                        loc,
                        "ggml_backend_sched_reserve() return value must be checked or assigned",
                    )
                )
            ctx_before = _context_window(stripped_flines, dl.line_no, before=40, after=0)
            if not SCHED_RESET_RE.search(ctx_before) and not _has_line_or_prev_comment(
                dl.text, flines, dl.line_no, ALLOW_SCHED_RESERVE_RE
            ):
                violations.append(
                    Violation(
                        "diff_sched_reserve_needs_reset",
                        loc,
                        "ggml_backend_sched_reserve() added without ggml_backend_sched_reset() in surrounding context",
                    )
                )

        # 6. No new 32-bit `int nb = ... / qk` (or `QK*`) in ggml/src/ggml-quants.c
        if path == "ggml/src/ggml-quants.c" and QUANT_INT32_NB_RE.search(code):
            violations.append(
                Violation(
                    "diff_no_int32_quant_nb",
                    loc,
                    "32-bit `int nb = ... / qk` overflows on large tensors (>2^31 elements); use int64_t or size_t",
                )
            )

        # 7. G3: No new raw NewStringUTF, bare Get*ArrayElements, or unpaired AttachCurrentThread
        if not in_tests and path.startswith(android_jni_cpp_prefix):
            if RAW_NEW_STRING_UTF_RE.search(code):
                violations.append(
                    Violation(
                        "diff_no_raw_newstringutf",
                        loc,
                        "new env->NewStringUTF() forbidden (4-byte UTF-8 crashes CheckJNI); "
                        "use jni_utf8::new_jstring()",
                    )
                )
            if not path.endswith("/jni_guard.h") and RAW_GET_ARRAY_ELEMENTS_RE.search(code):
                violations.append(
                    Violation(
                        "diff_no_raw_jni_array_elements",
                        loc,
                        "new bare Get*ArrayElements() forbidden; use ScopedJni*ArrayElements from jni_guard.h",
                    )
                )
            if ATTACH_CURRENT_THREAD_RE.search(code):
                full_stripped = "\n".join(stripped_flines)
                if not DETACH_CURRENT_THREAD_RE.search(full_stripped):
                    violations.append(
                        Violation(
                            "diff_jni_attach_without_detach",
                            loc,
                            "AttachCurrentThread() added without a matching DetachCurrentThread() in the same file",
                        )
                    )

    # 8. G5: C-ABI / JNI exception containment ratchet
    violations.extend(_check_diff_c_abi_exception_containment(repo_root, added_lines, cache, stripped_cache))

    # 9. Model-ID prefix/substring branching ratchet (Android Java/Kotlin + C++)
    violations.extend(_check_diff_model_id_prefix_branching(repo_root, added_lines, cache, stripped_cache))

    # 10. sdcpp HTP wire-protocol ABI bump ratchet (patches + overlays)
    violations.extend(
        run_sdcpp_wire_abi_ratchet(
            repo_root,
            added_lines,
            file_cache=cache,
            diff_events=diff_events,
            removed_sdcpp_net=removed_sdcpp_net,
            base_ref=base_ref,
        )
    )

    return violations


def git_diff_against_base(repo_root: Path, base_ref: str) -> str:
    env = dict(os.environ)
    env["LC_ALL"] = "C.UTF-8"
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "-c",
            "core.quotepath=false",
            "diff",
            "-U0",
            "--no-color",
            f"{base_ref}...HEAD",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git diff {base_ref}...HEAD failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (defaults to git root relative to this script)",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Git base ref/SHA for diff-ratchet checks (`git diff <base>...HEAD`)",
    )
    parser.add_argument(
        "--diff-file",
        type=Path,
        default=None,
        help="Read unified diff from a file instead of running git diff (for testing)",
    )
    parser.add_argument(
        "--skip-repo-invariants",
        action="store_true",
        help="Skip full-file repo invariant checks and run diff-ratchet checks only",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    violations: List[Violation] = []

    if not args.skip_repo_invariants:
        violations.extend(run_repo_invariants(repo_root))

    diff_text: Optional[str] = None
    if args.diff_file is not None:
        diff_text = args.diff_file.read_text(encoding="utf-8", errors="replace")
    elif args.base:
        try:
            diff_text = git_diff_against_base(repo_root, args.base)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    added_count = 0
    if diff_text is not None:
        diff_events = parse_diff_events(diff_text)
        added_lines = [DiffLine(ev.path, ev.line_no, ev.text) for ev in diff_events if ev.kind == "+"]
        added_count = len(added_lines)
        removed_sdcpp_net = parse_removed_sdcpp_net_lines(
            diff_text, repo_root=repo_root, base_ref=args.base
        )
        violations.extend(
            run_diff_ratchet(
                repo_root,
                added_lines,
                removed_sdcpp_net=removed_sdcpp_net,
                diff_events=diff_events,
                base_ref=args.base,
            )
        )

    if violations:
        print(f"STATIC GUARDS FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  [{v.rule}] {v.location}: {v.message}", file=sys.stderr)
        return 1

    mode_parts = []
    if not args.skip_repo_invariants:
        mode_parts.append("repo-invariants=OK")
    if diff_text is not None:
        mode_parts.append(f"diff-ratchet=OK ({added_count} added lines scanned)")
    print("STATIC GUARDS PASS: " + ", ".join(mode_parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
