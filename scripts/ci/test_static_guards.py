#!/usr/bin/env python3
"""Unit tests for scripts/ci/check-static-guards.py."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "check-static-guards.py"
SPEC = importlib.util.spec_from_file_location("check_static_guards", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
guards = importlib.util.module_from_spec(SPEC)
import sys
sys.modules["check_static_guards"] = guards
SPEC.loader.exec_module(guards)


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_clean_repo(root: Path) -> None:
    _write(
        root,
        "Android-App/MobiInfer-Android/app/build.gradle.kts",
        """
private val MOBI_NDK_VERSION = "26.1.1234567"
private val MOBI_CMAKE_VERSION = "3.31.9"
private val MOBI_HEXAGON_TOOLS_RELATIVE = "tools/HEXAGON_Tools"
val hexagonToolsRoot = System.getenv("HEXAGON_TOOLS_ROOT")
android {
    ndkVersion = MOBI_NDK_VERSION
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <application>
        <service
            android:name=".ModelDownloadService"
            android:exported="false"
            android:foregroundServiceType="dataSync" />
        <service
            android:name=".LocalApiForegroundService"
            android:exported="false"
            android:foregroundServiceType="specialUse" />
        <service
            android:name=".CapabilityProbeHexagonService"
            android:process=":probe_htp"
            android:exported="false" />
        <service
            android:name=".CapabilityProbeVulkanService"
            android:process=":probe_vk"
            android:exported="false" />
    </application>
</manifest>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name">MobiInfer</string>
    <string name="greeting">你好 %1$s，共 %2$d 条</string>
    <string name="pct_literal">体积大 33%，速度提升 20%%</string>
</resources>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values-en/strings.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name">MobiInfer</string>
    <string name="greeting">Hello %1$s, %2$d items</string>
    <string name="pct_literal">~33% larger, 20%% faster</string>
</resources>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name">MobiInfer</string>
    <string name="greeting">%2$d Einträge für %1$s</string>
    <string name="pct_literal">~33 % größer, 20%% schneller</string>
</resources>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt",
        """package com.mobiinfer.demo
class LlamaEngine {
    private external fun init(dir: String)
    private fun onPrefillProgressFromNative(done: Int, total: Int) {}
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt",
        """package com.mobiinfer.demo
class MiniCPMApplication : android.app.Application() {
    private var probeProcess = false
    override fun onCreate() {
        super.onCreate()
        probeProcess = isProbeProcess()
        if (probeProcess) return
        LocaleManager.applyOnAppStart(this)
    }
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (probeProcess) return
    }
    override fun onLowMemory() {
        super.onLowMemory()
        if (probeProcess) return
    }
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/cpp/jni.cpp",
        """
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_init(JNIEnv *, jobject, jstring) {}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/layout/activity_ok.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<ScrollView xmlns:android="http://schemas.android.com/apk/res/android">
    <LinearLayout>
        <com.mobiinfer.demo.ExpandedRecyclerView
            android:id="@+id/list_expanded"
            android:layout_width="match_parent"
            android:layout_height="wrap_content" />
        <androidx.recyclerview.widget.RecyclerView
            android:id="@+id/list_fixed"
            android:layout_width="match_parent"
            android:layout_height="240dp" />
    </LinearLayout>
</ScrollView>
""",
    )
    _write(
        root,
        "tools/imagegen/test_image_policy.cpp",
        """#include "imagegen.h"
#include <cstddef>
static_assert(offsetof(imagegen_gen_params, prompt) == 0);
""",
    )
    # Fail-closed env-parser targets
    for rel in guards.ENV_PARSER_NO_ATOI_FILES:
        _write(root, rel, "// clean checked env parser\n")
    # Fail-closed sampling defaults parity targets
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/cpp/moe_config.h",
        """
inline constexpr float    kSamplingTempDefault              = 0.6f;
inline constexpr float    kSamplingTempMin                  = 0.0f;
inline constexpr float    kSamplingTempMax                  = 1.5f;
inline constexpr int32_t  kSamplingInteractiveTopK          = 40;
inline constexpr float    kSamplingInteractiveTopP          = 0.95f;
inline constexpr float    kSamplingInteractiveRepeatPenalty = 1.1f;
inline constexpr uint32_t kSamplingGreedySeed               = 42u;
inline EffectiveSamplingParams resolve_effective_sampling(float ui_temp) {
    EffectiveSamplingParams out{};
    if (eff_temp <= 0.0f) {
        out.top_k = 1;
        out.top_p = 1.0f;
        out.penalty_repeat = 1.0f;
        out.seed = kSamplingGreedySeed;
    }
    return out;
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SamplingTemperature.kt",
        """package com.mobiinfer.demo
object SamplingTemperature {
    const val DEFAULT = 0.6f
    const val MIN = 0.0f
    const val MAX = 1.5f
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ServerFirstChatBridge.kt",
        """package com.mobiinfer.demo
internal class ServerFirstChatBridge {
    companion object {
        internal const val SAMPLING_GREEDY_TOP_K = 1
        internal const val SAMPLING_GREEDY_TOP_P = 1.0f
        internal const val SAMPLING_GREEDY_REPEAT_PENALTY = 1.0f
        internal const val SAMPLING_INTERACTIVE_TOP_K = 40
        internal const val SAMPLING_INTERACTIVE_TOP_P = 0.95f
        internal const val SAMPLING_INTERACTIVE_REPEAT_PENALTY = 1.1f
        internal const val SAMPLING_DEFAULT_SEED = 42L
    }
}
""",
    )
    # Fail-closed G7 CTest & host script registration targets
    _write(root, "tests/test-sample-host.cpp", "int main() { return 0; }\n")
    _write(
        root,
        "tests/CMakeLists.txt",
        """add_executable(test-sample-host test-sample-host.cpp)
llama_test(test-sample-host)
set(MOBI_L0_CTESTS
    test-sample-host
)
set(MOBI_L0_NO_ASAN_CTESTS)
foreach(_t IN LISTS MOBI_L0_CTESTS)
    set_property(TEST ${_t} APPEND PROPERTY LABELS mobi-l0)
    set_property(TEST ${_t} APPEND PROPERTY LABELS mobi-asan)
endforeach()
""",
    )
    _write(
        root,
        "ggml/src/ggml-hexagon/tests/run-wire-contract-test.sh",
        "#!/usr/bin/env bash\ncc -std=c11 test.c\n",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/cpp/tests/run-jni-utf8-test.sh",
        "#!/usr/bin/env bash\nc++ -std=c++17 test.cpp\n",
    )
    _write(
        root,
        "scripts/run-regression-suite.sh",
        """#!/usr/bin/env bash
DEFAULT_CTEST_LABEL='^mobi-l0$'
HEXAGON_HOST_TEST_SCRIPTS=(
    ggml/src/ggml-hexagon/tests/run-wire-contract-test.sh
)
ANDROID_CPP_HOST_TEST_SCRIPTS=(
    Android-App/MobiInfer-Android/app/src/main/cpp/tests/run-jni-utf8-test.sh
)
""",
    )
    _write(
        root,
        ".github/workflows/regression.yml",
        """name: Core CI
jobs:
  host-asan-ubsan:
    steps:
      - run: |
          LABEL='^mobi-asan$'
          ctest -L "$LABEL"
""",
    )
    _write(
        root,
        ".github/workflows/sdcpp-imagegen.yml",
        "name: ImageGen CI\n",
    )
    _write(
        root,
        "tools/server/server.cpp",
        """
void configure(httplib::Server & server) {
    server.set_exception_handler([](const httplib::Request &, httplib::Response &, const std::exception_ptr &) {});
}
""",
    )
    abi = "#pragma once\n"
    patch = (
        "diff --git a/include/sd_moe_provider.h b/include/sd_moe_provider.h\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/include/sd_moe_provider.h\n"
        "@@ -0,0 +1 @@\n"
        "+#pragma once\n"
    )
    _write(root, "src/moe/sd_moe_abi.h", abi)
    _write(root, "patches/sdcpp/60-sd-moe-context.patch", patch)
    _write(root, "patches/sdcpp/series", "60-sd-moe-context.patch\n")
    lock = {
        "series_sha256": hashlib.sha256(b"60-sd-moe-context.patch\n").hexdigest(),
        "patches": [{"name": "60-sd-moe-context.patch", "sha256": hashlib.sha256(patch.encode()).hexdigest()}],
    }
    _write(root, "patches/sdcpp/source.lock", json.dumps(lock, indent=2) + "\n")
    # Fail-closed RAM tier SSOT & declarative capability guard targets
    _write(
        root,
        "common/ram_tier.h",
        """#pragma once
#include <cstdint>
namespace mobiinfer {
inline constexpr uint64_t kRamTier6GbBytes  =  7000000000ULL;
inline constexpr uint64_t kRamTier12GbBytes = 11000000000ULL;
inline constexpr uint64_t kRamTier16GbBytes = 14000000000ULL;
inline constexpr uint64_t kRamTier24GbBytes = 20000000000ULL;
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RamTier.kt",
        """package com.mobiinfer.demo
enum class RamTier {
    UNKNOWN, RAM_LE_6G, RAM_8G, RAM_12G, RAM_16G, RAM_24G_PLUS;
    companion object {
        private const val SIX_GB = 7_000_000_000L
        private const val TWELVE_GB = 11_000_000_000L
        private const val SIXTEEN_GB = 14_000_000_000L
        private const val TWENTY_FOUR_GB = 20_000_000_000L
    }
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/CompatibilityEvaluator.kt",
        """package com.mobiinfer.demo.capability
import com.mobiinfer.demo.RamTier
object CompatibilityEvaluator {
    fun evaluate(ramBytes: Long, quant: String): Boolean {
        val tier = RamTier.fromBytes(ramBytes)
        return tier >= RamTier.RAM_8G && quant.uppercase().contains("Q4_K")
    }
}
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeModelCompatibility.kt",
        """package com.mobiinfer.demo
internal object RuntimeModelCompatibility {
    fun sameId(firstId: String, secondId: String): Boolean = firstId == secondId
}
""",
    )


def _diff_for_added(rel_path: str, start_line: int, lines: list[str]) -> str:
    body = "\n".join(f"+{ln}" for ln in lines)
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"--- a/{rel_path}\n"
        f"+++ b/{rel_path}\n"
        f"@@ -1,0 +{start_line},{len(lines)} @@\n"
        f"{body}\n"
    )


class RepoInvariantTests(unittest.TestCase):
    def test_clean_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            self.assertEqual(guards.run_repo_invariants(root), [])

    def test_hexagon_arch_upward_clamp_guard_has_positive_and_negative_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            good = (
                "const int arch = 73;\n"
                "if (arch == 73) return HexagonHtpArch::V73;\n"
                "const int selected = is_sm8735 ? 73 : 0;\n"
                "const int fallback = raw_arch < 73 ? 0 : raw_arch;\n"
                "if (opt_arch < 73) { return 0; }\n"
                "if (opt_arch == 73) return HexagonHtpArch::V73;\n"
            )
            _write(root, "src/hexagon-good.cpp", good)
            self.assertEqual(guards.check_no_hexagon_arch_upward_clamp(root), [])
            _write(root, "src/hexagon-good.kt", "val arch = 73\nif (arch == 73) return HexagonArch.V73\n")
            self.assertEqual(guards.check_no_hexagon_arch_upward_clamp(root), [])
            _write(root, "src/hexagon-bad.cpp", "if (arch < 73) return 73;\n")
            hits = guards.check_no_hexagon_arch_upward_clamp(root)
            self.assertTrue(any(hit.rule == "no_hexagon_arch_upward_clamp" for hit in hits))
            _write(root, "src/hexagon-bad-map.cpp", "return soc == SM8450 ? V73 : V81;\n")
            hits = guards.check_no_hexagon_arch_upward_clamp(root)
            self.assertGreaterEqual(len([hit for hit in hits if hit.rule == "no_hexagon_arch_upward_clamp"]), 2)
            _write(
                root,
                "src/hexagon-bad-quoted-map.cpp",
                'return SocSpec("SM8450", V73);\n'
                'if (contains_soc_token(soc_model, "SM8475")) return V73;\n',
            )
            hits = guards.check_no_hexagon_arch_upward_clamp(root)
            self.assertGreaterEqual(
                len([hit for hit in hits if hit.rule == "no_hexagon_arch_upward_clamp"]),
                4,
            )

    def test_hexagon_guard_handles_multiline_mappings_and_patched_probe_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root, "src/hexagon_arch.h",
                   'if (contains_soc_token(soc, "SM8475") ||\n'
                   '    contains_soc_token(soc, "SM8450")) {\n'
                   '    return HexagonHtpArch::V73;\n}\n')
            _write(root, "patches/sdcpp/legacy.patch",
                   ' int err = htpdrv_get_arch(CDSP_DOMAIN_ID, &opt_arch);\n'
                   ' if (err != 0) {\n'
                   '-    opt_arch = 0;\n'
                   '+    opt_arch = 73;\n'
                   ' }\n')
            _write(root, "patches/sdcpp/fixed.patch",
                   ' if (opt_arch < 73) {\n'
                   '-    opt_arch = 73;\n'
                   '+    opt_ndev = 0;\n'
                   '+    return;\n'
                   ' }\n')
            _write(root, "src/low.cpp", 'if (opt_arch < 73) {\n    opt_arch = 73;\n}\n')
            _write(root, "src/legacy.kt", 'SocSpec("SM8350", HexagonArch.V73)\n')
            hits = guards.check_no_hexagon_arch_upward_clamp(root)
            self.assertCountEqual([hit.location for hit in hits], [
                "src/hexagon_arch.h:3", "patches/sdcpp/legacy.patch:4", "src/low.cpp:2", "src/legacy.kt:1",
            ])

    def test_probe_process_guard_rejects_exported_service(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            self.assertEqual(guards.check_probe_process_guards(root), [])
            manifest = root / "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    'android:name=".CapabilityProbeHexagonService"\n            android:process=":probe_htp"\n            android:exported="false"',
                    'android:name=".CapabilityProbeHexagonService"\n            android:process=":probe_htp"\n            android:exported="true"',
                ),
                encoding="utf-8",
            )
            self.assertTrue(guards.check_probe_process_guards(root))

    def test_probe_process_guard_rejects_import_before_early_return(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            app = root / "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt"
            app.write_text(
                app.read_text(encoding="utf-8").replace(
                    "probeProcess = isProbeProcess()",
                    "LocalModelImport.cleanInterrupted(importRoot)\n        probeProcess = isProbeProcess()",
                ),
                encoding="utf-8",
            )
            self.assertTrue(guards.check_probe_process_guards(root))

    def test_build_gradle_missing_legacy_packaging_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/build.gradle.kts",
                "android { packaging { jniLibs { /* useLegacyPackaging = true */ } } }\n",
            )
            hits = guards.check_build_gradle_legacy_packaging(root)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].rule, "build_gradle_legacy_packaging")

    def test_build_gradle_false_legacy_packaging_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/build.gradle.kts",
                "android { packaging { jniLibs { useLegacyPackaging = false } } }\n",
            )
            hits = guards.check_build_gradle_legacy_packaging(root)
            self.assertTrue(any(h.rule == "build_gradle_legacy_packaging" for h in hits))

    def test_manifest_exported_fgs_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml",
                """<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <application>
        <service
            android:name=".ExposedService"
            android:exported="true"
            android:foregroundServiceType="specialUse" />
        <service
            android:name=".MissingExportedService"
            android:foregroundServiceType="dataSync" />
    </application>
</manifest>
""",
            )
            hits = guards.check_manifest_fgs_exported(root)
            self.assertEqual(len(hits), 2)
            self.assertTrue(all(h.rule == "manifest_fgs_not_exported" for h in hits))

    def test_strings_xml_missing_key_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings.xml",
                """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name">MobiInfer</string>
    <string name="pct_literal">~33 % größer, 20%% schneller</string>
</resources>
""",
            )
            hits = guards.check_strings_xml_parity(root)
            self.assertEqual(len(hits), 1)
            self.assertIn("greeting", hits[0].message)

    def test_strings_xml_format_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-en/strings.xml",
                """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name">MobiInfer</string>
    <string name="greeting">Hello %1$s, %2$s items</string>
    <string name="pct_literal">~33% larger, 20%% faster</string>
</resources>
""",
            )
            hits = guards.check_strings_xml_parity(root)
            self.assertEqual(len(hits), 1)
            self.assertIn("format specifier mismatch", hits[0].message)

    def test_strings_xml_invalid_xml_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings.xml",
                "<resources><string name='broken'>unclosed</resources>",
            )
            hits = guards.check_strings_xml_parity(root)
            self.assertEqual(len(hits), 1)
            self.assertIn("invalid XML", hits[0].message)

    def test_llama_engine_internal_external_fun_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt",
                """package com.mobiinfer.demo
class LlamaEngine {
    // internal external fun commentOnly()
    internal external fun badJniBridge(): Int
}
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ImageEngine.kt",
                """package com.mobiinfer.demo
class ImageEngine {
    internal external fun badImageBridge(): Int
}
""",
            )
            hits = guards.check_kotlin_jni_visibility(root)
            self.assertEqual(len(hits), 2)
            self.assertTrue(all(h.rule == "kotlin_jni_visibility" for h in hits))
            self.assertTrue(any("LlamaEngine.kt:4" in h.location for h in hits))
            self.assertTrue(any("ImageEngine.kt:3" in h.location for h in hits))

    def test_recyclerview_in_scrollview_wrap_content_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/layout/bad.xml",
                """<?xml version="1.0" encoding="utf-8"?>
<ScrollView xmlns:android="http://schemas.android.com/apk/res/android">
    <androidx.recyclerview.widget.RecyclerView
        android:id="@+id/rv_bad"
        android:layout_width="match_parent"
        android:layout_height="wrap_content" />
</ScrollView>
""",
            )
            hits = guards.check_layout_recyclerview_in_scrollview(root)
            self.assertEqual(len(hits), 1)
            self.assertIn("rv_bad", hits[0].message)

    def test_recyclerview_in_nested_scrollview_zero_dp_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/layout/bad_nested.xml",
                """<?xml version="1.0" encoding="utf-8"?>
<androidx.core.widget.NestedScrollView xmlns:android="http://schemas.android.com/apk/res/android">
    <androidx.recyclerview.widget.RecyclerView
        android:id="@+id/rv_zero"
        android:layout_width="match_parent"
        android:layout_height="0dp" />
</androidx.core.widget.NestedScrollView>
""",
            )
            hits = guards.check_layout_recyclerview_in_scrollview(root)
            self.assertEqual(len(hits), 1)
            self.assertIn("rv_zero", hits[0].message)

    def test_env_parser_no_atoi_blocks_calls_and_ignores_comments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "src/llama-moe-env.cpp",
                """// Previously used std::atoi(v) and atoll(v)
const char * msg = "do not call atoi(x)";
int good = (int) std::strtol(s, &end, 10);
int bad1 = std::atoi(s);
long bad2 = atol(s);
long long bad3 = ::atoll(s);
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp",
                """int bad4 = atoi(raw);
""",
            )
            hits = guards.check_env_parser_no_atoi(root)
            self.assertEqual(len(hits), 4)
            self.assertTrue(all(h.rule == "env_parser_no_atoi" for h in hits))
            self.assertEqual(
                {h.location for h in hits},
                {
                    "src/llama-moe-env.cpp:4",
                    "src/llama-moe-env.cpp:5",
                    "src/llama-moe-env.cpp:6",
                    "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1",
                },
            )

            # Clean checked parsers pass
            _write(
                root,
                "src/llama-moe-env.cpp",
                """// Replaced std::atoi with strtol
int ok = (int) std::strtol(s, &end, 10);
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp",
                """int ok = android_env_get_int_bounded("K", 0, 0, 10);
""",
            )
            self.assertEqual(guards.check_env_parser_no_atoi(root), [])

    def test_env_parser_no_atoi_covers_split_moe_and_config_modules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            split_targets = (
                "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime_session.cpp",
                "Android-App/MobiInfer-Android/app/src/main/cpp/moe_probe.cpp",
                "Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h",
                "Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h",
                "src/llama-context-config.h",
                "src/llama-kv-config.h",
                "src/llama-model-config.h",
                "tools/server/server-runtime-config.h",
                "common/common-runtime-config.h",
            )
            for rel in split_targets:
                _write(root, rel, "int bad = std::atoi(raw);\n")
            hits = guards.check_env_parser_no_atoi(root)
            self.assertTrue(all(h.rule == "env_parser_no_atoi" for h in hits))
            self.assertEqual(
                {h.location for h in hits},
                {f"{rel}:1" for rel in split_targets},
            )

    def test_kotlin_suspend_run_catching_blocks_coro_allows_sync_and_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt",
                """package com.mobiinfer.demo
class Sample {
    fun syncOk(): Int = runCatching { 1 }.getOrDefault(0)

    fun syncBlockOk() {
        runCatching { doSync() }
    }

    suspend fun safeSuspend() {
        // runCatching { ignoredInComment() }
        val s = "runCatching { ignoredInString() }"
        runCatchingNonCancellation { work() }
    }

    suspend fun badSuspend() {
        runCatching { work() }
    }

    suspend fun badSingleExpr(): Result<Int> = runCatching { work() }

    fun launchInsideSync() {
        scope.launch {
            runCatching { work() }
        }
    }

    fun withContextInsideSuspend(block: suspend () -> Unit) {
        scope.launch(
            Dispatchers.IO
        ) {
            runCatching { work() }
        }
    }

    fun sameLineLaunch() {
        scope.launch { runCatching { work() } }
    }

    suspend fun multiLineHeader(
        a: Int = 1,
        cb: () -> Unit = {},
    ): Result<Int> = runCatching {
        work(a)
    }

    suspend fun multiLineNextLineEq(
        a: Int,
    ) =
        runCatching { work(a) }

    fun syncBeforeLaunchOk() {
        runCatching { syncWork() }; scope.launch { safeWork() }
    }

    suspend fun nestedLocalSyncOk() {
        fun localSync(): Result<Int> = runCatching { 1 }
        localSync()
    }

    fun launcherNoLeak() {
        try {
            permissionLauncher.launch("android.permission.POST_NOTIFICATIONS")
        } catch (e: Exception) {
            runCatching { log(e) }
        }
        btn.setOnClickListener { runCatching { click() } }
    }

    suspend fun exprIfElseBad(c: Boolean) = if (c) {
        1
    } else {
        runCatching { 2 }
    }

    suspend fun exprTryCatchFinallyBad() = try {
        work()
    } catch (e: Exception) {
        runCatching { fallback() }
    } finally {
        runCatching { cleanup() }
    }

    fun builderArgLambdaBad() {
        scope.launch(CoroutineExceptionHandler { _, _ -> runCatching { log() } }) {
            runCatching { work() }
        }
    }
}

fun interface SyncAfterBodylessSuspend {
    suspend fun execute(x: Int): Int
}

class SyncStateAfterInterface {
    init { runCatching { check(true) } }
    val v = runCatching { 1 }
}
""",
            )
            hits = guards.check_kotlin_suspend_run_catching(root)
            self.assertTrue(all(h.rule == "kotlin_suspend_run_catching" for h in hits))
            self.assertEqual(
                [h.location for h in hits],
                [
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:16",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:19",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:23",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:31",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:36",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:42",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:49",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:72",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:78",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:80",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Sample.kt:85",
                ],
            )

    def test_kotlin_coro_scope_real_repo_no_false_positives(self) -> None:
        """Regression guard for Round-1 B1 sites on the actual repository tree."""
        repo_root = Path(__file__).resolve().parents[2]
        mm_path = repo_root / "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelManagerActivity.kt"
        to_path = repo_root / "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/tools/ToolOrchestrator.kt"
        if mm_path.is_file():
            bad, coro = guards._analyze_kotlin_coro_scopes(mm_path.read_text(encoding="utf-8", errors="replace"))
            self.assertEqual(bad, [])
            self.assertNotIn(279, coro)
        if to_path.is_file():
            bad, coro = guards._analyze_kotlin_coro_scopes(to_path.read_text(encoding="utf-8", errors="replace"))
            self.assertEqual(bad, [])
            for ln in range(92, 126):
                self.assertNotIn(ln, coro, f"ToolOrchestrator.kt:{ln} falsely marked as coroutine scope")

    def test_sdcpp_patch_lock_integrity_g2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            self.assertEqual(guards.check_sdcpp_patch_lock_integrity(root), [])

            _write(root, "patches/sdcpp/series", "60-sd-moe-context.patch\n61-orphan.patch\n")
            hits = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any(h.rule == "sdcpp_patch_lock_integrity" for h in hits))

            _write(root, "patches/sdcpp/series", "60-sd-moe-context.patch\n")
            _write(root, "src/moe/sd_moe_abi.h", "#pragma once\n/* drift */\n")
            hits = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("byte-for-byte" in h.message for h in hits))

    def test_kotlin_cpp_jni_symbol_parity_g4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            self.assertEqual(guards.check_kotlin_cpp_jni_symbol_parity(root), [])

            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt",
                "package com.mobiinfer.demo\nclass LlamaEngine {\n"
                "    private external fun init(dir: String)\n"
                "    private external fun native_init()\n}\n",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/jni.cpp",
                "JNIEXPORT void JNICALL\n"
                "Java_com_mobiinfer_demo_LlamaEngine_init(JNIEnv *, jobject, jstring) {}\n"
                "JNIEXPORT void JNICALL\n"
                "Java_com_mobiinfer_demo_LlamaEngine_native_1init(JNIEnv *, jobject) {}\n",
            )
            self.assertEqual(guards.check_kotlin_cpp_jni_symbol_parity(root), [])

            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt",
                "package com.mobiinfer.demo\nclass LlamaEngine {\n    private external fun missing_name()\n}\n",
            )
            hits = guards.check_kotlin_cpp_jni_symbol_parity(root)
            self.assertTrue(any(h.rule == "jni_symbol_parity" for h in hits))

            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/path.cpp",
                'const char * bad = "/data/data/com.mobiinfer.demo/files";\n',
            )
            hits = guards.check_kotlin_cpp_jni_symbol_parity(root)
            self.assertTrue(any(h.rule == "no_hardcoded_android_data_path" for h in hits))

            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/path.cpp",
                'const char * allowed = "/data/data/"; // ci-allow-android-data-path: URI rejection prefix\n',
            )
            hits = guards.check_kotlin_cpp_jni_symbol_parity(root)
            self.assertFalse(any(h.rule == "no_hardcoded_android_data_path" for h in hits))

            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Path.kt",
                'package com.mobiinfer.demo\nclass Path {\n'
                '    val bad = "/data/user/0/com.mobiinfer.demo/files"\n}\n',
            )
            hits = guards.check_kotlin_cpp_jni_symbol_parity(root)
            self.assertTrue(any(h.rule == "no_hardcoded_android_data_path" for h in hits))

    def test_g10_static_state_gradle_and_server_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            self.assertEqual(guards.check_no_mutable_static_and_gradle_ssot(root), [])

            gradle = root / "Android-App/MobiInfer-Android/app/build.gradle.kts"
            clean = gradle.read_text(encoding="utf-8")
            for regression in (
                clean + 'val other = System.getenv("HEXAGON_TOOLS_ROOT")\n',
                clean + 'val path = "$sdk/ndk/26.1.1234567"\n',
                clean + 'val path = "$sdk/cmake/3.31.9/bin/cmake"\n',
                clean.replace("tools/HEXAGON_Tools", "tools/HEXAGON_Tools/20.0.01"),
            ):
                with self.subTest(gradle=regression):
                    gradle.write_text(regression, encoding="utf-8")
                    hits = guards.check_no_mutable_static_and_gradle_ssot(root)
                    self.assertEqual([h.rule for h in hits], ["gradle_toolchain_ssot"])
            gradle.write_text(clean, encoding="utf-8")

            _write(root, "tools/server/server.cpp", "httplib::Server server;\n")
            hits = guards.check_no_mutable_static_and_gradle_ssot(root)
            self.assertTrue(any(h.rule == "server_exception_handler" for h in hits))

    def test_missing_targets_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)

            # Remove one env parser file -> env_parser_no_atoi fails closed
            (root / "src/llama-moe-env.cpp").unlink()
            hits = guards.check_env_parser_no_atoi(root)
            self.assertEqual([h.rule for h in hits], ["env_parser_no_atoi"])
            self.assertIn("not found", hits[0].message)

            # Remove SamplingTemperature.kt -> sampling_defaults_parity fails closed
            (root / "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SamplingTemperature.kt").unlink()
            hits = guards.check_sampling_defaults_parity(root)
            self.assertEqual([h.rule for h in hits], ["sampling_defaults_parity"])

            # Remove all layout XMLs -> layout_recyclerview_in_scrollview fails closed
            (root / "Android-App/MobiInfer-Android/app/src/main/res/layout/activity_ok.xml").unlink()
            hits = guards.check_layout_recyclerview_in_scrollview(root)
            self.assertEqual([h.rule for h in hits], ["layout_recyclerview_in_scrollview"])

            # Remove RAM tier SSOT & capability targets -> fail closed
            (root / "common/ram_tier.h").unlink()
            hits = guards.check_no_duplicate_ram_thresholds(root)
            self.assertEqual([h.rule for h in hits], ["no_duplicate_ram_thresholds"])

            (root / "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeModelCompatibility.kt").unlink()
            hits = guards.check_no_new_model_id_prefix_branching(root)
            self.assertEqual([h.rule for h in hits], ["no_model_id_prefix_branching"])

            # Remove java dir -> kotlin_suspend_run_catching fails closed
            import shutil
            shutil.rmtree(root / "Android-App/MobiInfer-Android/app/src/main/java")
            hits = guards.check_kotlin_suspend_run_catching(root)
            self.assertEqual([h.rule for h in hits], ["kotlin_suspend_run_catching"])

    def test_no_duplicate_ram_thresholds_repo_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)

            # 1. Legitimate SSOT consumption, live headroom budgets, validity checks, comments & tests pass.
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/CleanPolicy.kt",
                """package com.mobiinfer.demo
object CleanPolicy {
    // Previously checked totalRamGb >= 16 or 14_000_000_000L
    const val DOC = "ramBytes >= 16L * 1024 * 1024 * 1024"
    fun check(ramBytes: Long, availableRamBytes: Long, totalMem: Long): Boolean {
        if (ramBytes <= 0L || totalMem <= 0L) return false
        val tier = RamTier.fromBytes(ramBytes)
        return tier >= RamTier.RAM_16G && availableRamBytes >= 2L * 1024 * 1024 * 1024
    }
    fun allowedOverride(totalRamGb: Int): Boolean =
        totalRamGb >= 16 // ci-allow-ram-threshold: documented legacy migration check
}
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/clean_policy.h",
                """#pragma once
#include "common/ram_tier.h"
inline bool is_high_ram(int64_t phys_ram_bytes) {
    // Old threshold: 14000000000LL / 13.0 * kGiB
    return phys_ram_bytes > 0 && phys_ram_bytes >= static_cast<int64_t>(mobiinfer::kRamTier16GbBytes);
}
""",
            )
            # Unit tests are exempt.
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/test/java/com/mobiinfer/demo/CleanPolicyTest.kt",
                "val fixture16g = 14_000_000_000L\n",
            )
            _write(
                root,
                "tests/test-ram-fixture.cpp",
                "constexpr uint64_t kFixture = 14000000000ULL;\n",
            )
            self.assertEqual(guards.check_no_duplicate_ram_thresholds(root), [])

            # 2. Cross-language SSOT drift between common/ram_tier.h and RamTier.kt is caught.
            kt_ssot = root / guards.RAM_TIER_KT_SSOT
            orig_kt_ssot = kt_ssot.read_text(encoding="utf-8")
            kt_ssot.write_text(orig_kt_ssot.replace("14_000_000_000L", "15_000_000_000L"), encoding="utf-8")
            drift_hits = guards.check_no_duplicate_ram_thresholds(root)
            self.assertTrue(any("SSOT mismatch" in h.message for h in drift_hits))
            kt_ssot.write_text(orig_kt_ssot, encoding="utf-8")

            # 3. Duplicate RAM threshold definitions and hardcoded comparisons are rejected.
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt",
                """package com.mobiinfer.demo
object BadRam {
    private const val RAM_16G_BYTES = 16L * 1024 * 1024 * 1024
    val cutoff = 13.0 * 1024 * 1024 * 1024
    val decimalCutoff = 14_000_000_000L
    fun badGb(totalRamGb: Int): Boolean = totalRamGb >= 16
    fun badBytes(ramBytes: Long): Boolean = ramBytes >= 16L * 1024L * 1024L * 1024L
    fun badShift(ramBytes: Long): Boolean = ramBytes >= (12L shl 30)
    fun badDiv(ramBytes: Long): Boolean = ramBytes / GIB >= 16
    fun badMb(totalRamMb: Long): Boolean = totalRamMb >= 12_000L
}
""",
            )
            _write(
                root,
                "tools/imagegen/bad_policy.h",
                """#pragma once
inline constexpr int64_t kRamTier16GbBytes = 14000000000LL;
inline bool bad_cmp(int64_t ram_gb, int64_t phys_ram_bytes) {
    return ram_gb >= 12 || phys_ram_bytes >= (16ULL << 30);
}
""",
            )
            _write(
                root,
                "patches/sdcpp/99-bad-ram.patch",
                """diff --git a/src/policy.cpp b/src/policy.cpp
--- a/src/policy.cpp
+++ b/src/policy.cpp
@@ -1,2 +1,2 @@
-if (ram_gb >= 16) return true;
+if (ram_gb >= 12) return true;
""",
            )
            hits = guards.check_no_duplicate_ram_thresholds(root)
            hit_locs = {h.location for h in hits}
            self.assertTrue(all(h.rule == "no_duplicate_ram_thresholds" for h in hits))
            for expected_loc in (
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:3",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:4",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:5",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:6",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:7",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:8",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:9",
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BadRam.kt:10",
                "tools/imagegen/bad_policy.h:2",
                "tools/imagegen/bad_policy.h:4",
                "patches/sdcpp/99-bad-ram.patch:6",
            ):
                self.assertIn(expected_loc, hit_locs)
            # Removed '-' line in patch must not be reported.
            self.assertNotIn("patches/sdcpp/99-bad-ram.patch:5", hit_locs)

    def test_no_model_id_prefix_branching_strict_repo_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)

            # 1. Clean capability/ & RuntimeModelCompatibility.kt with non-model string checks + comments pass.
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/ModelCapabilitySpec.kt",
                """package com.mobiinfer.demo.capability
// Never use modelId.startsWith("qwen") or id.contains("moss") here.
object ModelCapabilitySpec {
    fun check(osFlavor: String, quant: String): Boolean =
        osFlavor.equals("HYPEROS", ignoreCase = true) || quant.uppercase().contains("Q4_K")
}
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeModelCompatibility.kt",
                """package com.mobiinfer.demo
internal object RuntimeModelCompatibility {
    fun same(first: Model, second: Model, modelId: String?): Boolean =
        first.id == second.id && selected.id != modelId
}
""",
            )
            self.assertEqual(guards.check_no_new_model_id_prefix_branching(root), [])

            # 2. Legacy model-ID branching outside capability/ & RuntimeModelCompatibility.kt is NOT flagged in full-repo mode.
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LegacyModelInfo.kt",
                """package com.mobiinfer.demo
class LegacyModelInfo(val id: String) {
    val isLegacyQwen: Boolean get() = id.startsWith("qwen4-35b-a3b")
}
""",
            )
            self.assertEqual(guards.check_no_new_model_id_prefix_branching(root), [])

            # 3. Any model-ID prefix/substring/literal branching in capability/ or RuntimeModelCompatibility.kt is hard-blocked
            #    (even with a ci-allow-model-id comment; zero tolerance in strict scope).
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/BadCapability.kt",
                """package com.mobiinfer.demo.capability
object BadCapability {
    fun a(modelId: String): Boolean = modelId.startsWith("custom-") // ci-allow-model-id
    fun b(id: String): Boolean = id.lowercase().contains("moss")
    fun c(slug: String): Boolean = slug.contains("krea", ignoreCase = true)
}
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeModelCompatibility.kt",
                """package com.mobiinfer.demo
internal object RuntimeModelCompatibility {
    fun bad(model: Model): Boolean = model.id == "qwen4-35b-a3b"
}
""",
            )
            hits = guards.check_no_new_model_id_prefix_branching(root)
            self.assertTrue(all(h.rule == "no_model_id_prefix_branching" for h in hits))
            self.assertEqual(
                {h.location for h in hits},
                {
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/BadCapability.kt:3",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/BadCapability.kt:4",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability/BadCapability.kt:5",
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeModelCompatibility.kt:3",
                },
            )

    def test_g7_ctest_and_host_test_registration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            self.assertEqual(guards.check_ctest_and_host_test_registration(root), [])

            # 1. Orphan test-*.cpp not registered in tests/CMakeLists.txt -> caught
            _write(root, "tests/test-orphan-new.cpp", "int main() { return 0; }\n")
            hits = guards.check_ctest_and_host_test_registration(root)
            self.assertTrue(any("test-orphan-new.cpp" in h.location for h in hits))
            (root / "tests/test-orphan-new.cpp").unlink()

            # 2. Registered CTest missing from MOBI_L0_CTESTS -> caught
            _write(root, "tests/test-unwired.cpp", "int main() { return 0; }\n")
            cmake_path = root / "tests/CMakeLists.txt"
            orig_cmake = cmake_path.read_text(encoding="utf-8")
            cmake_path.write_text(
                orig_cmake + "\nadd_executable(test-unwired test-unwired.cpp)\nllama_test(test-unwired)\n",
                encoding="utf-8",
            )
            hits = guards.check_ctest_and_host_test_registration(root)
            self.assertTrue(any("test-unwired" in h.message for h in hits))
            cmake_path.write_text(orig_cmake, encoding="utf-8")
            (root / "tests/test-unwired.cpp").unlink()

            # 3. Hardcoded CTest regex in run-regression-suite.sh -> caught
            reg_path = root / "scripts/run-regression-suite.sh"
            orig_reg = reg_path.read_text(encoding="utf-8")
            reg_path.write_text("DEFAULT_CTEST_REGEX='^test-(moe-)'\n" + orig_reg, encoding="utf-8")
            hits = guards.check_ctest_and_host_test_registration(root)
            self.assertTrue(any("DEFAULT_CTEST_REGEX" in h.message for h in hits))
            reg_path.write_text(orig_reg, encoding="utf-8")

            # 4. Unwired pure-host Hexagon script -> caught; sim script -> ignored; sdcpp script -> checked in sdcpp workflow
            _write(root, "ggml/src/ggml-hexagon/tests/run-new-host-test.sh", "#!/usr/bin/env bash\nc++ t.cpp\n")
            _write(root, "ggml/src/ggml-hexagon/tests/run-new-sim-test.sh", "#!/usr/bin/env bash\nhexagon-sim a.elf\n")
            _write(root, "ggml/src/ggml-hexagon/tests/run-sdcpp-pol-test.sh", "#!/usr/bin/env bash\nprepare-sdcpp\n")
            hits = guards.check_ctest_and_host_test_registration(root)
            self.assertTrue(any("run-new-host-test.sh" in h.location for h in hits))
            self.assertTrue(any("run-sdcpp-pol-test.sh" in h.location for h in hits))
            self.assertFalse(any("run-new-sim-test.sh" in h.location for h in hits))
            (root / "ggml/src/ggml-hexagon/tests/run-new-host-test.sh").unlink()
            (root / "ggml/src/ggml-hexagon/tests/run-new-sim-test.sh").unlink()
            (root / "ggml/src/ggml-hexagon/tests/run-sdcpp-pol-test.sh").unlink()

            # 5. Unwired Android C++ host script -> caught
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/tests/run-extra-test.sh",
                "#!/usr/bin/env bash\nc++ t.cpp\n",
            )
            hits = guards.check_ctest_and_host_test_registration(root)
            self.assertTrue(any("run-extra-test.sh" in h.location for h in hits))


class DiffRatchetTests(unittest.TestCase):
    def _run_diff(self, root: Path, rel_path: str, full_content: str, added_start: int, added_lines: list[str]):
        _write(root, rel_path, full_content)
        diff = _diff_for_added(rel_path, added_start, added_lines)
        parsed = guards.parse_added_diff_lines(diff)
        return guards.run_diff_ratchet(root, parsed)

    def test_bare_setenv_blocked_and_allowlisted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp"
            hits = self._run_diff(root, rel, 'setenv("FOO", "1", 1);\n', 1, ['setenv("FOO", "1", 1);'])
            self.assertEqual([h.rule for h in hits], ["diff_no_bare_setenv"])

            hits_unset = self._run_diff(root, rel, 'unsetenv("FOO");\n', 1, ['unsetenv("FOO");'])
            self.assertEqual([h.rule for h in hits_unset], ["diff_no_bare_setenv"])

            # Explicit // ci-allow-env justification is permitted
            hits_ok = self._run_diff(
                root,
                rel,
                'setenv("FOO", "1", 1); // ci-allow-env: single-threaded init\n',
                1,
                ['setenv("FOO", "1", 1); // ci-allow-env: single-threaded init'],
            )
            self.assertEqual(hits_ok, [])

            # ScopedEnvGuard is permitted
            hits_guard = self._run_diff(root, rel, 'guard.set("FOO", "1");\n', 1, ['guard.set("FOO", "1");'])
            self.assertEqual(hits_guard, [])

    def test_g10_static_container_and_getenv_ratchets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "src/runtime-state.cpp"
            hits = self._run_diff(
                root,
                rel,
                "static std::vector<int> cache;\n",
                1,
                ["static std::vector<int> cache;"],
            )
            self.assertEqual([h.rule for h in hits], ["diff_no_mutable_static_container"])

            hits_map = self._run_diff(
                root,
                "tools/server/server-state.cpp",
                "static std::map<int, int> cache;\n",
                1,
                ["static std::map<int, int> cache;"],
            )
            self.assertEqual([h.rule for h in hits_map], ["diff_no_mutable_static_container"])

            hits_getenv = self._run_diff(
                root,
                rel,
                'static const char * mode = std::getenv("MODE");\n',
                1,
                ['static const char * mode = std::getenv("MODE");'],
            )
            self.assertIn("diff_no_static_getenv", [h.rule for h in hits_getenv])

            for line in (
                "static thread_local std::vector<int> cache;",
                "thread_local static std::map<int, int> cache;",
                "const static std::vector<int> limits = {1, 2};",
                "static std::vector<int> const limits = {1, 2};",
                "static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {",
                "static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {",
                "static void init_quantize_state_counters(quantize_state_impl & qs, std::vector<tensor_metadata> & metadata) {",
                "static std::vector<std::string> split_csv(const std::string & s) {",
                "static std::vector<ggml_backend_buffer_t> part_leaf_buffers(const moe_window_arena::part & p);",
                "static std::vector<int> ids();",
                "static std::vector<int> ids(int count);",
            ):
                with self.subTest(line=line):
                    self.assertEqual(self._run_diff(root, rel, line + "\n", 1, [line]), [])

            for line in (
                "static std::vector<int> slots(8);",
                "static std::vector<int> slots(8, 0);",
                "static std::map<int, std::vector<int>> cache{};",
                "static std::vector<const char *> labels = make_labels();",
                "void update() { static std::vector<int> cache; }",
            ):
                with self.subTest(line=line):
                    hits = self._run_diff(root, rel, line + "\n", 1, [line])
                    self.assertEqual([h.rule for h in hits], ["diff_no_mutable_static_container"])

            # android_env_guard.h itself is exempt
            guard_hdr = "Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h"
            hits_hdr = self._run_diff(root, guard_hdr, '::setenv(k, v, 1);\n', 1, ['::setenv(k, v, 1);'])
            self.assertEqual(hits_hdr, [])

    def test_new_abort_blocked_in_runtime_allowed_in_tests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "ggml/src/ggml-hexagon/ggml-hexagon.cpp",
                "tools/server/server-context.cpp",
                "Android-App/MobiInfer-Android/app/src/main/cpp/image_jni.cpp",
            ):
                hits = self._run_diff(root, rel, 'GGML_ABORT("boom");\n', 1, ['GGML_ABORT("boom");'])
                self.assertEqual([h.rule for h in hits], ["diff_no_new_abort"], rel)
                hits2 = self._run_diff(root, rel, 'std::abort();\n', 1, ['std::abort();'])
                self.assertEqual([h.rule for h in hits2], ["diff_no_new_abort"], rel)

            # Allowed inside tests/
            test_rel = "ggml/src/ggml-hexagon/tests/test-foo.cpp"
            self.assertEqual(
                self._run_diff(root, test_rel, 'GGML_ABORT("test");\n', 1, ['GGML_ABORT("test");']),
                [],
            )

    def test_io_uring_and_mallopt_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # io_uring blocked in Android-reachable path
            rel = "src/llama-moe-slot-io.cpp"
            hits = self._run_diff(root, rel, "io_uring_setup(8, &p);\n", 1, ["io_uring_setup(8, &p);"])
            self.assertEqual([h.rule for h in hits], ["diff_no_android_io_uring"])

            # Guarded with #if !defined(__ANDROID__) in shared src/ is allowed
            guarded_uring = "#if !defined(__ANDROID__)\nio_uring_setup(8, &p);\n#endif\n"
            self.assertEqual(
                self._run_diff(root, rel, guarded_uring, 2, ["io_uring_setup(8, &p);"]),
                [],
            )

            # Unguarded mallopt blocked
            hits_m = self._run_diff(root, rel, "mallopt(M_PURGE, 0);\n", 1, ["mallopt(M_PURGE, 0);"])
            self.assertEqual([h.rule for h in hits_m], ["diff_no_unguarded_mallopt"])

            # Guarded with __ANDROID_API__ >= 26 passes
            guarded_m = "#if defined(__ANDROID__) && __ANDROID_API__ >= 26\nmallopt(M_PURGE, 0);\n#endif\n"
            self.assertEqual(
                self._run_diff(root, rel, guarded_m, 2, ["mallopt(M_PURGE, 0);"]),
                [],
            )

            # Guarded with dlsym("mallopt") passes
            dlsym_m = 'auto fn = dlsym(RTLD_DEFAULT, "mallopt");\nmallopt(M_PURGE, 0);\n'
            self.assertEqual(
                self._run_diff(root, rel, dlsym_m, 2, ["mallopt(M_PURGE, 0);"]),
                [],
            )

            # Closed #endif block ABOVE must NOT bypass io_uring or mallopt guards (G9)
            closed_uring = "#if !defined(__ANDROID__)\nint x = 1;\n#endif\nio_uring_setup(8, &p);\n"
            hits_closed_u = self._run_diff(root, rel, closed_uring, 4, ["io_uring_setup(8, &p);"])
            self.assertEqual([h.rule for h in hits_closed_u], ["diff_no_android_io_uring"])

            closed_mallopt = (
                "#if defined(__ANDROID__) && __ANDROID_API__ >= 26\n"
                "int x = 1;\n"
                "#endif\n"
                "mallopt(M_PURGE, 0);\n"
            )
            hits_closed_m = self._run_diff(root, rel, closed_mallopt, 4, ["mallopt(M_PURGE, 0);"])
            self.assertEqual([h.rule for h in hits_closed_m], ["diff_no_unguarded_mallopt"])

            # #else branch of #ifdef __ANDROID__ IS non-Android -> allowed
            else_non_android = "#ifdef __ANDROID__\nint x = 1;\n#else\nio_uring_setup(8, &p);\n#endif\n"
            self.assertEqual(
                self._run_diff(root, rel, else_non_android, 4, ["io_uring_setup(8, &p);"]),
                [],
            )

            # #else branch of compound `#if defined(__ANDROID__) && defined(FOO)` is STILL Android-reachable -> blocked
            else_compound = "#if defined(__ANDROID__) && defined(FOO)\nint x = 1;\n#else\nio_uring_setup(8, &p);\n#endif\n"
            hits_comp = self._run_diff(root, rel, else_compound, 4, ["io_uring_setup(8, &p);"])
            self.assertEqual([h.rule for h in hits_comp], ["diff_no_android_io_uring"])

            # #else branch of API >= 26 is API < 26 -> blocked
            else_low_api = "#if __ANDROID_API__ >= 26\nint x = 1;\n#else\nmallopt(M_PURGE, 0);\n#endif\n"
            hits_low = self._run_diff(root, rel, else_low_api, 4, ["mallopt(M_PURGE, 0);"])
            self.assertEqual([h.rule for h in hits_low], ["diff_no_unguarded_mallopt"])

            # Top-level || disjunction must NOT bypass io_uring or mallopt guards (Nit 2)
            or_uring = "#if !defined(__ANDROID__) || defined(ENABLE_URING)\nio_uring_setup(8, &p);\n#endif\n"
            hits_or_u = self._run_diff(root, rel, or_uring, 2, ["io_uring_setup(8, &p);"])
            self.assertEqual([h.rule for h in hits_or_u], ["diff_no_android_io_uring"])

            or_mallopt = "#if __ANDROID_API__ >= 26 || defined(FORCE_MALLOPT)\nmallopt(M_PURGE, 0);\n#endif\n"
            hits_or_m = self._run_diff(root, rel, or_mallopt, 2, ["mallopt(M_PURGE, 0);"])
            self.assertEqual([h.rule for h in hits_or_m], ["diff_no_unguarded_mallopt"])

            # Safe portable disjunction where BOTH branches guard mallopt -> allowed
            safe_or_m = (
                "#if !defined(__ANDROID__) || (defined(__ANDROID__) && __ANDROID_API__ >= 26)\n"
                "mallopt(M_PURGE, 0);\n"
                "#endif\n"
            )
            self.assertEqual(
                self._run_diff(root, rel, safe_or_m, 2, ["mallopt(M_PURGE, 0);"]),
                [],
            )

    def test_tools_omni_diff_ratchets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "tools/omni/duplex-cpu-budget.cpp",
                "tools/omni/token2wav/t2w-stream-config.h",
            ):
                self.assertEqual(
                    [h.rule for h in self._run_diff(root, rel, 'setenv("OMNI_X", "1", 1);\n', 1, ['setenv("OMNI_X", "1", 1);'])],
                    ["diff_no_bare_setenv"],
                    rel,
                )
                self.assertEqual(
                    [h.rule for h in self._run_diff(root, rel, 'GGML_ABORT("omni boom");\n', 1, ['GGML_ABORT("omni boom");'])],
                    ["diff_no_new_abort"],
                    rel,
                )
                self.assertEqual(
                    [h.rule for h in self._run_diff(root, rel, "int v = std::atoi(s);\n", 1, ["int v = std::atoi(s);"])],
                    ["diff_no_new_atoi"],
                    rel,
                )
                self.assertEqual(
                    [h.rule for h in self._run_diff(root, rel, 'const char * v = std::getenv("OMNI_X");\n', 1, ['const char * v = std::getenv("OMNI_X");'])],
                    ["diff_no_raw_getenv"],
                    rel,
                )

            # Justified ci-allow-env comments remain allowed for setenv/getenv
            self.assertEqual(
                self._run_diff(
                    root,
                    "tools/omni/duplex-cpu-budget.cpp",
                    'const char * v = std::getenv("OMNI_X"); // ci-allow-env: config entry\n',
                    1,
                    ['const char * v = std::getenv("OMNI_X"); // ci-allow-env: config entry'],
                ),
                [],
            )

            # tools/omni/test/* and Python converters under tools/omni/convert/* are exempt
            for exempt_rel, code_line in (
                ("tools/omni/test/test-omni-o55.cpp", 'GGML_ABORT("test assert");\n'),
                ("tools/omni/test/test-omni-o55.cpp", "int v = std::atoi(s);\n"),
                ("tools/omni/test/test-omni-o55.cpp", 'setenv("OMNI_TEST", "1", 1);\n'),
                ("tools/omni/test/test-omni-o55.cpp", 'const char * v = std::getenv("OMNI_TEST");\n'),
                ("tools/omni/convert/convert_token2wav.py", 'v = os.getenv("OMNI_X")\n'),
            ):
                self.assertEqual(
                    self._run_diff(root, exempt_rel, code_line, 1, [code_line.rstrip("\n")]),
                    [],
                    f"{exempt_rel}: {code_line}",
                )

    def test_expanded_abort_atoi_getenv_and_sdcpp_patch_ratchets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Expanded abort coverage (tools/mtmd, tools/imagegen, ggml-vulkan, src, common/speculative*)
            for rel in (
                "tools/mtmd/clip.cpp",
                "tools/imagegen/imagegen.cpp",
                "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
                "src/llama-context.cpp",
                "src/llama-context-graph.cpp",
                "src/llama-context-output.cpp",
                "src/llama-context-state.cpp",
                "src/llama-context-moe.cpp",
                "src/llama-context-api.cpp",
                "common/speculative.cpp",
                "common/speculative-dflash.cpp",
                "common/speculative-dspine.cpp",
                "common/speculative-mtp.cpp",
                "common/speculative-internal.h",
            ):
                hits = self._run_diff(root, rel, 'GGML_ABORT("boom");\n', 1, ['GGML_ABORT("boom");'])
                self.assertEqual([h.rule for h in hits], ["diff_no_new_abort"], rel)

            # Expanded setenv coverage across split common/speculative* files
            for rel in (
                "common/speculative.cpp",
                "common/speculative-dflash.cpp",
                "common/speculative-dspine.cpp",
                "common/speculative-mtp.cpp",
                "common/speculative-internal.h",
            ):
                hits_setenv = self._run_diff(
                    root,
                    rel,
                    'setenv("LLAMA_SPEC_TEST", "1", 1);\n',
                    1,
                    ['setenv("LLAMA_SPEC_TEST", "1", 1);'],
                )
                self.assertEqual([h.rule for h in hits_setenv], ["diff_no_bare_setenv"], rel)

            # diff_no_new_atoi blocks newly added atoi/atol/atoll in runtime paths, allows tests
            hits_atoi = self._run_diff(
                root,
                "ggml/src/ggml-hexagon/ggml-hexagon-config.cpp",
                "int x = std::atoi(v);\n",
                1,
                ["int x = std::atoi(v);"],
            )
            self.assertEqual([h.rule for h in hits_atoi], ["diff_no_new_atoi"])
            self.assertEqual(
                self._run_diff(root, "tests/test-foo.cpp", "int x = std::atoi(v);\n", 1, ["int x = std::atoi(v);"]),
                [],
            )

            # diff_no_raw_getenv blocks outside the 8 authoritative config modules, allows inside them & ci-allow-env
            hits_env = self._run_diff(
                root,
                "src/models/dspine.cpp",
                'const char * v = std::getenv("LLAMA_NEW_KNOB");\n',
                1,
                ['const char * v = std::getenv("LLAMA_NEW_KNOB");'],
            )
            self.assertEqual([h.rule for h in hits_env], ["diff_no_raw_getenv"])
            self.assertEqual(
                self._run_diff(
                    root,
                    "src/llama-model-config.h",
                    'const char * v = std::getenv("LLAMA_NEW_KNOB");\n',
                    1,
                    ['const char * v = std::getenv("LLAMA_NEW_KNOB");'],
                ),
                [],
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    "src/models/dspine.cpp",
                    'const char * v = std::getenv("LLAMA_NEW_KNOB"); // ci-allow-env: probe\n',
                    1,
                    ['const char * v = std::getenv("LLAMA_NEW_KNOB"); // ci-allow-env: probe'],
                ),
                [],
            )

            # patches/sdcpp/*.patch ratchet catches newly added '+' lines inside C++ hunks, ignores context/removed/comments
            patch_rel = "patches/sdcpp/97-test.patch"
            patch_body = (
                "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon.cpp b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "--- a/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "+++ b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "@@ -10,2 +10,6 @@\n"
                ' GGML_ABORT("existing context");\n'
                '-std::atoi(old_v);\n'
                '+// GGML_ABORT("in comment");\n'
                '+GGML_ABORT("new abort");\n'
                '+setenv("K", "V", 1);\n'
                '+int n = std::atoi(s);\n'
            )
            hits_patch = self._run_diff(
                root,
                patch_rel,
                patch_body,
                5,
                [
                    ' GGML_ABORT("existing context");',
                    '-std::atoi(old_v);',
                    '+// GGML_ABORT("in comment");',
                    '+GGML_ABORT("new abort");',
                    '+setenv("K", "V", 1);',
                    '+int n = std::atoi(s);',
                ],
            )
            self.assertEqual(
                [h.rule for h in hits_patch],
                ["diff_no_new_abort", "diff_no_bare_setenv", "diff_no_new_atoi"],
            )

            # Commit-message prose before first `diff --git` in git format-patch must NOT false-positive (Nit 1)
            prose_patch_rel = "patches/sdcpp/98-prose.patch"
            prose_patch_body = (
                "From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001\n"
                "Subject: [PATCH] harden OOM path\n"
                "\n"
                "+Avoid abort() and atoi() on OOM\n"
                "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon.cpp b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "--- a/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "+++ b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "@@ -1,1 +1,2 @@\n"
                " int ok = 0;\n"
                "+int ok2 = 1;\n"
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    prose_patch_rel,
                    prose_patch_body,
                    4,
                    ["+Avoid abort() and atoi() on OOM"],
                ),
                [],
            )

    def test_kotlin_coro_catch_and_unmanaged_scope_ratchets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Broad catch without CancellationException handling inside suspend fun -> blocked
            kt_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Worker.kt"
            bad_kt = (
                "package com.mobiinfer.demo\n"
                "class Worker {\n"
                "    suspend fun runWork() {\n"
                "        try {\n"
                "            doSuspend()\n"
                "        } catch (e: Exception) {\n"
                "            log(e)\n"
                "        }\n"
                "    }\n"
                "}\n"
            )
            hits = self._run_diff(root, kt_rel, bad_kt, 6, ["        } catch (e: Exception) {"])
            self.assertEqual([h.rule for h in hits], ["diff_kotlin_coro_catch_cancellation"])

            # Rethrowing CancellationException inside catch -> allowed
            good_kt = bad_kt.replace(
                "            log(e)\n",
                "            if (e is CancellationException) throw e\n            log(e)\n",
            )
            self.assertEqual(
                self._run_diff(root, kt_rel, good_kt, 6, ["        } catch (e: Exception) {"]),
                [],
            )

            # Preceding catch (e: CancellationException) -> allowed
            good_kt2 = bad_kt.replace(
                "        } catch (e: Exception) {\n",
                "        } catch (e: CancellationException) {\n            throw e\n        } catch (e: Exception) {\n",
            )
            self.assertEqual(
                self._run_diff(root, kt_rel, good_kt2, 8, ["        } catch (e: Exception) {"]),
                [],
            )

            # Broad catch inside non-suspend sync fun -> allowed
            sync_kt = bad_kt.replace("suspend fun runWork()", "fun runWork()")
            self.assertEqual(
                self._run_diff(root, kt_rel, sync_kt, 6, ["        } catch (e: Exception) {"]),
                [],
            )

            # Broad catch inside expression-body suspend fun `= try { ... } catch (e: Exception)` -> blocked (B1.3)
            expr_try_kt = (
                "package com.mobiinfer.demo\n"
                "class Worker {\n"
                "    suspend fun runExpr() = try {\n"
                "        doSuspend()\n"
                "    } catch (e: Exception) {\n"
                "        log(e)\n"
                "    }\n"
                "}\n"
            )
            hits_expr_try = self._run_diff(root, kt_rel, expr_try_kt, 5, ["    } catch (e: Exception) {"])
            self.assertEqual([h.rule for h in hits_expr_try], ["diff_kotlin_coro_catch_cancellation"])

            # Non-coro ActivityResultLauncher.launch(perm) inside sync try/catch -> allowed (B1.1)
            launcher_kt = (
                "package com.mobiinfer.demo\n"
                "class Worker {\n"
                "    fun askPerm() {\n"
                "        try {\n"
                "            permLauncher.launch(\"perm\")\n"
                "        } catch (e: Exception) {\n"
                "            log(e)\n"
                "        }\n"
                "    }\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(root, kt_rel, launcher_kt, 6, ["        } catch (e: Exception) {"]),
                [],
            )

            # Same-line `try { scope.launch { work() } } catch (e: Exception)` (catch outside launch) -> allowed
            same_line_sync_catch = (
                "package com.mobiinfer.demo\n"
                "class Worker {\n"
                "    fun start() {\n"
                "        try { scope.launch { work() } } catch (e: Exception) { log(e) }\n"
                "    }\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    kt_rel,
                    same_line_sync_catch,
                    4,
                    ["        try { scope.launch { work() } } catch (e: Exception) { log(e) }"],
                ),
                [],
            )

            # 2. Unowned CoroutineScope(...) in Activity/Service -> blocked unless justified
            act_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MainActivity.kt"
            act_body = (
                "package com.mobiinfer.demo\n"
                "class MainActivity : AppCompatActivity() {\n"
                "    fun bad() { CoroutineScope(Dispatchers.IO).launch { work() } }\n"
                "}\n"
            )
            hits_act = self._run_diff(
                root, act_rel, act_body, 3, ["    fun bad() { CoroutineScope(Dispatchers.IO).launch { work() } }"]
            )
            self.assertEqual([h.rule for h in hits_act], ["diff_kotlin_unmanaged_coroutine_scope"])

            # Justified Service scope with // ci-allow-coroutine-scope -> allowed
            svc_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MyService.kt"
            svc_body = (
                "package com.mobiinfer.demo\n"
                "class MyService : Service() {\n"
                "    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob()) // ci-allow-coroutine-scope: cancelled in onDestroy\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    svc_rel,
                    svc_body,
                    3,
                    ["    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob()) // ci-allow-coroutine-scope: cancelled in onDestroy"],
                ),
                [],
            )

            # Non-Activity/Service helper class -> allowed
            self.assertEqual(
                self._run_diff(
                    root,
                    kt_rel,
                    "class Worker { val s = CoroutineScope(Dispatchers.IO) }\n",
                    1,
                    ["class Worker { val s = CoroutineScope(Dispatchers.IO) }"],
                ),
                [],
            )

    def test_synchronize_inside_process_ubatch_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            body = (
                "int llama_context::process_ubatch(const llama_ubatch & ubatch) {\n"
                "    this->synchronize();\n"
                "    return 0;\n"
                "}\n"
                "int llama_context::decode(llama_batch batch) {\n"
                "    this->synchronize();\n"
                "    return 0;\n"
                "}\n"
            )
            for rel in ("src/llama-context.cpp", "src/llama-context-graph.cpp"):
                hits_bad = self._run_diff(root, rel, body, 2, ["    this->synchronize();"])
                self.assertEqual([h.rule for h in hits_bad], ["diff_no_sync_in_process_ubatch"], rel)

                hits_ok = self._run_diff(root, rel, body, 6, ["    this->synchronize();"])
                self.assertEqual(hits_ok, [], rel)

            rel = "src/llama-context.cpp"

            # Deep inside a >650-line process_ubatch (>600 lines from header) must still be caught.
            long_body = (
                "int llama_context::process_ubatch(const llama_ubatch & ubatch) {\n"
                + ("    int x = 0;\n" * 650)
                + "    this->synchronize();\n"
                + "    return 0;\n"
                + "}\n"
            )
            hits_deep = self._run_diff(root, rel, long_body, 652, ["    this->synchronize();"])
            self.assertEqual([h.rule for h in hits_deep], ["diff_no_sync_in_process_ubatch"])

    def test_sched_reserve_checked_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "tools/mtmd/clip.cpp"

            # Unchecked AND no reset -> 2 violations
            hits_both = self._run_diff(
                root,
                rel,
                "    ggml_backend_sched_reserve(sched, gf);\n",
                1,
                ["    ggml_backend_sched_reserve(sched, gf);"],
            )
            self.assertEqual(
                {h.rule for h in hits_both},
                {"diff_checked_sched_reserve", "diff_sched_reserve_needs_reset"},
            )

            # Checked but missing reset -> 1 violation
            hits_no_reset = self._run_diff(
                root,
                rel,
                "    if (!ggml_backend_sched_reserve(sched, gf)) return false;\n",
                1,
                ["    if (!ggml_backend_sched_reserve(sched, gf)) return false;"],
            )
            self.assertEqual([h.rule for h in hits_no_reset], ["diff_sched_reserve_needs_reset"])

            # Reset + checked -> PASS
            good = (
                "    ggml_backend_sched_reset(sched);\n"
                "    if (!ggml_backend_sched_reserve(sched, gf)) return false;\n"
            )
            self.assertEqual(
                self._run_diff(root, rel, good, 2, ["    if (!ggml_backend_sched_reserve(sched, gf)) return false;"]),
                [],
            )

            # Reset + assigned -> PASS
            good2 = (
                "    ggml_backend_sched_reset(sched);\n"
                "    const bool ok = ggml_backend_sched_reserve(sched, gf);\n"
            )
            self.assertEqual(
                self._run_diff(root, rel, good2, 2, ["    const bool ok = ggml_backend_sched_reserve(sched, gf);"]),
                [],
            )

            # Pointer-deref assignment `*ok = ggml_backend_sched_reserve(...)` must NOT be dropped as a comment
            ptr_no_reset = "*ok = ggml_backend_sched_reserve(sched, gf);\n"
            hits_ptr = self._run_diff(root, rel, ptr_no_reset, 1, ["*ok = ggml_backend_sched_reserve(sched, gf);"])
            self.assertEqual([h.rule for h in hits_ptr], ["diff_sched_reserve_needs_reset"])

            ptr_with_reset = (
                "ggml_backend_sched_reset(sched);\n"
                "*ok = ggml_backend_sched_reserve(sched, gf);\n"
            )
            self.assertEqual(
                self._run_diff(root, rel, ptr_with_reset, 2, ["*ok = ggml_backend_sched_reserve(sched, gf);"]),
                [],
            )

            # ggml-backend.h and ggml-backend.cpp definitions/declarations are exempt
            for exempt_path in ("ggml/include/ggml-backend.h", "ggml/src/ggml-backend.cpp"):
                self.assertEqual(
                    self._run_diff(
                        root,
                        exempt_path,
                        "bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph);\n",
                        1,
                        ["bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph);"],
                    ),
                    [],
                )

    def test_multiline_block_comment_without_leading_star_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp"
            body = (
                "/* Multi-line prose comment without leading asterisks:\n"
                "   Previously called setenv(\"FOO\", \"1\", 1) and GGML_ABORT(\"old\").\n"
                "   Now uses ScopedEnvGuard instead.\n"
                "*/\n"
            )
            hits = self._run_diff(
                root,
                rel,
                body,
                2,
                ['   Previously called setenv("FOO", "1", 1) and GGML_ABORT("old").'],
            )
            self.assertEqual(hits, [])

    def test_diff_added_line_starting_with_plus_plus_space(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp"
            body = (
                "++ count;\n"
                'setenv("LEAK", "1", 1);\n'
            )
            _write(root, rel, body)
            diff = (
                f"diff --git a/{rel} b/{rel}\n"
                f"--- a/{rel}\n"
                f"+++ b/{rel}\n"
                "@@ -1,0 +1,2 @@\n"
                "+++ count;\n"
                '+setenv("LEAK", "1", 1);\n'
            )
            parsed = guards.parse_added_diff_lines(diff)
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0].path, rel)
            self.assertEqual(parsed[0].text, "++ count;")
            self.assertEqual(parsed[1].path, rel)
            hits = guards.run_diff_ratchet(root, parsed)
            self.assertEqual([h.rule for h in hits], ["diff_no_bare_setenv"])

    def test_quant_int32_nb_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "ggml/src/ggml-quants.c"
            for bad_line in (
                "    const int nb = k / qk;",
                "    const int nb = k / QK_K;",
                "    int nb = k / QK8_0;",
            ):
                hits = self._run_diff(root, rel, bad_line + "\n", 1, [bad_line])
                self.assertEqual([h.rule for h in hits], ["diff_no_int32_quant_nb"], bad_line)

            hits_ok = self._run_diff(
                root, rel, "    const int64_t nb = k / QK_K;\n", 1, ["    const int64_t nb = k / QK_K;"]
            )
            self.assertEqual(hits_ok, [])

    def test_sampling_defaults_parity_catches_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cpp_ok = """
            inline constexpr float    kSamplingTempDefault              = 0.6f;
            inline constexpr float    kSamplingTempMin                  = 0.0f;
            inline constexpr float    kSamplingTempMax                  = 1.5f;
            inline constexpr int32_t  kSamplingInteractiveTopK          = 40;
            inline constexpr float    kSamplingInteractiveTopP          = 0.95f;
            inline constexpr float    kSamplingInteractiveRepeatPenalty = 1.1f;
            inline constexpr uint32_t kSamplingGreedySeed               = 42u;
            inline EffectiveSamplingParams resolve_effective_sampling(float ui_temp, const RuntimeSamplingOverride & rt_override) {
                EffectiveSamplingParams out{};
                if (eff_temp <= 0.0f) {
                    out.temp = 0.0f;
                    out.top_k = 1;
                    out.top_p = 1.0f;
                    out.penalty_repeat = 1.0f;
                    out.seed = kSamplingGreedySeed;
                }
                return out;
            }
            """
            temp_ok = """
            object SamplingTemperature {
                const val DEFAULT = 0.6f
                const val MIN = 0.0f
                const val MAX = 1.5f
            }
            """
            bridge_ok = """
            internal class ServerFirstChatBridge {
                companion object {
                    internal const val SAMPLING_GREEDY_TOP_K = 1
                    internal const val SAMPLING_GREEDY_TOP_P = 1.0f
                    internal const val SAMPLING_GREEDY_REPEAT_PENALTY = 1.0f
                    internal const val SAMPLING_INTERACTIVE_TOP_K = 40
                    internal const val SAMPLING_INTERACTIVE_TOP_P = 0.95f
                    internal const val SAMPLING_INTERACTIVE_REPEAT_PENALTY = 1.1f
                    internal const val SAMPLING_DEFAULT_SEED = 42L
                }
            }
            """
            _write(root, "Android-App/MobiInfer-Android/app/src/main/cpp/moe_config.h", cpp_ok)
            _write(root, "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SamplingTemperature.kt", temp_ok)
            _write(root, "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ServerFirstChatBridge.kt", bridge_ok)
            self.assertEqual(guards.check_sampling_defaults_parity(root), [])

            # Drift interactive top_p in Kotlin -> caught immediately.
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ServerFirstChatBridge.kt",
                bridge_ok.replace("0.95f", "0.90f"),
            )
            hits = guards.check_sampling_defaults_parity(root)
            self.assertEqual([h.rule for h in hits], ["sampling_defaults_parity"])
            self.assertIn("interactive_top_p", hits[0].message)

            # Restore Kotlin, drift C++ default temperature -> caught immediately.
            _write(root, "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ServerFirstChatBridge.kt", bridge_ok)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/moe_config.h",
                cpp_ok.replace("0.6f", "0.7f"),
            )
            hits_temp = guards.check_sampling_defaults_parity(root)
            self.assertEqual([h.rule for h in hits_temp], ["sampling_defaults_parity"])
            self.assertIn("temp_default", hits_temp[0].message)

    def test_workflow_yaml_integrity_g1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            # Clean workflow (including defaults.run mapping) passes
            _write(
                root,
                ".github/workflows/good.yml",
                """name: Good
jobs:
  build:
    defaults:
      run:
        working-directory: Android-App/MobiInfer-Android
    steps:
      - name: Build and verify
        run: |
          set -euo pipefail
          echo ok
          python3 -c 'print(1)'
      - name: Show ccache
        if: always()
        run: command -v ccache >/dev/null && ccache -s || true
""",
            )
            self.assertEqual(guards.check_workflow_yaml_integrity(root), [])

            # Missing `|` folds the next command onto `|| true` -> caught immediately
            _write(
                root,
                ".github/workflows/bad.yml",
                """name: Bad
jobs:
  build:
    steps:
      - name: Show ccache
        if: always()
        run: command -v ccache >/dev/null && ccache -s || true
          python3 -c 'import ctypes, sys; ctypes.CDLL(sys.argv[1])' build/lib.so
""",
            )
            hits = guards.check_workflow_yaml_integrity(root)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].rule, "workflow_yaml_integrity")
            self.assertIn("bad.yml:7", hits[0].location)

            # Inline `|| true <cmd>` inside block scalar is also caught
            _write(
                root,
                ".github/workflows/bad.yml",
                """name: BadInline
jobs:
  build:
    steps:
      - name: Swallowed
        run: |
          ccache -s || true python3 check.py
""",
            )
            hits_inline = guards.check_workflow_yaml_integrity(root)
            self.assertEqual(len(hits_inline), 1)
            self.assertEqual(hits_inline[0].rule, "workflow_yaml_integrity")

    def test_gradle_v86_inputs_and_kleidiai_g10(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            # Broken v86 task: writes to src/main/jniLibs, missing source inputs & KLEIDIAI_SRC
            _write(
                root,
                "Android-App/MobiInfer-Android/app/build.gradle.kts",
                """
android { packaging { jniLibs { useLegacyPackaging = true } } }
tasks.register("buildGgmlCpu_v86") {
    val destSo = file("src/main/jniLibs/arm64-v8a/libggml-cpu-v86.so")
    inputs.property("flexiblePageSizes", true)
    outputs.file(destSo)
    doLast { runCmd("cmake") }
}
""",
            )
            hits = guards.check_gradle_v86_inputs_and_kleidiai(root)
            self.assertEqual(len(hits), 3)
            self.assertTrue(all(h.rule == "gradle_v86_task_hygiene" for h in hits))

            # Clean v86 task passes
            _write(
                root,
                "Android-App/MobiInfer-Android/app/build.gradle.kts",
                """
android { packaging { jniLibs { useLegacyPackaging = true } } }
tasks.register("buildGgmlCpu_v86") {
    val destSo = layout.buildDirectory.file("generated-v86-jniLibs/arm64-v8a/libggml-cpu-v86.so").get().asFile
    inputs.files(fileTree(file("../../../ggml")))
    outputs.file(destSo)
    doLast {
        System.getenv("KLEIDIAI_SRC")?.let { v86Args += "-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD=$it" }
    }
}
""",
            )
            self.assertEqual(guards.check_gradle_v86_inputs_and_kleidiai(root), [])

    def test_no_raw_newstringutf_and_array_elements_repo_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp",
                """// Previously used env->NewStringUTF() and GetByteArrayElements()
const char * note = "NewStringUTF(ok)";
jstring ok = jni_utf8::new_jstring(env, "hi");
jstring bad = env->NewStringUTF("boom");
jbyte * raw = env->GetByteArrayElements(arr, nullptr);
""",
            )
            # jni_guard.h itself is allowed to call GetByteArrayElements
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/jni_guard.h",
                "jbyte * p = env_->GetByteArrayElements(arr_, nullptr);\n",
            )
            # tests/ are exempt
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/cpp/tests/test-foo.cpp",
                "env->NewStringUTF(\"test\");\n",
            )
            hits = guards.check_no_raw_newstringutf(root)
            self.assertEqual(
                {(h.rule, h.location) for h in hits},
                {
                    ("no_raw_newstringutf", "Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:4"),
                    ("no_raw_jni_array_elements", "Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:5"),
                },
            )

    def test_diff_g3_raw_newstringutf_and_unpaired_attach(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "Android-App/MobiInfer-Android/app/src/main/cpp/sample_jni.cpp"
            hits_utf = self._run_diff(
                root, rel, 'jstring s = env->NewStringUTF("x");\n', 1, ['jstring s = env->NewStringUTF("x");']
            )
            self.assertEqual([h.rule for h in hits_utf], ["diff_no_raw_newstringutf"])

            hits_arr = self._run_diff(
                root, rel, "jint * p = env->GetIntArrayElements(a, nullptr);\n", 1,
                ["jint * p = env->GetIntArrayElements(a, nullptr);"],
            )
            self.assertEqual([h.rule for h in hits_arr], ["diff_no_raw_jni_array_elements"])

            hits_att = self._run_diff(
                root, rel, "vm->AttachCurrentThread(&env, nullptr);\n", 1,
                ["vm->AttachCurrentThread(&env, nullptr);"],
            )
            self.assertEqual([h.rule for h in hits_att], ["diff_jni_attach_without_detach"])

            paired = "vm->AttachCurrentThread(&env, nullptr);\nvm->DetachCurrentThread();\n"
            self.assertEqual(
                self._run_diff(root, rel, paired, 1, ["vm->AttachCurrentThread(&env, nullptr);"]),
                [],
            )

    def test_diff_g5_c_abi_exception_containment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. JNIEXPORT with throwing std::string and NO catch(...) -> flagged
            jni_rel = "Android-App/MobiInfer-Android/app/src/main/cpp/foo_jni.cpp"
            bad_jni = (
                "extern \"C\"\n"
                "JNIEXPORT jint JNICALL\n"
                "Java_com_mobiinfer_demo_Foo_bar(JNIEnv * env, jobject) {\n"
                "    std::string s = \"hello\";\n"
                "    return (jint) s.size();\n"
                "}\n"
            )
            hits = self._run_diff(root, jni_rel, bad_jni, 4, ['    std::string s = "hello";'])
            self.assertEqual([h.rule for h in hits], ["diff_c_abi_exception_containment"])

            # 2. JNIEXPORT with only catch (const std::exception &) (missing catch (...)) -> flagged
            partial_jni = (
                "JNIEXPORT jint JNICALL\n"
                "Java_com_mobiinfer_demo_Foo_partial(JNIEnv * env, jobject) {\n"
                "    try {\n"
                "        std::string s = \"hello\";\n"
                "        return (jint) s.size();\n"
                "    } catch (const std::exception &) {\n"
                "        return -1;\n"
                "    }\n"
                "}\n"
            )
            hits_partial = self._run_diff(root, jni_rel, partial_jni, 4, ['        std::string s = "hello";'])
            self.assertEqual([h.rule for h in hits_partial], ["diff_c_abi_exception_containment"])

            # 3. JNIEXPORT wrapped with jni_catch_all -> PASS
            good_jni_wrap = (
                "JNIEXPORT jint JNICALL\n"
                "Java_com_mobiinfer_demo_Foo_good(JNIEnv * env, jobject) {\n"
                "    return jni_guard::jni_catch_all(\n"
                "        [&]() -> jint {\n"
                "            std::string s = \"hello\";\n"
                "            return (jint) s.size();\n"
                "        }, 0, [](const char *) {});\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(root, jni_rel, good_jni_wrap, 5, ['            std::string s = "hello";']),
                [],
            )

            # 4. JNIEXPORT with top-level try { ... } catch (...) -> PASS
            good_jni_try = (
                "JNIEXPORT jint JNICALL\n"
                "Java_com_mobiinfer_demo_Foo_try(JNIEnv * env, jobject) {\n"
                "    try {\n"
                "        std::string s = \"hello\";\n"
                "        return (jint) s.size();\n"
                "    } catch (...) {\n"
                "        return -1;\n"
                "    }\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(root, jni_rel, good_jni_try, 4, ['        std::string s = "hello";']),
                [],
            )

            # 5. IMAGEGEN_API with `new` and no catch -> flagged; wrapped with c_abi_catch_all -> PASS
            ig_rel = "tools/imagegen/imagegen.cpp"
            bad_ig = (
                "IMAGEGEN_API struct imagegen_ctx * imagegen_init(const struct imagegen_params * p) {\n"
                "    auto * ctx = new imagegen_ctx();\n"
                "    return ctx;\n"
                "}\n"
            )
            hits_ig = self._run_diff(root, ig_rel, bad_ig, 2, ["    auto * ctx = new imagegen_ctx();"])
            self.assertEqual([h.rule for h in hits_ig], ["diff_c_abi_exception_containment"])

            good_ig = (
                "IMAGEGEN_API struct imagegen_ctx * imagegen_init(const struct imagegen_params * p) {\n"
                "    return c_abi_guard::c_abi_catch_all(\n"
                "        [&]() { return new imagegen_ctx(); },\n"
                "        nullptr, [](const char *) {});\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(root, ig_rel, good_ig, 3, ["        [&]() { return new imagegen_ctx(); },"]),
                [],
            )

            # 6. Pure non-throwing JNIEXPORT (returns scalar atomic) -> PASS without catch
            trivial_jni = (
                "JNIEXPORT jint JNICALL\n"
                "Java_com_mobiinfer_demo_Foo_trivial(JNIEnv *, jobject) {\n"
                "    return 42;\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(root, jni_rel, trivial_jni, 3, ["    return 42;"]),
                [],
            )

    def test_diff_g5_hexagon_split_tu_vtable_and_cpp_member_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Split Hexagon TUs enforce G5 on C-ABI vtable functions (including host_buffer & free).
            bad_cases = (
                (
                    "ggml/src/ggml-hexagon/ggml-hexagon-buffer.cpp",
                    "static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(\n"
                    "    ggml_backend_buffer_type_t buft, size_t size) {\n"
                    "    std::vector<int> scratch(4);\n"
                    "    return nullptr;\n"
                    "}\n",
                    3,
                    "    std::vector<int> scratch(4);",
                ),
                (
                    "ggml/src/ggml-hexagon/ggml-hexagon-buffer.cpp",
                    "static ggml_backend_buffer_t ggml_backend_hexagon_host_buffer_type_alloc_buffer(\n"
                    "    ggml_backend_buffer_type_t buft, size_t size) {\n"
                    "    auto * p = new int(1);\n"
                    "    return nullptr;\n"
                    "}\n",
                    3,
                    "    auto * p = new int(1);",
                ),
                (
                    "ggml/src/ggml-hexagon/ggml-hexagon-graph.cpp",
                    "ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {\n"
                    "    std::string tag = \"graph\";\n"
                    "    return GGML_STATUS_SUCCESS;\n"
                    "}\n",
                    2,
                    '    std::string tag = "graph";',
                ),
                (
                    "ggml/src/ggml-hexagon/ggml-hexagon-procs.cpp",
                    "void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name) {\n"
                    "    std::string key(name);\n"
                    "    return nullptr;\n"
                    "}\n",
                    2,
                    "    std::string key(name);",
                ),
                (
                    "ggml/src/ggml-hexagon/ggml-hexagon.cpp",
                    "static void ggml_backend_hexagon_free(ggml_backend_t backend) {\n"
                    "    std::string msg = \"free\";\n"
                    "}\n",
                    2,
                    '    std::string msg = "free";',
                ),
            )
            for rel, body, line_no, added_line in bad_cases:
                with self.subTest(rel=rel, line=added_line):
                    hits = self._run_diff(root, rel, body, line_no, [added_line])
                    self.assertEqual([h.rule for h in hits], ["diff_c_abi_exception_containment"])

            # 2. Properly contained vtable callbacks in split TUs pass cleanly.
            good_graph = (
                "ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {\n"
                "    try {\n"
                "        std::string tag = \"graph\";\n"
                "        return GGML_STATUS_SUCCESS;\n"
                "    } catch (...) {\n"
                "        return GGML_STATUS_FAILED;\n"
                "    }\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    "ggml/src/ggml-hexagon/ggml-hexagon-graph.cpp",
                    good_graph,
                    3,
                    ['        std::string tag = "graph";'],
                ),
                [],
            )

            # 3. C++ member ctors/dtors/methods and inline struct ctors must NOT be falsely flagged.
            cpp_members = (
                "struct ggml_backend_hexagon_buffer_type_context {\n"
                "    ggml_backend_hexagon_buffer_type_context(const std::string & name) {\n"
                "        std::string copy = name;\n"
                "    }\n"
                "    explicit ggml_backend_hexagon_buffer_type_context(int dev_id) {\n"
                "        std::string tag = std::to_string(dev_id);\n"
                "    }\n"
                "    inline ggml_backend_hexagon_buffer_type_context(int dev_id, bool host) {\n"
                "        std::vector<int> flags(2);\n"
                "    }\n"
                "    constexpr ggml_backend_hexagon_buffer_type_context(size_t n) {\n"
                "        std::vector<int> scratch(n);\n"
                "    }\n"
                "    explicit inline ggml_backend_hexagon_buffer_type_context(const char * label) {\n"
                "        std::string s(label);\n"
                "    }\n"
                "    virtual ~ggml_backend_hexagon_buffer_type_context() {\n"
                "        std::string cleanup = \"ok\";\n"
                "    }\n"
                "};\n"
                "ggml_backend_hexagon_device_context::ggml_backend_hexagon_device_context(int dev_id) {\n"
                "    buffer_type.context = new ggml_backend_hexagon_buffer_type_context(\"htp\");\n"
                "}\n"
                "ggml_backend_hexagon_device_context::~ggml_backend_hexagon_device_context() {\n"
                "    std::string done = \"dtor\";\n"
                "}\n"
                "void ggml_backend_hexagon_device_context::ggml_backend_hexagon_buffer_helper() {\n"
                "    std::vector<int> scratch(2);\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    "ggml/src/ggml-hexagon/ggml-hexagon-buffer.cpp",
                    cpp_members,
                    1,
                    cpp_members.splitlines(),
                ),
                [],
            )

            # 4. Split imagegen TU export check works and ignores C++ scoped member definitions.
            bad_ig_split = (
                "int imagegen_generate(struct imagegen_ctx * ctx) {\n"
                "    std::vector<int> buf(4);\n"
                "    return 0;\n"
                "}\n"
            )
            hits_ig = self._run_diff(
                root,
                "tools/imagegen/imagegen-runtime.cpp",
                bad_ig_split,
                2,
                ["    std::vector<int> buf(4);"],
            )
            self.assertEqual([h.rule for h in hits_ig], ["diff_c_abi_exception_containment"])

            cpp_ig_member = (
                "int ImageGenRunner::imagegen_generate(struct imagegen_ctx * ctx) {\n"
                "    std::vector<int> buf(4);\n"
                "    return 0;\n"
                "}\n"
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    "tools/imagegen/imagegen-runtime.cpp",
                    cpp_ig_member,
                    2,
                    ["    std::vector<int> buf(4);"],
                ),
                [],
            )

    def test_split_tu_diff_ratchet_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Verify split TUs across all modularized subsystems retain abort/setenv/getenv/G10 coverage.
            for rel in (
                "src/llama-kv-cache-seq.cpp",
                "src/llama-moe-slot-decode.cpp",
                "tools/server/server-context-slot.cpp",
                "tools/server/server-route-registry.cpp",
                "ggml/src/ggml-hexagon/htp-fusion-moe.cpp",
                "ggml/src/ggml-hexagon/htp-kparams-attn.cpp",
                "Android-App/MobiInfer-Android/app/src/main/cpp/jni_dense_chat.cpp",
                "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime_session.cpp",
            ):
                with self.subTest(rel=rel):
                    hits_abort = self._run_diff(root, rel, 'GGML_ABORT("boom");\n', 1, ['GGML_ABORT("boom");'])
                    self.assertEqual([h.rule for h in hits_abort], ["diff_no_new_abort"])
                    hits_env = self._run_diff(
                        root,
                        rel,
                        'const char * v = std::getenv("MOBI_TEST");\n',
                        1,
                        ['const char * v = std::getenv("MOBI_TEST");'],
                    )
                    self.assertEqual([h.rule for h in hits_env], ["diff_no_raw_getenv"])

            # Split common/arg-*.cpp retains atoi & getenv coverage.
            hits_arg = self._run_diff(
                root,
                "common/arg-model.cpp",
                'int x = std::atoi(std::getenv("K"));\n',
                1,
                ['int x = std::atoi(std::getenv("K"));'],
            )
            self.assertEqual({h.rule for h in hits_arg}, {"diff_no_new_atoi", "diff_no_raw_getenv"})

    def test_diff_no_duplicate_ram_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Newly added hardcoded thresholds in Kotlin, C++, and sdcpp patches are blocked.
            kt_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/NewPolicy.kt"
            kt_bad = (
                "package com.mobiinfer.demo\n"
                "fun highRam(totalRamGb: Int, ramBytes: Long): Boolean =\n"
                "    totalRamGb >= 16 || ramBytes >= 16L * 1024 * 1024 * 1024\n"
            )
            hits_kt = self._run_diff(root, kt_rel, kt_bad, 3, [kt_bad.splitlines()[2]])
            self.assertEqual([h.rule for h in hits_kt], ["diff_no_duplicate_ram_thresholds"])

            cpp_rel = "Android-App/MobiInfer-Android/app/src/main/cpp/new_policy.cpp"
            cpp_bad = "bool ok(int ram_gb) { return ram_gb >= 12; }\n"
            hits_cpp = self._run_diff(root, cpp_rel, cpp_bad, 1, [cpp_bad.strip()])
            self.assertEqual([h.rule for h in hits_cpp], ["diff_no_duplicate_ram_thresholds"])

            patch_rel = "patches/sdcpp/99-ram.patch"
            patch_body = (
                "diff --git a/src/x.cpp b/src/x.cpp\n"
                "--- a/src/x.cpp\n"
                "+++ b/src/x.cpp\n"
                "@@ -1 +1 @@\n"
                "+if (phys_ram_bytes >= 14000000000LL) return 1;\n"
            )
            hits_patch = self._run_diff(root, patch_rel, patch_body, 5, ["+if (phys_ram_bytes >= 14000000000LL) return 1;"])
            self.assertEqual([h.rule for h in hits_patch], ["diff_no_duplicate_ram_thresholds"])

            # 2. Legitimate RamTier usage, SSOT files, tests, and ci-allow-ram-threshold pass cleanly.
            kt_good = (
                "package com.mobiinfer.demo\n"
                "fun highRam(ramBytes: Long): Boolean = RamTier.fromBytes(ramBytes) >= RamTier.RAM_16G\n"
            )
            self.assertEqual(self._run_diff(root, kt_rel, kt_good, 2, [kt_good.splitlines()[1]]), [])
            self.assertEqual(
                self._run_diff(
                    root,
                    guards.RAM_TIER_KT_SSOT,
                    "private const val SIXTEEN_GB = 14_000_000_000L\n",
                    1,
                    ["private const val SIXTEEN_GB = 14_000_000_000L"],
                ),
                [],
            )
            self.assertEqual(
                self._run_diff(
                    root,
                    kt_rel,
                    "fun legacy(totalRamGb: Int) = totalRamGb >= 16 // ci-allow-ram-threshold\n",
                    1,
                    ["fun legacy(totalRamGb: Int) = totalRamGb >= 16 // ci-allow-ram-threshold"],
                ),
                [],
            )

    def test_diff_no_new_model_id_prefix_branching_and_base_ref(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Kotlin added lines: catch prefix/substring branching, allow set membership, GGUF arch, comments & allowlist.
            kt_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/NewRouter.kt"
            kt_bad = (
                "package com.mobiinfer.demo\n"
                "fun route(modelId: String, model: Model, slug: String): Boolean {\n"
                "    if (modelId.startsWith(\"qwen4-\")) return true\n"
                "    if (model.id.lowercase().contains(\"moss\")) return true\n"
                "    if (slug.contains(\"minicpm\", ignoreCase = true)) return true\n"
                "    return modelId == \"krea-2\"\n"
                "}\n"
            )
            hits_kt = self._run_diff(root, kt_rel, kt_bad, 3, kt_bad.splitlines()[2:6])
            self.assertTrue(all(h.rule == "diff_no_new_model_id_prefix_branching" for h in hits_kt))
            self.assertEqual(len(hits_kt), 4)

            kt_good = (
                "package com.mobiinfer.demo\n"
                "/*\n"
                " * Previously: modelId.startsWith(\"qwen4-\")\n"
                " */\n"
                "fun clean(modelId: String, arch: String, stopSet: Set<String>): Boolean {\n"
                "    if (stopSet.contains(modelId)) return false\n"
                "    if (arch.startsWith(\"qwen35\")) return true\n"
                "    return modelId.startsWith(\"legacy-\") // ci-allow-model-id: migration\n"
                "}\n"
            )
            self.assertEqual(self._run_diff(root, kt_rel, kt_good, 3, kt_good.splitlines()[2:8]), [])

            # 2. C++ added lines: catch strncmp/strstr/std::string_view on model_id, allow GGUF architecture comparison.
            cpp_rel = "Android-App/MobiInfer-Android/app/src/main/cpp/new_router.cpp"
            cpp_bad = (
                "#include <cstring>\n"
                "#include <string_view>\n"
                "bool bad(const char * model_id, const char * id) {\n"
                "    if (std::strncmp(model_id, \"qwen\", 4) == 0) return true;\n"
                "    if (std::string_view(model_id).rfind(\"moss\", 0) == 0) return true;\n"
                "    return std::strstr(id, \"krea\") != nullptr;\n"
                "}\n"
            )
            hits_cpp = self._run_diff(root, cpp_rel, cpp_bad, 4, cpp_bad.splitlines()[3:6])
            self.assertTrue(all(h.rule == "diff_no_new_model_id_prefix_branching" for h in hits_cpp))
            self.assertEqual(len(hits_cpp), 3)

            cpp_good = (
                "#include <cstring>\n"
                "bool ok(const char * architecture) {\n"
                "    return std::strcmp(architecture, \"qwen3vl\") == 0;\n"
                "}\n"
            )
            self.assertEqual(self._run_diff(root, cpp_rel, cpp_good, 3, [cpp_good.splitlines()[2]]), [])

            # 3. End-to-end git base_ref verification: untouched legacy line passes; newly added branch fails.
            git_root = root / "git_repo"
            _make_clean_repo(git_root)
            legacy_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt"
            _write(
                git_root,
                legacy_rel,
                "package com.mobiinfer.demo\nclass ModelInfo(val id: String) {\n"
                "    val isLegacy = id.startsWith(\"qwen4-35b-a3b\")\n"
                "}\n",
            )
            git_env = ["git", "-C", str(git_root), "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
            subprocess.run(git_env + ["init"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(git_env + ["add", "."], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(git_env + ["commit", "-m", "base"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Base commit with existing legacy ModelInfo.kt produces 0 violations.
            self.assertEqual(guards.check_no_new_model_id_prefix_branching(git_root, "HEAD"), [])

            # Adding a new model-ID prefix branch in a second commit is caught against HEAD~1.
            _write(
                git_root,
                legacy_rel,
                "package com.mobiinfer.demo\nclass ModelInfo(val id: String) {\n"
                "    val isLegacy = id.startsWith(\"qwen4-35b-a3b\")\n"
                "    val isNewKrea = id.startsWith(\"krea-\")\n"
                "}\n",
            )
            subprocess.run(git_env + ["add", legacy_rel], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(git_env + ["commit", "-m", "add krea branch"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            base_hits = guards.check_no_new_model_id_prefix_branching(git_root, "HEAD~1")
            self.assertEqual([h.rule for h in base_hits], ["diff_no_new_model_id_prefix_branching"])
            self.assertEqual(base_hits[0].location, f"{legacy_rel}:4")

    def test_sdcpp_patch_lock_integrity_g2_v2_and_overlay_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            # Replace v1 fixture with a valid v2 layered fixture.
            pdir = root / "patches/sdcpp"
            shutil.rmtree(pdir)
            pdir.mkdir(parents=True)
            series_toml = (
                "schema_version = 2\n\n"
                "[[layers]]\n"
                'id = "upstream-fixes"\n'
                'path = "upstream-fixes"\n'
                'mode = "explicit"\n\n'
                "[[layers]]\n"
                'id = "htp-core"\n'
                'path = "htp-core"\n'
                'mode = "explicit"\n\n'
                "[[layers]]\n"
                'id = "sdcpp-pipeline"\n'
                'path = "sdcpp-pipeline"\n'
                'mode = "explicit"\n\n'
                "[models]\n"
                'root = "models"\n'
                'discovery = "lexicographic_disjoint"\n'
            )
            _write(root, "patches/sdcpp/series.toml", series_toml)
            root_lock = {
                "prepare_version": 2,
                "sd_commit": "a" * 40,
                "ggml_commit": "b" * 40,
                "base_tree": "c" * 40,
                "series_toml_file": "series.toml",
                "series_toml_sha256": hashlib.sha256(series_toml.encode()).hexdigest(),
                "source_tree_mode": "derived",
                "features": {},
            }
            _write(root, "patches/sdcpp/source.lock", json.dumps(root_lock, indent=2) + "\n")

            def write_layer(lid: str, rel_dir: str, prefixes: list[str], patches: dict[str, str], overlays: dict[str, str]) -> None:
                lt = f'layer_id = "{lid}"\nowned_prefixes = {json.dumps(prefixes)}\n'
                ser = "".join(f"{name}\n" for name in patches)
                _write(root, f"patches/sdcpp/{rel_dir}/layer.toml", lt)
                _write(root, f"patches/sdcpp/{rel_dir}/series", ser)
                p_list = []
                for name, body in patches.items():
                    _write(root, f"patches/sdcpp/{rel_dir}/{name}", body)
                    p_list.append({"name": name, "sha256": hashlib.sha256(body.encode()).hexdigest()})
                o_list = []
                for rel_ov in sorted(overlays):
                    body = overlays[rel_ov]
                    _write(root, f"patches/sdcpp/{rel_dir}/overlays/{rel_ov}", body)
                    o_list.append({"path": rel_ov, "mode": "100644", "sha256": hashlib.sha256(body.encode()).hexdigest()})
                ll = {
                    "lock_version": 2,
                    "layer_id": lid,
                    "layer_toml_sha256": hashlib.sha256(lt.encode()).hexdigest(),
                    "series_sha256": hashlib.sha256(ser.encode()).hexdigest(),
                    "patches": p_list,
                    "overlays": o_list,
                }
                _write(root, f"patches/sdcpp/{rel_dir}/lock.json", json.dumps(ll, indent=2) + "\n")

            abi = "#pragma once\n"
            _write(root, "src/moe/sd_moe_abi.h", abi)
            write_layer("upstream-fixes", "upstream-fixes", ["src/core/"], {}, {})
            write_layer("htp-core", "htp-core", ["ggml/src/ggml-hexagon/"], {}, {})
            write_layer(
                "sdcpp-pipeline",
                "sdcpp-pipeline",
                ["include/", "src/pipeline/"],
                {},
                {"include/sd_moe_provider.h": abi},
            )
            write_layer("models/moss", "models/moss", ["src/model/diffusion/moss_"], {}, {})
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {}, {})

            self.assertEqual(guards.check_sdcpp_patch_lock_integrity(root), [])

            # 1. Tampered overlay SHA-256 fails G2.
            _write(root, "patches/sdcpp/sdcpp-pipeline/overlays/include/sd_moe_provider.h", "#pragma once\n// drift\n")
            hits_drift = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("overlay sha256 mismatch" in h.message for h in hits_drift))
            self.assertTrue(any("byte-for-byte" in h.message for h in hits_drift))
            _write(root, "patches/sdcpp/sdcpp-pipeline/overlays/include/sd_moe_provider.h", abi)

            # 2. Numeric-prefix patch name fails G2.
            bad_patch = (
                "diff --git a/src/model/diffusion/krea2.hpp b/src/model/diffusion/krea2.hpp\n"
                "--- a/src/model/diffusion/krea2.hpp\n"
                "+++ b/src/model/diffusion/krea2.hpp\n"
                "@@ -1 +1 @@\n-a\n+b\n"
            )
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {"001-krea.patch": bad_patch}, {})
            hits_num = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("invalid v2 patch name" in h.message for h in hits_num))
            (root / "patches/sdcpp/models/krea2/001-krea.patch").unlink()
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {}, {})

            # 3. Cross-model overlap fails G2.
            write_layer("models/moss", "models/moss", ["src/model/diffusion/moss_"], {}, {"src/model/diffusion/moss_shared.hpp": "#pragma once\n"})
            write_layer(
                "models/krea2",
                "models/krea2",
                ["src/model/diffusion/krea2", "src/model/diffusion/moss_"],
                {},
                {"src/model/diffusion/moss_shared.hpp": "#pragma once\n"},
            )
            hits_ov = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("cross-model overlap" in h.message for h in hits_ov))
            shutil.rmtree(root / "patches/sdcpp/models/krea2/overlays")
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {}, {})

            # 4. RAM threshold and Hexagon arch clamp repo invariants scan patches/sdcpp/models/**/overlays/** and htp-core/overlays/**.
            ram_ov = (
                "#pragma once\n"
                "int pick(uint64_t total_ram_bytes) {\n"
                "    if (total_ram_bytes <= 11000000000ULL) return 1;\n"
                "    return 2;\n"
                "}\n"
            )
            _write(root, "patches/sdcpp/models/moss/overlays/src/model/diffusion/moss_ram.hpp", ram_ov)
            ram_hits = guards.check_no_duplicate_ram_thresholds(root)
            self.assertTrue(
                any("patches/sdcpp/models/moss/overlays/src/model/diffusion/moss_ram.hpp:3" == h.location for h in ram_hits),
                f"expected RAM threshold hit in models/moss overlay, got {ram_hits}",
            )

            clamp_ov = (
                "#pragma once\n"
                "int clamp_arch(int raw_arch) {\n"
                "    if (raw_arch < 73) return 73;\n"
                "    return raw_arch;\n"
                "}\n"
            )
            _write(root, "patches/sdcpp/htp-core/overlays/ggml/src/ggml-hexagon/clamp.h", clamp_ov)
            clamp_hits = guards.check_no_hexagon_arch_upward_clamp(root)
            self.assertTrue(
                any("patches/sdcpp/htp-core/overlays/ggml/src/ggml-hexagon/clamp.h:3" == h.location for h in clamp_hits),
                f"expected arch clamp hit in htp-core overlay, got {clamp_hits}",
            )

    def test_sdcpp_overlay_diff_ratchets_and_lossless_relocation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ov_rel = "patches/sdcpp/sdcpp-pipeline/overlays/src/core/bad_overlay.cpp"
            ov_code = (
                "#include <cstdlib>\n"
                "void bad(const char * s, uint64_t total_ram_bytes) {\n"
                "    GGML_ABORT(\"boom\");\n"
                "    setenv(\"FOO\", \"1\", 1);\n"
                "    int n = std::atoi(s);\n"
                "    io_uring_setup(1, nullptr);\n"
                "    mallopt(1, 0);\n"
                "    if (total_ram_bytes <= 11000000000ULL) return;\n"
                "}\n"
            )
            hits = self._run_diff(root, ov_rel, ov_code, 3, ov_code.splitlines()[2:8])
            rules = {h.rule for h in hits}
            self.assertEqual(
                rules,
                {
                    "diff_no_new_abort",
                    "diff_no_bare_setenv",
                    "diff_no_new_atoi",
                    "diff_no_android_io_uring",
                    "diff_no_unguarded_mallopt",
                    "diff_no_duplicate_ram_thresholds",
                },
            )

            # Lossless relocation from deleted legacy patch -> overlay for the SAME inner_target passes.
            reloc_ov = "patches/sdcpp/sdcpp-pipeline/overlays/src/core/reloc.cpp"
            reloc_line = "    int v = std::atoi(env);"
            _write(root, reloc_ov, "void f(const char * env) {\n" + reloc_line + "\n}\n")
            reloc_diff = (
                "diff --git a/patches/sdcpp/98-old.patch b/patches/sdcpp/98-old.patch\n"
                "deleted file mode 100644\n"
                "--- a/patches/sdcpp/98-old.patch\n"
                "+++ /dev/null\n"
                "@@ -1,6 +0,0 @@\n"
                "-diff --git a/src/core/reloc.cpp b/src/core/reloc.cpp\n"
                "---- /dev/null\n"
                "-+++ b/src/core/reloc.cpp\n"
                "-@@ -0,0 +1,2 @@\n"
                "-+void f(const char * env) {\n"
                f"-+{reloc_line}\n"
                "diff --git a/" + reloc_ov + " b/" + reloc_ov + "\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                "+++ b/" + reloc_ov + "\n"
                "@@ -0,0 +1,3 @@\n"
                "+void f(const char * env) {\n"
                f"+{reloc_line}\n"
                "+}\n"
            )
            added = guards.parse_added_diff_lines(reloc_diff)
            removed_net = guards.parse_removed_sdcpp_net_lines(reloc_diff)
            self.assertEqual(guards.run_diff_ratchet(root, added, removed_sdcpp_net=removed_net), [])

            # Duplicating the relocated line (2 added vs 1 removed) still fails!
            _write(root, reloc_ov, "void f(const char * env) {\n" + reloc_line + "\n" + reloc_line + "\n}\n")
            dup_diff = reloc_diff.replace("@@ -0,0 +1,3 @@\n", "@@ -0,0 +1,4 @@\n").replace(
                f"+{reloc_line}\n", f"+{reloc_line}\n+{reloc_line}\n", 1
            )
            dup_hits = guards.run_diff_ratchet(
                root,
                guards.parse_added_diff_lines(dup_diff),
                removed_sdcpp_net=guards.parse_removed_sdcpp_net_lines(dup_diff),
            )
            self.assertEqual([h.rule for h in dup_hits], ["diff_no_new_atoi"])

            # Resurrecting a dead line that a later legacy patch removed fails!
            dead_diff = (
                "diff --git a/patches/sdcpp/20-old.patch b/patches/sdcpp/20-old.patch\n"
                "deleted file mode 100644\n"
                "--- a/patches/sdcpp/20-old.patch\n"
                "+++ /dev/null\n"
                "@@ -1,5 +0,0 @@\n"
                "-diff --git a/src/core/reloc.cpp b/src/core/reloc.cpp\n"
                "---- a/src/core/reloc.cpp\n"
                "-+++ b/src/core/reloc.cpp\n"
                "-@@ -1,0 +1,1 @@\n"
                f"-+{reloc_line}\n"
                "diff --git a/patches/sdcpp/96-old.patch b/patches/sdcpp/96-old.patch\n"
                "deleted file mode 100644\n"
                "--- a/patches/sdcpp/96-old.patch\n"
                "+++ /dev/null\n"
                "@@ -1,5 +0,0 @@\n"
                "-diff --git a/src/core/reloc.cpp b/src/core/reloc.cpp\n"
                "---- a/src/core/reloc.cpp\n"
                "-+++ b/src/core/reloc.cpp\n"
                "-@@ -1,1 +1,0 @@\n"
                f"--{reloc_line}\n"
                "diff --git a/" + reloc_ov + " b/" + reloc_ov + "\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                "+++ b/" + reloc_ov + "\n"
                "@@ -0,0 +1,2 @@\n"
                "+void f(const char * env) {\n"
                f"+{reloc_line}\n"
            )
            dead_hits = guards.run_diff_ratchet(
                root,
                guards.parse_added_diff_lines(dead_diff),
                removed_sdcpp_net=guards.parse_removed_sdcpp_net_lines(dead_diff),
            )
            self.assertEqual([h.rule for h in dead_hits], ["diff_no_new_atoi"])

            # Timestamp suffix on inner `+++ b/...\t2026-01-01` is stripped consistently during relocation.
            ts_diff = reloc_diff.replace(
                "-+++ b/src/core/reloc.cpp\n",
                "-+++ b/src/core/reloc.cpp\t2026-01-01 00:00:00\n",
            )
            _write(root, reloc_ov, "void f(const char * env) {\n" + reloc_line + "\n}\n")
            self.assertEqual(
                guards.run_diff_ratchet(
                    root,
                    guards.parse_added_diff_lines(ts_diff),
                    removed_sdcpp_net=guards.parse_removed_sdcpp_net_lines(ts_diff),
                ),
                [],
            )

            # B2.1: Cross-hunk -U0 target leak must NOT credit fileB's removed GGML_ABORT to fileA!
            file_a_ov = "patches/sdcpp/sdcpp-pipeline/overlays/src/core/fileA.cpp"
            smuggled = '    GGML_ABORT("smuggled");'
            _write(root, file_a_ov, "void a() {\n" + smuggled + "\n}\n")
            cross_hunk_diff = (
                "diff --git a/patches/sdcpp/multi.patch b/patches/sdcpp/multi.patch\n"
                "--- a/patches/sdcpp/multi.patch\n"
                "+++ b/patches/sdcpp/multi.patch\n"
                "@@ -1,3 +0,0 @@\n"
                "-diff --git a/src/core/fileA.cpp b/src/core/fileA.cpp\n"
                "---- a/src/core/fileA.cpp\n"
                "-+++ b/src/core/fileA.cpp\n"
                "@@ -50,2 +47,0 @@\n"
                "-@@ -10,1 +10,2 @@\n"
                f"-+{smuggled}\n"
                f"diff --git a/{file_a_ov} b/{file_a_ov}\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                f"+++ b/{file_a_ov}\n"
                "@@ -0,0 +1,3 @@\n"
                "+void a() {\n"
                f"+{smuggled}\n"
                "+}\n"
            )
            cross_hits = guards.run_diff_ratchet(
                root,
                guards.parse_added_diff_lines(cross_hunk_diff),
                removed_sdcpp_net=guards.parse_removed_sdcpp_net_lines(cross_hunk_diff),
            )
            self.assertEqual([h.rule for h in cross_hits], ["diff_no_new_abort"])

            # B2.2: Deleting a block-commented GGML_ABORT in a legacy patch must NOT credit live code in an overlay!
            comment_ov = "patches/sdcpp/sdcpp-pipeline/overlays/src/core/c.cpp"
            dead_comment_abort = '    GGML_ABORT("dead-comment");'
            _write(root, comment_ov, "void c() {\n" + dead_comment_abort + "\n}\n")
            comment_launder_diff = (
                "diff --git a/patches/sdcpp/98-comment.patch b/patches/sdcpp/98-comment.patch\n"
                "deleted file mode 100644\n"
                "--- a/patches/sdcpp/98-comment.patch\n"
                "+++ /dev/null\n"
                "@@ -1,7 +0,0 @@\n"
                "-diff --git a/src/core/c.cpp b/src/core/c.cpp\n"
                "---- /dev/null\n"
                "-+++ b/src/core/c.cpp\n"
                "-@@ -0,0 +1,3 @@\n"
                "-+/*\n"
                f"-+{dead_comment_abort}\n"
                "-+*/\n"
                f"diff --git a/{comment_ov} b/{comment_ov}\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                f"+++ b/{comment_ov}\n"
                "@@ -0,0 +1,3 @@\n"
                "+void c() {\n"
                f"+{dead_comment_abort}\n"
                "+}\n"
            )
            launder_hits = guards.run_diff_ratchet(
                root,
                guards.parse_added_diff_lines(comment_launder_diff),
                removed_sdcpp_net=guards.parse_removed_sdcpp_net_lines(comment_launder_diff),
            )
            self.assertEqual([h.rule for h in launder_hits], ["diff_no_new_abort"])

            # B2.3: End-to-end real git `--base` test for partial -U0 hunk edit + block-comment laundering.
            git_root = root / "git_b2"
            git_root.mkdir()
            gcmd = [
                "git", "-C", str(git_root),
                "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false",
            ]
            subprocess.run(gcmd + ["init", "-q"], check=True)
            base_multi = (
                "diff --git a/src/core/fileA.cpp b/src/core/fileA.cpp\n"
                "--- a/src/core/fileA.cpp\n"
                "+++ b/src/core/fileA.cpp\n"
                "@@ -1 +1,2 @@\n"
                " void a() {}\n"
                "+int ok_a = 1;\n"
                "diff --git a/src/core/fileB.cpp b/src/core/fileB.cpp\n"
                "--- a/src/core/fileB.cpp\n"
                "+++ b/src/core/fileB.cpp\n"
                "@@ -1 +1,5 @@\n"
                " void b() {\n"
                "+    /*\n"
                '+    GGML_ABORT("comment-in-b");\n'
                "+    */\n"
                '+    GGML_ABORT("live-in-b");\n'
                " }\n"
            )
            _write(git_root, "patches/sdcpp/multi.patch", base_multi)
            subprocess.run(gcmd + ["add", "."], check=True)
            subprocess.run(gcmd + ["commit", "-q", "-m", "base"], check=True)

            # Remove fileA section header and fileB's live & comment aborts, then try to smuggle BOTH into fileA overlay!
            edited_multi = (
                "diff --git a/src/core/fileB.cpp b/src/core/fileB.cpp\n"
                "--- a/src/core/fileB.cpp\n"
                "+++ b/src/core/fileB.cpp\n"
                "@@ -1 +1,2 @@\n"
                " void b() {\n"
                " }\n"
            )
            _write(git_root, "patches/sdcpp/multi.patch", edited_multi)
            _write(
                git_root,
                "patches/sdcpp/sdcpp-pipeline/overlays/src/core/fileA.cpp",
                'void a() {\n    GGML_ABORT("live-in-b");\n    GGML_ABORT("comment-in-b");\n}\n',
            )
            _write(
                git_root,
                "patches/sdcpp/sdcpp-pipeline/overlays/src/core/fileB.cpp",
                'void b() {\n    GGML_ABORT("comment-in-b");\n}\n',
            )
            subprocess.run(gcmd + ["add", "."], check=True)
            subprocess.run(gcmd + ["commit", "-q", "-m", "attack"], check=True)
            real_diff = guards.git_diff_against_base(git_root, "HEAD~1")
            real_hits = guards.run_diff_ratchet(
                git_root,
                guards.parse_added_diff_lines(real_diff),
                removed_sdcpp_net=guards.parse_removed_sdcpp_net_lines(
                    real_diff, repo_root=git_root, base_ref="HEAD~1"
                ),
            )
            # All 3 must be caught: fileB's live abort cannot credit fileA, and comment abort cannot credit fileA or fileB!
            self.assertEqual([h.rule for h in real_hits], ["diff_no_new_abort"] * 3)

    def test_sdcpp_empty_context_line_and_g2_v2_adversarial_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # B1: Empty context line ("") inside hunk must NOT exit hunk early in ratchet or target extractor.
            patch_rel = "patches/sdcpp/htp-core/empty-ctx.patch"
            patch_body = (
                "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon.cpp b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "--- a/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "+++ b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "@@ -1,3 +1,7 @@\n"
                " void f(int & x) {\n"
                "\n"
                '+    GGML_ABORT("bypassed");\n'
                '+    setenv("EVIL", "1", 1);\n'
                '+    int n = std::atoi("42");\n'
                "+++ x;\n"
                " }\n"
            )
            hits = self._run_diff(root, patch_rel, patch_body, 1, patch_body.splitlines())
            self.assertEqual(
                {h.rule for h in hits},
                {"diff_no_new_abort", "diff_no_bare_setenv", "diff_no_new_atoi"},
            )
            targets, errs = guards._sdcpp_extract_patch_targets(root / patch_rel)
            self.assertEqual(errs, [])
            self.assertEqual(targets, ["ggml/src/ggml-hexagon/ggml-hexagon.cpp"])

            # N1: Unquoted path with spaces in diff --git parses cleanly.
            sp_patch = root / "spaces.patch"
            sp_patch.write_text(
                "diff --git a/assets/a lovely cat.png b/assets/a lovely cat.png\n"
                "old mode 100644\n"
                "new mode 100755\n",
                encoding="utf-8",
            )
            sp_targets, sp_errs = guards._sdcpp_extract_patch_targets(sp_patch)
            self.assertEqual(sp_errs, [])
            self.assertEqual(sp_targets, ["assets/a lovely cat.png"])

            # B3: minimal TOML parser handles quoted commas inside arrays without crashing.
            self.assertEqual(
                guards._sdcpp_parse_toml_minimal('items = ["a,b", "c"]\n'),
                {"items": ["a,b", "c"]},
            )

            # B3 & N2: G2 v2 parity checks on synthetic repo.
            _make_clean_repo(root)
            pdir = root / "patches/sdcpp"
            shutil.rmtree(pdir)
            pdir.mkdir(parents=True)
            series_toml = (
                "schema_version = 2\n\n"
                "[[layers]]\n"
                'id = "htp-core"\n'
                'path = "htp-core"\n'
                'mode = "explicit"\n\n'
                "[[layers]]\n"
                'id = "sdcpp-pipeline"\n'
                'path = "sdcpp-pipeline"\n'
                'mode = "explicit"\n\n'
                "[models]\n"
                'root = "models"\n'
                'discovery = "lexicographic_disjoint"\n'
            )
            _write(root, "patches/sdcpp/series.toml", series_toml)
            base_root_lock = {
                "prepare_version": 2,
                "sd_commit": "a" * 40,
                "ggml_commit": "b" * 40,
                "base_tree": "c" * 40,
                "series_toml_file": "series.toml",
                "series_toml_sha256": hashlib.sha256(series_toml.encode()).hexdigest(),
                "source_tree_mode": "derived",
                "features": {},
            }
            _write(root, "patches/sdcpp/source.lock", json.dumps(base_root_lock, indent=2) + "\n")

            def write_layer(lid: str, rel_dir: str, prefixes: list[str], patches: dict[str, str], overlays: dict[str, str]) -> None:
                lt = f'layer_id = "{lid}"\nowned_prefixes = {json.dumps(prefixes)}\n'
                ser = "".join(f"{n}\n" for n in patches)
                _write(root, f"patches/sdcpp/{rel_dir}/layer.toml", lt)
                _write(root, f"patches/sdcpp/{rel_dir}/series", ser)
                p_list = []
                for n, body in patches.items():
                    _write(root, f"patches/sdcpp/{rel_dir}/{n}", body)
                    p_list.append({"name": n, "sha256": hashlib.sha256(body.encode()).hexdigest()})
                o_list = []
                for rel_ov in sorted(overlays):
                    body = overlays[rel_ov]
                    _write(root, f"patches/sdcpp/{rel_dir}/overlays/{rel_ov}", body)
                    o_list.append({"path": rel_ov, "mode": "100644", "sha256": hashlib.sha256(body.encode()).hexdigest()})
                ll = {
                    "lock_version": 2,
                    "layer_id": lid,
                    "layer_toml_sha256": hashlib.sha256(lt.encode()).hexdigest(),
                    "series_sha256": hashlib.sha256(ser.encode()).hexdigest(),
                    "patches": p_list,
                    "overlays": o_list,
                }
                _write(root, f"patches/sdcpp/{rel_dir}/lock.json", json.dumps(ll, indent=2) + "\n")

            abi = "#pragma once\n"
            _write(root, "src/moe/sd_moe_abi.h", abi)
            write_layer("htp-core", "htp-core", ["ggml/src/ggml-hexagon/", "include/"], {}, {})
            write_layer(
                "sdcpp-pipeline",
                "sdcpp-pipeline",
                ["include/"],
                {},
                {"include/sd_moe_provider.h": abi},
            )
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {}, {})
            self.assertEqual(guards.check_sdcpp_patch_lock_integrity(root), [])

            # 1. Non-standard -p1 prefix patch rejected by G2.
            sneaky_patch = (
                "--- krea2_dummy/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "+++ krea2_dummy/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
                "@@ -1 +1 @@\n-a\n+b\n"
            )
            write_layer("models/krea2", "models/krea2", ["krea2_dummy/"], {"sneaky.patch": sneaky_patch}, {})
            hits_nonab = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("non-standard patch path prefix" in h.message for h in hits_nonab))
            (root / "patches/sdcpp/models/krea2/sneaky.patch").unlink()
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {}, {})

            # 2. Path traversal in owned_prefixes rejected by G2.
            write_layer("models/krea2", "models/krea2", ["../ggml/"], {}, {})
            hits_trav = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("invalid owned_prefix" in h.message for h in hits_trav))
            write_layer("models/krea2", "models/krea2", ["src/model/diffusion/krea2"], {}, {})

            # 3. Cross-layer duplicate overlay across non-model layers rejected by G2.
            write_layer("htp-core", "htp-core", ["ggml/src/ggml-hexagon/", "include/"], {}, {"include/sd_moe_provider.h": abi})
            hits_dup_ov = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("duplicate overlay path" in h.message for h in hits_dup_ov))
            shutil.rmtree(root / "patches/sdcpp/htp-core/overlays")
            write_layer("htp-core", "htp-core", ["ggml/src/ggml-hexagon/", "include/"], {}, {})

            # 4. Duplicate [[layers]] entry in series.toml rejected by G2.
            dup_series = series_toml + '\n[[layers]]\nid = "htp-core"\npath = "htp-core"\nmode = "explicit"\n'
            _write(root, "patches/sdcpp/series.toml", dup_series)
            dup_lock = dict(base_root_lock, series_toml_sha256=hashlib.sha256(dup_series.encode()).hexdigest())
            _write(root, "patches/sdcpp/source.lock", json.dumps(dup_lock, indent=2) + "\n")
            hits_dup_l = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("duplicate layer id" in h.message for h in hits_dup_l))

            # 5. `"source_tree": null` in derived mode rejected by G2.
            _write(root, "patches/sdcpp/series.toml", series_toml)
            null_lock = dict(base_root_lock, source_tree=None)
            _write(root, "patches/sdcpp/source.lock", json.dumps(null_lock, indent=2) + "\n")
            hits_null = guards.check_sdcpp_patch_lock_integrity(root)
            self.assertTrue(any("must not be present in derived mode" in h.message for h in hits_null))

    def test_sdcpp_patch_and_overlay_raw_getenv_and_wire_protocol_abi_bump(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            patch_rel = "patches/sdcpp/htp-core/test-getenv.patch"
            patch_lines = [
                "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon.cpp b/ggml/src/ggml-hexagon/ggml-hexagon.cpp",
                "--- a/ggml/src/ggml-hexagon/ggml-hexagon.cpp",
                "+++ b/ggml/src/ggml-hexagon/ggml-hexagon.cpp",
                "@@ -10,2 +10,8 @@",
                " // context",
                '+    const char * v = getenv("BAR");',
                '+    // comment mentioning getenv("y")',
                '+    const char * ok_v = getenv("OK_BAR"); // ci-allow-env: justified',
                "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h b/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h",
                "--- a/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h",
                "+++ b/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h",
                "@@ -1,1 +1,2 @@",
                '+    const char * cfg = getenv("SD_CFG");',
            ]
            hits = self._run_diff(root, patch_rel, "\n".join(patch_lines) + "\n", 1, patch_lines)
            self.assertEqual([h.rule for h in hits], ["diff_no_raw_getenv"])

            # Overlay raw getenv() outside ggml-hexagon-sd-config.h is also caught;
            # ggml-hexagon-sd-config.h overlay remains exempt.
            bad_ov = "patches/sdcpp/htp-core/overlays/ggml/src/ggml-hexagon/bad-env.h"
            bad_ov_code = 'static inline const char * f() { return getenv("NOPE"); }\n'
            hits_ov = self._run_diff(root, bad_ov, bad_ov_code, 1, [bad_ov_code.strip()])
            self.assertEqual([h.rule for h in hits_ov], ["diff_no_raw_getenv"])

            ok_ov = "patches/sdcpp/htp-core/overlays/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h"
            ok_ov_code = 'static inline const char * f() { return getenv("SD_OK"); }\n'
            self.assertEqual(self._run_diff(root, ok_ov, ok_ov_code, 1, [ok_ov_code.strip()]), [])

            wire_rel = "patches/sdcpp/htp-core/test-wire.patch"
            # Wire-protocol struct edit without ABI bump -> FAIL
            bad_wire = [
                "diff --git a/ggml/src/ggml-hexagon/htp/binary-ops.h b/ggml/src/ggml-hexagon/htp/binary-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/binary-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/binary-ops.h",
                "@@ -10,2 +10,3 @@",
                " struct htp_binary_kernel_params {",
                "+    uint32_t extra_field;",
                " };",
            ]
            hits_bad = self._run_diff(root, wire_rel, "\n".join(bad_wire) + "\n", 1, bad_wire)
            self.assertEqual([h.rule for h in hits_bad], ["diff_sdcpp_wire_abi_bump"])

            # Overlay wire-protocol header edit without ABI bump -> FAIL
            ov_wire = "patches/sdcpp/htp-core/overlays/ggml/src/ggml-hexagon/htp/rope-apply-ops.h"
            ov_wire_code = "struct htp_rope_apply_kernel_params {\n    uint32_t extra_field;\n};\n"
            hits_ov_wire = self._run_diff(root, ov_wire, ov_wire_code, 2, ["    uint32_t extra_field;"])
            self.assertEqual([h.rule for h in hits_ov_wire], ["diff_sdcpp_wire_abi_bump"])

            # Same wire-protocol edit WITH ABI version bump 1u -> 2u -> PASS
            good_wire = bad_wire + [
                "diff --git a/ggml/src/ggml-hexagon/htp/htp-ops.h b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "@@ -299,3 +299,3 @@",
                "-#define HTP_IMG_IFACE_ABI_VERSION 1u",
                "+#define HTP_IMG_IFACE_ABI_VERSION 2u",
            ]
            self.assertEqual(
                self._run_diff(root, wire_rel, "\n".join(good_wire) + "\n", 1, good_wire),
                [],
            )

            # ABI version downgrade 2u -> 1u -> FAIL
            downgrade = [
                "diff --git a/ggml/src/ggml-hexagon/htp/htp-ops.h b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "@@ -299,3 +299,3 @@",
                "-#define HTP_IMG_IFACE_ABI_VERSION 2u",
                "+#define HTP_IMG_IFACE_ABI_VERSION 1u",
            ]
            hits_down = self._run_diff(root, wire_rel, "\n".join(downgrade) + "\n", 1, downgrade)
            self.assertEqual([h.rule for h in hits_down], ["diff_sdcpp_wire_abi_bump"])

            # Standalone ABI bump 1u -> 2u with no other wire changes -> PASS
            bump_only = [
                "diff --git a/ggml/src/ggml-hexagon/htp/htp-ops.h b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "@@ -299,3 +299,3 @@",
                "-#define HTP_IMG_IFACE_ABI_VERSION 1u",
                "+#define HTP_IMG_IFACE_ABI_VERSION 2u",
            ]
            self.assertEqual(
                self._run_diff(root, wire_rel, "\n".join(bump_only) + "\n", 1, bump_only),
                [],
            )

            # IDL modification without ABI bump -> FAIL
            bad_idl = [
                "diff --git a/ggml/src/ggml-hexagon/htp/htp_iface.idl b/ggml/src/ggml-hexagon/htp/htp_iface.idl",
                "--- a/ggml/src/ggml-hexagon/htp/htp_iface.idl",
                "+++ b/ggml/src/ggml-hexagon/htp/htp_iface.idl",
                "@@ -10,1 +10,2 @@",
                "+    AEEResult new_method(in uint32 arg);",
            ]
            hits_idl = self._run_diff(root, wire_rel, "\n".join(bad_idl) + "\n", 1, bad_idl)
            self.assertEqual([h.rule for h in hits_idl], ["diff_sdcpp_wire_abi_bump"])

            # Attack 4a: outer `-` deletion of a wire-protocol field from an existing .patch
            # without bumping ABI -> FAIL
            existing_patch = [
                "diff --git a/ggml/src/ggml-hexagon/htp/matmul-ops.h b/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "@@ -200,2 +200,2 @@",
                " struct htp_mm_kernel_params {",
                " };",
            ]
            (root / wire_rel).write_text("\n".join(existing_patch) + "\n", encoding="utf-8")
            ev_del = [
                guards.OuterDiffEvent(wire_rel, "-", 6, "+    uint32_t removed_field;"),
            ]
            hits_del = guards.run_sdcpp_wire_abi_ratchet(root, [], diff_events=ev_del)
            self.assertEqual([h.rule for h in hits_del], ["diff_sdcpp_wire_abi_bump"])

            # Lossless relocation of identical wire-protocol patch line across two patch files -> PASS
            reloc_dst = "patches/sdcpp/htp-core/reloc-test.patch"
            reloc_patch = [
                "diff --git a/ggml/src/ggml-hexagon/htp/matmul-ops.h b/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "@@ -200,2 +200,3 @@",
                " struct htp_mm_kernel_params {",
                "+    uint32_t removed_field;",
                " };",
            ]
            (root / reloc_dst).write_text("\n".join(reloc_patch) + "\n", encoding="utf-8")
            reloc_added = [guards.DiffLine(reloc_dst, i + 1, ln) for i, ln in enumerate(reloc_patch)]
            self.assertEqual(
                guards.run_sdcpp_wire_abi_ratchet(root, reloc_added, diff_events=ev_del),
                [],
            )

            # Attack 4b: #undef + #define HTP_IMG_IFACE_ABI_VERSION 1u (no old #define removal) -> FAIL
            shadow_bypass = [
                "diff --git a/ggml/src/ggml-hexagon/htp/matmul-ops.h b/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/matmul-ops.h",
                "@@ -200,2 +200,3 @@",
                " struct htp_mm_kernel_params {",
                "+    uint32_t shadow_field;",
                " };",
                "diff --git a/ggml/src/ggml-hexagon/htp/htp-ops.h b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "--- a/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "+++ b/ggml/src/ggml-hexagon/htp/htp-ops.h",
                "@@ -300,1 +300,3 @@",
                "+#undef HTP_IMG_IFACE_ABI_VERSION",
                "+#define HTP_IMG_IFACE_ABI_VERSION 1u",
                " #endif",
            ]
            hits_shadow = self._run_diff(root, wire_rel, "\n".join(shadow_bypass) + "\n", 1, shadow_bypass)
            self.assertEqual([h.rule for h in hits_shadow], ["diff_sdcpp_wire_abi_bump"])

            # Attack 4c: ssm-conv.h, htp-tensor.h, and gather-rows.h wire structs without ABI bump -> FAIL
            for hdr_rel in (
                "ggml/src/ggml-hexagon/htp/ssm-conv.h",
                "ggml/src/ggml-hexagon/htp/htp-tensor.h",
                "ggml/src/ggml-hexagon/htp/gather-rows.h",
            ):
                bad_hdr = [
                    f"diff --git a/{hdr_rel} b/{hdr_rel}",
                    f"--- a/{hdr_rel}",
                    f"+++ b/{hdr_rel}",
                    "@@ -10,2 +10,3 @@",
                    " struct htp_wire_params {",
                    "+    uint32_t extra;",
                    " };",
                ]
                hits_hdr = self._run_diff(root, wire_rel, "\n".join(bad_hdr) + "\n", 1, bad_hdr)
                self.assertEqual([h.rule for h in hits_hdr], ["diff_sdcpp_wire_abi_bump"], hdr_rel)

    def test_cli_main_passes_on_clean_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            diff_file = root / "empty.diff"
            diff_file.write_text("", encoding="utf-8")
            rc = guards.main(["--repo-root", str(root), "--diff-file", str(diff_file)])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
