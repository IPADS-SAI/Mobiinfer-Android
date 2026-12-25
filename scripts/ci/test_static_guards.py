#!/usr/bin/env python3
"""Unit tests for scripts/ci/check-static-guards.py."""
from __future__ import annotations

import importlib.util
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
android {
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
                ],
            )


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

    def test_synchronize_inside_process_ubatch_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "src/llama-context.cpp"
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
            hits_bad = self._run_diff(root, rel, body, 2, ["    this->synchronize();"])
            self.assertEqual([h.rule for h in hits_bad], ["diff_no_sync_in_process_ubatch"])

            hits_ok = self._run_diff(root, rel, body, 6, ["    this->synchronize();"])
            self.assertEqual(hits_ok, [])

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
