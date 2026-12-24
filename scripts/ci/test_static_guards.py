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
            hits = guards.check_llama_engine_jni_visibility(root)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].rule, "llama_engine_jni_visibility")
            self.assertTrue(hits[0].location.endswith(":4"))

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

    def test_quant_int32_nb_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "ggml/src/ggml-quants.c"
            hits = self._run_diff(root, rel, "    const int nb = k / qk;\n", 1, ["    const int nb = k / qk;"])
            self.assertEqual([h.rule for h in hits], ["diff_no_int32_quant_nb"])

            hits_ok = self._run_diff(
                root, rel, "    const int64_t nb = k / qk;\n", 1, ["    const int64_t nb = k / qk;"]
            )
            self.assertEqual(hits_ok, [])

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
