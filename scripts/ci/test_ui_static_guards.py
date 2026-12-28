#!/usr/bin/env python3
"""Unit tests for check-ui-static-guards.py."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parent / "check-ui-static-guards.py"
SPEC = importlib.util.spec_from_file_location("check_ui_static_guards", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
guards = importlib.util.module_from_spec(SPEC)
sys.modules["check_ui_static_guards"] = guards
SPEC.loader.exec_module(guards)


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _pair_table(root: Path, foreground: str = "#767676") -> None:
    _write(
        root,
        "scripts/ci/ui_contrast_pairs.json",
        json.dumps([{"foreground": "body_text", "background": "surface"}]) + "\n",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values/colors.xml",
        f"""<resources>
    <color name="body_text">{foreground}</color>
    <color name="surface">#FFFFFF</color>
</resources>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values-night/colors.xml",
        f"""<resources>
    <color name="body_text">{foreground}</color>
    <color name="surface">#FFFFFF</color>
</resources>
""",
    )


def _clean_repo(root: Path) -> None:
    _pair_table(root)
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml",
        """<resources>
    <string name="app_name">MobiInfer</string>
    <string name="welcome">Welcome</string>
</resources>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/values-en/strings.xml",
        """<resources>
    <string name="app_name">MobiInfer</string>
    <string name="welcome">Welcome</string>
</resources>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/layout/clean.xml",
        """<LinearLayout xmlns:android="http://schemas.android.com/apk/res/android">
    <ImageButton
        android:layout_width="48dp"
        android:layout_height="48dp"
        android:contentDescription="@string/app_name" />
</LinearLayout>
""",
    )
    _write(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/drawable/clean.xml",
        """<vector xmlns:android="http://schemas.android.com/apk/res/android">
    <path android:fillColor="@color/body_text" />
</vector>
""",
    )


def _diff(path: str, lines: list[str], start_line: int = 1) -> str:
    body = "\n".join(f"+{line}" for line in lines)
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- /dev/null\n"
        f"+++ b/{path}\n"
        f"@@ -0,0 +{start_line},{len(lines)} @@\n"
        f"{body}\n"
    )


class ContrastTests(unittest.TestCase):
    def test_wcag_pair_at_or_above_aa_passes_in_light_and_night(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _pair_table(root, "#767676")
            self.assertEqual(guards.check_contrast(root), [])

    def test_wcag_pair_below_aa_fails_in_each_theme(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _pair_table(root, "#777777")
            violations = guards.check_contrast(root)
            self.assertEqual(len(violations), 2)
            self.assertTrue(all(v.rule == "contrast_wcag_aa" for v in violations))
            self.assertTrue(all("below 4.5:1" in v.message for v in violations))

    def test_contrast_color_alias_is_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _pair_table(root)
            _write(
                root,
                "scripts/ci/ui_contrast_pairs.json",
                '[{"foreground":"body_alias","background":"surface"}]\n',
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/colors.xml",
                """<resources>
    <color name="body_text">#767676</color>
    <color name="body_alias">@color/body_text</color>
    <color name="surface">#FFFFFF</color>
</resources>
""",
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-night/colors.xml",
                """<resources>
    <color name="body_text">#767676</color>
    <color name="body_alias">@color/body_text</color>
    <color name="surface">#FFFFFF</color>
</resources>
""",
            )
            self.assertEqual(guards.check_contrast(root), [])


class TouchAndAccessibilityTests(unittest.TestCase):
    def test_clickable_control_below_48dp_fails_without_minimums(self) -> None:
        text = """<Button xmlns:android="http://schemas.android.com/apk/res/android"
    android:layout_width="40dp"
    android:layout_height="32dp" />
"""
        violations = guards.check_touch_targets_in_text(
            Path("."), "layout/bad.xml", text, {1, 2, 3}
        )
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].rule, "touch_target_min_48dp")
        self.assertIn("width=40dp", violations[0].message)
        self.assertIn("height=32dp", violations[0].message)

    def test_clickable_control_below_48dp_passes_with_both_minimums(self) -> None:
        text = """<Button xmlns:android="http://schemas.android.com/apk/res/android"
    android:layout_width="40dp"
    android:layout_height="32dp"
    android:minWidth="48dp"
    android:minHeight="48dp" />
"""
        self.assertEqual(
            guards.check_touch_targets_in_text(Path("."), "layout/good.xml", text, {1, 2, 3, 4, 5}), []
        )

    def test_untouched_small_control_is_ignored_by_ratchet(self) -> None:
        text = """<Button xmlns:android="http://schemas.android.com/apk/res/android"
    android:layout_width="24dp"
    android:layout_height="24dp" />
<TextView android:text="new" />
"""
        self.assertEqual(
            guards.check_touch_targets_in_text(Path("."), "layout/old.xml", text, {4}), []
        )

    def test_black_white_literals_fail_but_transparent_literals_do_not(self) -> None:
        text = """<vector xmlns:android="http://schemas.android.com/apk/res/android">
    <path android:fillColor="#000000" />
    <path android:strokeColor="#FFFFFFFF" />
    <path android:fillColor="#00000000" />
</vector>
"""
        violations = guards.check_literals_and_descriptions(
            Path("."), "res/drawable/icon.xml", text, {1, 2, 3, 4}
        )
        self.assertEqual(len(violations), 2)
        self.assertTrue(all(v.rule == "hardcoded_black_white_literal" for v in violations))

    def test_image_button_and_clickable_image_view_need_descriptions(self) -> None:
        text = """<LinearLayout xmlns:android="http://schemas.android.com/apk/res/android">
    <ImageButton android:layout_width="48dp" android:layout_height="48dp" />
    <ImageView android:clickable="true" android:layout_width="48dp" android:layout_height="48dp" />
</LinearLayout>
"""
        violations = guards.check_literals_and_descriptions(
            Path("."), "res/layout/images.xml", text, {1, 2, 3, 4}
        )
        self.assertEqual(len(violations), 2)
        self.assertTrue(all(v.rule == "image_content_description" for v in violations))

    def test_described_image_controls_pass(self) -> None:
        text = """<LinearLayout xmlns:android="http://schemas.android.com/apk/res/android">
    <ImageButton android:contentDescription="@string/app_name" />
    <ImageView android:clickable="true" android:contentDescription="@string/app_name" />
</LinearLayout>
"""
        self.assertEqual(
            guards.check_literals_and_descriptions(Path("."), "res/layout/images.xml", text, {1, 2, 3}), []
        )


class DiffRatchetTests(unittest.TestCase):
    def test_attribute_deletion_touches_only_the_tag_spanning_the_gap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = "Android-App/MobiInfer-Android/app/src/main/res/layout/example.xml"
            _write(root, path, '<ImageButton android:tint="#fff"\n    android:layout_width="48dp" />\n<ImageButton />\n')
            diff = f'--- a/{path}\n+++ b/{path}\n@@ -2 +1,0 @@\n-    android:contentDescription="@string/play"\n'
            violations = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
            self.assertEqual([(v.rule, v.location) for v in violations], [("image_content_description", f"{path}:1")])

    def test_deleted_sibling_does_not_touch_either_adjacent_tag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = "Android-App/MobiInfer-Android/app/src/main/res/layout/example.xml"
            _write(root, path, '<ImageButton />\n<ImageButton />\n')
            diff = f'--- a/{path}\n+++ b/{path}\n@@ -2 +1,0 @@\n-<TextView />\n'
            self.assertEqual(guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff)), [])

    def test_qualified_resources_are_checked_in_both_modes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            layout = "Android-App/MobiInfer-Android/app/src/main/res/layout-land/example.xml"
            drawable = "Android-App/MobiInfer-Android/app/src/main/res/drawable-night/logo.xml"
            button = '<ImageButton android:layout_width="36dp" />'
            fill = '<path android:fillColor="#fff" />'
            _write(root, layout, button)
            _write(root, drawable, fill)
            actual = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(_diff(layout, [button]) + _diff(drawable, [fill])))
            expected = {"touch_target_min_48dp", "image_content_description", "hardcoded_black_white_literal"}
            self.assertEqual({v.rule for v in actual}, expected)
            self.assertEqual({v.rule for v in guards.run_all(root)}, expected)

    def test_weighted_zero_dimension_is_dynamic_but_small_fixed_dimension_is_checked(self) -> None:
        text = '<Button android:layout_width="0dp" android:layout_weight="1" android:layout_height="36dp" />'
        failures = guards.check_touch_targets_in_text(Path("."), "layout/example.xml", text, {1})
        self.assertEqual(len(failures), 1)
        self.assertIn("height=36dp", failures[0].message)
        self.assertNotIn("width=0dp", failures[0].message)
        fixed = text.replace('layout_weight="1"', 'layout_weight="0"')
        self.assertIn("width=0dp", guards.check_touch_targets_in_text(Path("."), "layout/example.xml", fixed, {1})[0].message)


    def test_added_layout_is_checked_for_touch_and_accessibility(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            path = "Android-App/MobiInfer-Android/app/src/main/res/layout/new.xml"
            diff = _diff(
                path,
                [
                    '<ImageButton xmlns:android="http://schemas.android.com/apk/res/android"',
                    '    android:layout_width="40dp"',
                    '    android:layout_height="40dp" />',
                ],
            )
            _write(
                root,
                path,
                "\n".join(
                    [
                        '<ImageButton xmlns:android="http://schemas.android.com/apk/res/android"',
                        '    android:layout_width="40dp"',
                        '    android:layout_height="40dp" />',
                    ]
                )
                + "\n",
            )
            violations = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
            rules = {violation.rule for violation in violations}
            self.assertIn("touch_target_min_48dp", rules)
            self.assertIn("image_content_description", rules)

    def test_added_good_layout_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            path = "Android-App/MobiInfer-Android/app/src/main/res/layout/new.xml"
            lines = [
                '<ImageButton xmlns:android="http://schemas.android.com/apk/res/android"',
                '    android:layout_width="40dp"',
                '    android:layout_height="40dp"',
                '    android:minWidth="48dp"',
                '    android:minHeight="48dp"',
                '    android:contentDescription="@string/app_name" />',
            ]
            _write(root, path, "\n".join(lines) + "\n")
            self.assertEqual(
                guards.run_diff_ratchet(root, guards.parse_added_diff_lines(_diff(path, lines))), []
            )

    def test_added_black_literal_in_drawable_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            path = "Android-App/MobiInfer-Android/app/src/main/res/drawable/new.xml"
            lines = [
                '<vector xmlns:android="http://schemas.android.com/apk/res/android">',
                '    <path android:fillColor="#FFFFFF" />',
                '</vector>',
            ]
            _write(root, path, "\n".join(lines) + "\n")
            violations = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(_diff(path, lines)))
            self.assertEqual([v.rule for v in violations], ["hardcoded_black_white_literal"])


class StringParityTests(unittest.TestCase):
    def test_explicit_default_locale_can_take_over_a_removed_translation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            res = "Android-App/MobiInfer-Android/app/src/debug/res"
            text = '<resources xmlns:tools="http://schemas.android.com/tools" tools:locale="en"><string name="label">Debug</string></resources>'
            _write(root, f"{res}/values/strings.xml", text)
            old = '<resources><string name="label">Debug</string></resources>'
            for locale in ("en", "de", "b+zh+Hant"):
                with self.subTest(locale=locale):
                    path = f"{res}/values-{locale}/strings.xml"
                    diff = f"--- a/{path}\n+++ /dev/null\n@@ -1 +0,0 @@\n-{old}\n"
                    failures = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
                    self.assertEqual([v.rule for v in failures], [] if locale == "en" else ["strings_key_parity"])

    def test_default_locale_cannot_hide_removed_keys_it_does_not_define(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            res = "Android-App/MobiInfer-Android/app/src/debug/res"
            text = '<resources xmlns:tools="http://schemas.android.com/tools" tools:locale="en"><string name="label">Debug</string></resources>'
            _write(root, f"{res}/values/strings.xml", text)
            path = f"{res}/values-en/strings.xml"
            old = '<resources><string name="other">Other</string></resources>'
            diff = f"--- a/{path}\n+++ /dev/null\n@@ -1 +0,0 @@\n-{old}\n"
            failures = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
            self.assertEqual([v.rule for v in failures], ["strings_key_parity"])


    def test_pure_deletion_of_one_translated_key_runs_parity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            path = "Android-App/MobiInfer-Android/app/src/main/res/values-en/strings.xml"
            _write(root, path, '<resources>\n    <string name="app_name">MobiInfer</string>\n</resources>\n')
            diff = f'--- a/{path}\n+++ b/{path}\n@@ -3 +2,0 @@\n-    <string name="welcome">Welcome</string>\n'
            failures = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
            self.assertEqual([v.rule for v in failures], ["strings_key_parity"])
            self.assertIn("welcome", failures[0].message)

    def test_removed_locale_file_uses_its_old_path_even_after_another_diff(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            path = "Android-App/MobiInfer-Android/app/src/main/res/values-en/strings.xml"
            (root / path).unlink()
            diff = _diff("unrelated.txt", ["ok"]) + f'--- a/{path}\n+++ /dev/null\n@@ -1 +0,0 @@\n-<resources />\n'
            failures = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
            self.assertEqual([v.rule for v in failures], ["strings_key_parity"])
            self.assertIn("values-en", failures[0].location)


    def test_merged_string_files_have_exact_key_parity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml",
                '<resources><string name="one">1</string></resources>\n',
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings_extra.xml",
                '<resources><string name="two">2</string></resources>\n',
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-fr/strings.xml",
                '<resources><string name="one">un</string></resources>\n',
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-fr/strings_extra.xml",
                '<resources><string name="two">deux</string></resources>\n',
            )
            self.assertEqual(guards.check_string_key_parity(root), [])

    def test_missing_and_extra_merged_keys_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml",
                '<resources><string name="one">1</string><string name="two">2</string></resources>\n',
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-es/strings.xml",
                '<resources><string name="one">uno</string><string name="three">tres</string></resources>\n',
            )
            violations = guards.check_string_key_parity(root)
            self.assertEqual(len(violations), 2)
            self.assertTrue(any("missing 1 key(s): two" in v.message for v in violations))
            self.assertTrue(any("extra 1 key(s): three" in v.message for v in violations))

    def test_duplicate_key_across_merged_files_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml",
                '<resources><string name="one">1</string></resources>\n',
            )
            _write(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings_extra.xml",
                '<resources><string name="one">again</string></resources>\n',
            )
            self.assertTrue(any(v.rule == "strings_key_parity" for v in guards.check_string_key_parity(root)))

    def test_changed_string_file_runs_parity_for_its_source_set(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            values_path = "Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml"
            changed = "<resources><string name=\"app_name\">MobiInfer</string><string name=\"new_key\">New</string></resources>\n"
            _write(root, values_path, changed)
            diff = _diff(values_path, [changed.rstrip("\n")])
            violations = guards.run_diff_ratchet(root, guards.parse_added_diff_lines(diff))
            self.assertTrue(any(v.rule == "strings_key_parity" for v in violations))


class CliTests(unittest.TestCase):
    def test_all_mode_passes_clean_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _clean_repo(root)
            self.assertEqual(guards.main(["--all", "--repo-root", str(root)]), 0)

    def test_diff_parser_keeps_new_file_line_numbers(self) -> None:
        path = "Android-App/MobiInfer-Android/app/src/main/res/layout/example.xml"
        lines = guards.parse_added_diff_lines(_diff(path, ["<Button />", "</Button>"], 8))
        self.assertEqual([(line.path, line.line_no, line.text) for line in lines], [(path, 8, "<Button />"), (path, 9, "</Button>")])


if __name__ == "__main__":
    unittest.main()
