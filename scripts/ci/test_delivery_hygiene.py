import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("check-delivery-hygiene.py")
SPEC = importlib.util.spec_from_file_location("check_delivery_hygiene", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DeliveryHygieneTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tempdir.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test Contributor")
        self.git("config", "user.email", "test@example.com")
        (self.repo / "README.md").write_text("root\n", encoding="utf-8")
        self.git("add", "README.md")
        self.base = self.commit("test: root", "Signed-off-by: Test Contributor <test@example.com>")

    def tearDown(self):
        self.tempdir.cleanup()

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ).stdout.strip()

    def commit(self, subject, body=None):
        (self.repo / "change.txt").write_text(subject + "\n", encoding="utf-8")
        self.git("add", "change.txt")
        message = subject if body is None else subject + "\n\n" + body
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def test_signed_off_single_commit_is_clean(self):
        head = self.commit("test: signed off", "Signed-off-by: Test Contributor <test@example.com>")
        self.assertEqual(MODULE.check_delivery(self.repo, self.base, head), [])

    def test_baseline_commit_is_rejected(self):
        head = self.commit("chore(agent): baseline", "Signed-off-by: Test Contributor <test@example.com>")
        violations = MODULE.check_delivery(self.repo, self.base, head)
        self.assertTrue(any("baseline" in item for item in violations))

    def test_missing_dco_is_rejected(self):
        head = self.commit("test: unsigned")
        violations = MODULE.check_delivery(self.repo, self.base, head)
        self.assertTrue(any("Signed-off-by" in item for item in violations))

    def test_signoff_must_match_author_and_be_a_trailer(self):
        for body in (
            "Signed-off-by: Someone Else <other@example.com>",
            "Signed-off-by: Test Contributor <test@example.com>\n\nThis was an example.",
        ):
            with self.subTest(body=body):
                base = self.git("rev-parse", "HEAD")
                head = self.commit(f"test: incorrect signoff {base[:7]}", body)
                issues = MODULE.check_delivery(self.repo, base, head)
                self.assertTrue(any("Signed-off-by" in item for item in issues))

    def test_only_selected_range_is_checked_and_multiple_signoffs_are_allowed(self):
        base = self.commit("test: older unsigned change")
        head = self.commit(
            "test: picked change",
            "Signed-off-by: Test Contributor <test@example.com>\n"
            "Signed-off-by: Maintainer <maintainer@example.com>",
        )
        self.assertEqual(MODULE.check_delivery(self.repo, base, head), [])

    def test_agent_merge_is_rejected(self):
        self.git("checkout", "-q", "-b", "agent/mobi-source")
        (self.repo / "source.txt").write_text("source\n", encoding="utf-8")
        self.git("add", "source.txt")
        self.git(
            "commit", "-q", "-m",
            "test: source\n\nSigned-off-by: Test Contributor <test@example.com>",
        )
        self.git("checkout", "-q", "main")
        (self.repo / "parallel.txt").write_text("parallel\n", encoding="utf-8")
        self.git("add", "parallel.txt")
        self.git(
            "commit", "-q", "-m",
            "test: parallel\n\nSigned-off-by: Test Contributor <test@example.com>",
        )
        self.git("merge", "--no-ff", "-q", "agent/mobi-source", "-m", "Merge agent/mobi-source")
        head = self.git("rev-parse", "HEAD")
        violations = MODULE.check_delivery(self.repo, self.base, head)
        self.assertTrue(any("agent/mobi" in item for item in violations))

    def test_untracked_audit_document_is_rejected(self):
        (self.repo / "docs").mkdir()
        audit = self.repo / "docs" / "local-audit.md"
        audit.write_text("temporary\n", encoding="utf-8")
        violations = MODULE.check_delivery(self.repo, self.base, self.base)
        self.assertTrue(any("audit document" in item for item in violations))


if __name__ == "__main__":
    unittest.main()
