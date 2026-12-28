"""Offline CLI coverage for the community task list and its publication target."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
PROJECT = "IPADS-SAI/Mobiinfer-Android"


class RoadmapTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        # The scripts must never call the user's gh, even on a test failure.
        self.log = self.work / "requests"
        gh = self.work / "gh"
        gh.write_text(f"""#!{sys.executable}
import json, sys
args = sys.argv[1:]
with open('requests', 'a') as log:
    print(json.dumps(args), file=log)
if args[:2] == ['issue', 'view']:
    print(json.dumps(dict(state='OPEN', assignees=[])))
elif args[:2] == ['issue', 'list'] or (args[0] == 'api' and '/labels?' in args[1]):
    print('[]')
else:
    sys.exit('Unexpected GitHub operation')
""", encoding="utf-8")
        gh.chmod(0o700)

    def cli(self, script, *args):
        return subprocess.check_output(
            [sys.executable, "-B", str(HERE / script), *args],
            cwd=self.work, env=dict(os.environ, PATH=str(self.work)), text=True,
        )

    def test_bilingual_task_links(self):
        tasks = self.work / "tasks.toml"
        tasks.write_text(
            '[[tasks]]\nid="T-001"\ntitle="Probe"\ntitle_zh="探测"\n'
            'issue=632\ndomain="ggml"\ndifficulty="hard"\n', encoding="utf-8",
        )
        for lang in ("en", "zh"):
            with self.subTest(lang=lang):
                body = self.cli("render.py", "--tasks", str(tasks), "--lang", lang)
                self.assertIn(f"https://github.com/{PROJECT}/issues/632", body)
                self.assertIn(f"/{PROJECT}/blob/dev/docs/contributing/roadmap/tasks.toml", body)
                self.assertNotIn("tc-mb/llama.cpp-omni", body)
                self.assertNotIn("/blob/master/", body)
        self.assertFalse(self.log.exists())
        github = self.cli("render.py", "--github", "--tasks", str(tasks))
        self.assertIn(f"/{PROJECT}/issues/632", github)
        self.assertEqual(json.loads(self.log.read_text())[:5], ["issue", "view", "632", "--repo", PROJECT])

    def test_dry_runs_and_repo_override(self):
        for repo, opts in [(PROJECT, []), ("example/fork", ["--repo", "example/fork"])]:
            with self.subTest(repo=repo):
                self.log.unlink(missing_ok=True)
                body = self.cli("render.py", *opts)
                self.assertIn(f"https://github.com/{repo}/blob/", body)
                if opts:
                    self.assertNotIn(PROJECT, body)
                preview = self.cli("sync-issue.py", *opts)
                self.assertIn("Dry run only", preview)
                self.assertIn(f"https://github.com/{repo}/blob/", preview)
                self.assertIn("Dry run only", self.cli("apply-labels.py", *opts))
                requests = [json.loads(line) for line in self.log.read_text().splitlines()]
                self.assertEqual(requests[-1][:2], ["api", f"repos/{repo}/labels?per_page=100"])
                self.assertEqual(requests[-2][:2], ["issue", "list"])
                for args in requests[:-1]:
                    self.assertEqual(args[args.index("--repo") + 1], repo)


if __name__ == "__main__":
    unittest.main()
