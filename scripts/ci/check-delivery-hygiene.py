#!/usr/bin/env python3
"""Check the commit and working-tree hygiene of a proposed delivery."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


DCO_RE = re.compile(r"^Signed-off-by:\s+.+\s+<[^>]+>\s*$", re.MULTILINE)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return result.stdout


def _untracked_audit_files(repo: Path) -> list[str]:
    status = _git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    found: list[str] = []
    for line in status.splitlines():
        if not line.startswith("?? "):
            continue
        name = line[3:]
        if name.startswith('"') and name.endswith('"'):
            name = name[1:-1]
        path = Path(name)
        if "docs" in path.parts and "audit" in path.name.lower() and path.suffix.lower() == ".md":
            found.append(name)
    return found


def check_delivery(repo: Path, base: str, head: str) -> list[str]:
    """Return all hygiene violations between *base* and *head*."""

    commits = [sha for sha in _git(repo, "rev-list", "--reverse", f"{base}..{head}").splitlines() if sha]
    violations: list[str] = []
    for sha in commits:
        subject = _git(repo, "show", "-s", "--format=%s", sha).strip()
        body = _git(repo, "show", "-s", "--format=%B", sha)
        parents = _git(repo, "show", "-s", "--format=%P", sha).split()

        if subject == "chore(agent): baseline":
            violations.append(f"{sha[:12]} contains the local baseline commit")
        if len(parents) > 1 and re.search(r"agent/mobi-", body, re.IGNORECASE):
            violations.append(f"{sha[:12]} is a merge commit carrying an agent/mobi-* branch")
        if len(parents) <= 1 and not DCO_RE.search(body):
            violations.append(f"{sha[:12]} is missing a Signed-off-by trailer")

    for name in _untracked_audit_files(repo):
        violations.append(f"untracked audit document is present: {name}")
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/dev", help="base revision")
    parser.add_argument("--head", default="HEAD", help="head revision")
    parser.add_argument("--repo", default=".", type=Path, help="git worktree")
    args = parser.parse_args(argv)

    try:
        violations = check_delivery(args.repo.resolve(), args.base, args.head)
    except RuntimeError as exc:
        print(f"delivery hygiene: ERROR: {exc}", file=sys.stderr)
        return 2
    if violations:
        print("delivery hygiene: FAILED", file=sys.stderr)
        for violation in violations:
            print(f"- {violation}", file=sys.stderr)
        return 1
    print(f"delivery hygiene: OK ({args.base}..{args.head})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
