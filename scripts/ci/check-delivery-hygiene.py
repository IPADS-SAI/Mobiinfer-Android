#!/usr/bin/env python3
"""Check the commit and working-tree hygiene of a proposed delivery."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


# Let Git distinguish actual trailers from examples in a commit body.
COMMIT_FORMAT = "%s%x00%B%x00%P%x00%an <%ae>%x00%(trailers:key=Signed-off-by,valueonly,separator=%x00)"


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
        record = _git(repo, "show", "-s", f"--format={COMMIT_FORMAT}", sha)
        subject, body, parents, author, *signoffs = record.rstrip("\n").split("\0")
        is_merge = len(parents.split()) > 1

        if subject == "chore(agent): baseline":
            violations.append(f"{sha[:12]} contains the local baseline commit")
        if is_merge and re.search(r"agent/mobi-", body, re.IGNORECASE):
            violations.append(f"{sha[:12]} is a merge commit carrying an agent/mobi-* branch")
        if not is_merge and author not in signoffs:
            violations.append(f"{sha[:12]} is missing a Signed-off-by trailer matching the author")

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
