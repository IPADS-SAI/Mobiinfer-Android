#!/usr/bin/env bash
set -euo pipefail
. "$(dirname "$0")/release-tag-guard.sh"
die() { echo "$*" >&2; exit 1; }
for url in https://github.com/org/app/ https://github.com/org/app.git git@github.com:org/app.git ssh://git@github.com/org/app; do
    [[ "$(github_release_repo "$url")" == org/app ]]
done
[[ -z "$(github_release_repo https://other.example/org/app)" ]]

# Use only disposable local repositories, even if URL rewriting fails.
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ROOT=$tmp/src
GITCODE_REMOTE=$tmp/gitcode
GITHUB_REPO=org/app
DO_GITHUB=1
git init -q "$ROOT"
git init -q --bare "$GITCODE_REMOTE"
git init -q --bare "$tmp/github"
git -C "$ROOT" config user.name Test
git -C "$ROOT" config user.email test@example.org
git -C "$ROOT" config "url.$tmp/github.insteadOf" "https://github.com/org/app.git"
git -C "$ROOT" commit -qm old --allow-empty
old=$(git -C "$ROOT" rev-parse HEAD)
git -C "$ROOT" commit -qm new --allow-empty
commit=$(git -C "$ROOT" rev-parse HEAD)
git -C "$ROOT" push -q "$tmp/github" HEAD:refs/heads/dev
gh() {
    [[ "$*" == "api repos/org/app/git/commits/$commit --silent" ]] || die "Unexpected gh call"
    git -C "$tmp/github" cat-file -e "$commit^{commit}"
}
expect_failure() {
    if (prepare_release_tags "$1") 2>"$tmp/error"; then die "Expected tag guard failure"; fi
    grep -qF "$2" "$tmp/error" || die "Wrong failure for $TAG"
}
TAG=v1
prepare_release_tags "$commit"
prepare_release_tags "$commit"
[[ "$(release_remote_commit "$tmp/github" "$TAG")" == "$commit" ]]
[[ "$(release_remote_commit "$GITCODE_REMOTE" "$TAG")" == "$commit" ]]
[[ "$(git -C "$tmp/github" rev-parse refs/tags/v1)" == "$(git -C "$GITCODE_REMOTE" rev-parse refs/tags/v1)" ]]
TAG=v2
git -C "$tmp/github" tag "$TAG" "$old"
expect_failure "$commit" "GitHub tag"
[[ -z "$(release_remote_commit "$GITCODE_REMOTE" "$TAG")" ]]
TAG=v3
git -C "$GITCODE_REMOTE" tag "$TAG" "$old"
expect_failure "$commit" "GitCode tag"
[[ -z "$(release_remote_commit "$tmp/github" "$TAG")" ]]
TAG=v4
git -C "$ROOT" tag "$TAG" "$old"
expect_failure "$commit" "Local tag"
TAG=v5
expect_failure "$old" "HEAD changed"
GITHUB_REPO=missing/repo
expect_failure "$commit" "Cannot read GitHub tags"
DO_GITHUB=0
prepare_release_tags "$commit"
[[ -z "$(release_remote_commit "$tmp/github" "$TAG")" ]]
echo "Release tag checks passed"
