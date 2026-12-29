#!/usr/bin/env bash
# Publish the stable APK update manifest without checking out the OTA branch.
set -euo pipefail

remote=${1:?GitCode remote required}
manifest=${2:?update manifest required}
ref=refs/heads/ota

blob=$(git hash-object -w -- "$manifest")
remote_ref=$(git ls-remote "$remote" "$ref")
parent=${remote_ref%%[[:space:]]*}
parents=()
if [[ -n "$parent" ]]; then
    git fetch --no-tags "$remote" "$ref"
    if [[ "$(git rev-parse "$parent:update.json" 2>/dev/null || true)" == "$blob" ]]; then
        exit 0
    fi
    parents=(-p "$parent")
fi

tree=$(printf '100644 blob %s\tupdate.json\n' "$blob" | git mktree)
author=$(git var GIT_AUTHOR_IDENT | sed -E 's/ [0-9]+ [+-][0-9]{4}$//')
commit=$(git commit-tree "$tree" "${parents[@]}" -m 'Publish Android update manifest' -m "Signed-off-by: $author")
git push --force-with-lease="$ref:$parent" "$remote" "$commit:$ref"
