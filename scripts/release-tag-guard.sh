# Sourced by release-android.sh with errexit and pipefail enabled.
github_release_repo() {
    local url=${1%/}
    url=${url%.git}
    case "$url" in
        https://github.com/*|ssh://git@github.com/*) url=${url#*github.com/} ;;
        git@github.com:*) url=${url#git@github.com:} ;;
        *) return 0 ;;
    esac
    if [[ "$url" =~ ^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ ]]; then
        printf '%s\n' "$url"
    fi
}

# Missing tags are allowed only during preflight. Never treat a network
# failure as a missing tag, or compare an annotated tag object to a commit.
release_remote_commit() {
    local remote=$1 ref="refs/tags/$2" refs
    refs=$(git -C "$ROOT" ls-remote "$remote" "$ref" "$ref^{}") || return 1
    awk -v ref="$ref" '$2 == ref {tag=$1} $2 == ref "^{}" {peeled=$1}
        END {print peeled ? peeled : tag}' <<<"$refs"
}

prepare_release_tags() {
    local commit=$1 ref="refs/tags/$TAG" github_url="" github_sha="" gitcode_sha
    git check-ref-format "$ref" || die "Invalid tag name"
    [[ "$TAG" != -* ]] || die "Invalid tag name"
    [[ "$(git -C "$ROOT" rev-parse HEAD)" == "$commit" ]] || die "HEAD changed during build"
    if git -C "$ROOT" show-ref --verify --quiet "$ref"; then
        [[ "$(git -C "$ROOT" rev-parse "$ref^{commit}")" == "$commit" ]] ||
            die "Local tag $TAG does not match $commit"
    fi

    gitcode_sha=$(release_remote_commit "$GITCODE_REMOTE" "$TAG") || die "Cannot read GitCode tags"
    [[ -z "$gitcode_sha" || "$gitcode_sha" == "$commit" ]] || die "GitCode tag $TAG does not match $commit"
    if (( DO_GITHUB )); then
        github_url="https://github.com/$GITHUB_REPO.git"
        github_sha=$(release_remote_commit "$github_url" "$TAG") || die "Cannot read GitHub tags"
        [[ -z "$github_sha" || "$github_sha" == "$commit" ]] || die "GitHub tag $TAG does not match $commit"
        if [[ -z "$github_sha" ]]; then
            # Never upload an unpublished local commit as a side effect of tagging.
            gh api "repos/$GITHUB_REPO/git/commits/$commit" --silent || die "Commit unavailable on GitHub"
        fi
    fi
    if ! git -C "$ROOT" show-ref --verify --quiet "$ref"; then
        git -C "$ROOT" tag -a "$TAG" "$commit" -m "$TAG"
    fi
    if (( DO_GITHUB )); then
        if [[ -z "$github_sha" ]]; then
            git -C "$ROOT" push "$github_url" "$ref:$ref" || die "GitHub tag push failed"
        fi
        [[ "$(release_remote_commit "$github_url" "$TAG")" == "$commit" ]] ||
            die "Cannot confirm GitHub tag $TAG at $commit"
    fi
    if [[ -z "$gitcode_sha" ]]; then
        git -C "$ROOT" push "$GITCODE_REMOTE" "$ref:$ref"
    fi
    [[ "$(release_remote_commit "$GITCODE_REMOTE" "$TAG")" == "$commit" ]] ||
        die "Cannot confirm GitCode tag $TAG at $commit"
}
