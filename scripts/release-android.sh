#!/usr/bin/env bash
#
# Release MobiInfer-Android end to end:
#
#   1. build the signed release APK (or reuse --apk)
#   2. verify versionCode / versionName and the v2+v3 signature
#   3. enforce the MobiInfer-Android-v<versionName>.apk name
#   4. pin the release tag to the build commit on each enabled host
#   5. create the GitCode release and upload the APK + SHA256SUMS, and
#      mirror the same assets + update.json to the GitHub release
#      (enabled by default when pushing; pass --no-github to opt out)
#   6. publish update.json (GitCode -> mirror -> GitHub) with fail-closed
#      dual-channel mirror validation for both release and debug channels
#
# The App reads update.json from the endpoint baked into the build (see the
# updateManifestUrl property in app/build.gradle.kts) at most once a day and
# installs the first mirror whose bytes match sha256 and whose signer matches
# the installed app.
#
# Usage:
#   scripts/release-android.sh --tag v1.0.0 [options]
#
# Options:
#   --tag <tag>            Release tag (default: v<versionName>)
#   --apk <path>           Use an existing release APK instead of building
#   --debug-apk <path>     Use an existing debug APK instead of building
#                          (implies --with-debug)
#   --from-apk <path>      Optional previous release APK for binary delta patch
#   --from-debug-apk <p>   Optional previous debug APK for binary delta patch
#   --notes-file <path>    Chinese release notes (default: generated one-liner)
#   --notes-en-file <path> English release notes for update.json notes.en
#                          (default: falls back to notes.zh)
#   --min-supported <code> versionCode below which the update is mandatory
#   --prerelease           Mark the GitCode/GitHub release as a pre-release
#   --no-build             Do not run gradle (requires --apk / --debug-apk or
#                          fresh build outputs)
#   --with-debug           Also publish the "debug" channel (builds debug APK
#                          unless --debug-apk or --no-build is set)
#   --no-github            Skip creating/updating the GitHub release and
#                          uploading APKs + update.json there (enabled by
#                          default when pushing)
#   --with-github          Enable creating/updating the GitHub release and
#                          uploading release + debug APKs + update.json there
#                          (default when pushing; kept for compatibility)
#   --replace              Re-upload assets when the release already exists
#                          (refused by default: published versions are immutable)
#   --no-verify            Skip the post-publish download/checksum checks
#   --no-push              Do not create/push the tag, touch GitCode/GitHub,
#                          or publish update.json (implies --no-github unless
#                          --with-github, and skips static-host mirror unless
#                          explicitly enabled)
#   --no-chengdu           Do not upload the APK / update.json to Chengdu
#   --no-mirror-apk        Omit static-host APK URLs from update.json and skip
#                          uploading APKs to the static host (still deploys
#                          update.json when static-host deploy is active)
#   --chengdu              Publish to Chengdu even together with --no-push
#   --allow-dirty          Tag HEAD even if the working tree has changes
#   --allow-unpinned-cert  Skip the CERT_SHA256 signer-identity check
#
# Environment overrides:
#   GITCODE_REPO, GITCODE_REMOTE, CHENGDU_HOST, CHENGDU_WEBROOT, PUBLIC_BASE,
#   GITHUB_REPO, CERT_SHA256, ANDROID_HOME
#
# Per-machine values belong in scripts/release.local.env (gitignored); see
# scripts/release.local.env.example. GITHUB_REPO defaults to the `origin`
# remote when unset.
#
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
APP_DIR="$ROOT/Android-App/MobiInfer-Android"
GRADLE_FILE="$APP_DIR/app/build.gradle.kts"
DIST="$APP_DIR/app/build/release-dist"

if [[ -f "$ROOT/scripts/release.local.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    . "$ROOT/scripts/release.local.env"
    set +a
fi

GITCODE_REPO=${GITCODE_REPO:-}
GITCODE_REMOTE=${GITCODE_REMOTE:-gitcode}
GITHUB_REPO=${GITHUB_REPO:-}
CHENGDU_HOST=${CHENGDU_HOST:-}
CHENGDU_WEBROOT=${CHENGDU_WEBROOT:-}
PUBLIC_BASE=${PUBLIC_BASE:-}
CERT_SHA256=${CERT_SHA256:-}

. "$ROOT/scripts/release-tag-guard.sh"
if [[ -z "$GITHUB_REPO" ]]; then
    GITHUB_REPO=$(github_release_repo "$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)")
fi

TAG=""
APK=""
DEBUG_APK_SRC=""
FROM_APK=""
FROM_DEBUG_APK=""
NOTES_FILE=""
NOTES_EN_FILE=""
MIN_SUPPORTED=0
DO_BUILD=1
DO_DEBUG_BUILD=1
DO_PUSH=1
DO_CHENGDU=1
DO_MIRROR_APK=1
CHENGDU_EXPLICIT=0
ALLOW_DIRTY=0
PRERELEASE=0
REPLACE=0
VERIFY=1
DO_DEBUG=0
DO_GITHUB=1
GITHUB_EXPLICIT=0
ALLOW_UNPINNED=0

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
log() { printf '\n== %s\n' "$*"; }

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

size_of() { stat -c%s "$1" 2>/dev/null || stat -f%z "$1"; }

usage() {
    awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)           TAG=${2:?}; shift 2 ;;
        --apk)           APK=${2:?}; DO_BUILD=0; shift 2 ;;
        --debug-apk)     DEBUG_APK_SRC=${2:?}; DO_DEBUG=1; DO_DEBUG_BUILD=0; shift 2 ;;
        --from-apk)      FROM_APK=${2:?}; shift 2 ;;
        --from-debug-apk) FROM_DEBUG_APK=${2:?}; shift 2 ;;
        --notes-file)    NOTES_FILE=${2:?}; shift 2 ;;
        --notes-en-file) NOTES_EN_FILE=${2:?}; shift 2 ;;
        --min-supported) MIN_SUPPORTED=${2:?}; shift 2 ;;
        --prerelease)    PRERELEASE=1; shift ;;
        --no-build)      DO_BUILD=0; DO_DEBUG_BUILD=0; shift ;;
        --no-push)
            DO_PUSH=0
            (( CHENGDU_EXPLICIT )) || DO_CHENGDU=0
            (( GITHUB_EXPLICIT )) || DO_GITHUB=0
            shift
            ;;
        --no-chengdu)    DO_CHENGDU=0; shift ;;
        --no-mirror-apk) DO_MIRROR_APK=0; shift ;;
        --chengdu)       DO_CHENGDU=1; CHENGDU_EXPLICIT=1; shift ;;
        --allow-dirty)   ALLOW_DIRTY=1; shift ;;
        --allow-unpinned-cert) ALLOW_UNPINNED=1; shift ;;
        --replace)       REPLACE=1; shift ;;
        --no-verify)     VERIFY=0; shift ;;
        --with-debug)    DO_DEBUG=1; shift ;;
        --no-github)     DO_GITHUB=0; GITHUB_EXPLICIT=0; shift ;;
        --with-github)   DO_GITHUB=1; GITHUB_EXPLICIT=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               die "unknown option: $1 (try --help)" ;;
    esac
done

if (( DO_CHENGDU )) && [[ -z "$PUBLIC_BASE" ]]; then
    die "PUBLIC_BASE is unset; copy scripts/release.local.env.example to scripts/release.local.env"
fi
if [[ -n "$NOTES_FILE" && ! -f "$NOTES_FILE" ]]; then
    die "notes file not found: $NOTES_FILE"
fi
if [[ -n "$NOTES_EN_FILE" && ! -f "$NOTES_EN_FILE" ]]; then
    die "English notes file not found: $NOTES_EN_FILE"
fi
if [[ -n "$APK" && ! -f "$APK" ]]; then
    die "APK not found: $APK"
fi
if [[ -n "$DEBUG_APK_SRC" && ! -f "$DEBUG_APK_SRC" ]]; then
    die "debug APK not found: $DEBUG_APK_SRC"
fi
if [[ -n "$FROM_APK" && ! -f "$FROM_APK" ]]; then
    die "previous release APK not found: $FROM_APK"
fi
if [[ -n "$FROM_DEBUG_APK" && ! -f "$FROM_DEBUG_APK" ]]; then
    die "previous debug APK not found: $FROM_DEBUG_APK"
fi
if (( DO_PUSH )) && [[ -z "$GITCODE_REPO" ]]; then
    die "GITCODE_REPO is unset (scripts/release.local.env)"
fi
if (( DO_GITHUB )); then
    (( DO_PUSH )) || die "--with-github requires pushing (drop --no-push)"
    [[ -n "$GITHUB_REPO" ]] || die "GITHUB_REPO is unset and origin is not a GitHub remote (pass --no-github to skip GitHub release)"
    command -v gh >/dev/null || die "GitHub release publishing needs the gh CLI (install gh or pass --no-github)"
fi
if (( DO_CHENGDU )); then
    [[ -n "$CHENGDU_HOST" ]] || die "CHENGDU_HOST is unset (scripts/release.local.env)"
    [[ -n "$CHENGDU_WEBROOT" ]] || die "CHENGDU_WEBROOT is unset (scripts/release.local.env)"
fi
if [[ -z "$CERT_SHA256" ]] && (( ! ALLOW_UNPINNED )); then
    die "CERT_SHA256 is unset; pin the release certificate or pass --allow-unpinned-cert"
fi

[[ -f "$GRADLE_FILE" ]] || die "missing $GRADLE_FILE"

VERSION_CODE=$(sed -nE 's/^[[:space:]]*versionCode = ([0-9]+).*/\1/p' "$GRADLE_FILE" | head -1)
VERSION_NAME=$(sed -nE 's/^[[:space:]]*versionName = "([^"]+)".*/\1/p' "$GRADLE_FILE" | head -1)
[[ -n "$VERSION_CODE" && -n "$VERSION_NAME" ]] || die "cannot read version from $GRADLE_FILE"
TAG=${TAG:-v$VERSION_NAME}

log "release $TAG ($VERSION_NAME, versionCode $VERSION_CODE)"

# ---------------------------------------------------------------- build / verify

if (( ! ALLOW_DIRTY )) && {
        ! git -C "$ROOT" diff --quiet || ! git -C "$ROOT" diff --cached --quiet
    }; then
    die "working tree is dirty; commit or stash first (or pass --allow-dirty)"
fi

if (( DO_PUSH )); then
    BUILD_COMMIT=$(git -C "$ROOT" rev-parse HEAD)
fi

if (( DO_BUILD )); then
    log "building :app:assembleRelease"
    # Keep the Gradle user home at its default: the release signing
    # properties live in ~/.gradle/gradle.properties and are only visible there.
    ( cd "$APP_DIR" && ./gradlew :app:assembleRelease )
fi

if [[ -z "$APK" ]]; then
    APK="$APP_DIR/app/build/outputs/apk/release/app-release.apk"
    [[ -f "$APK" ]] || die "no signed APK at $APK (did gradle produce *-unsigned.apk?)"
fi
[[ -f "$APK" ]] || die "APK not found: $APK"

ANDROID_HOME=${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}
[[ -n "$ANDROID_HOME" ]] || die "ANDROID_HOME is not set"
BUILD_TOOLS=$(ls -d "$ANDROID_HOME"/build-tools/*/ 2>/dev/null \
    | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)
[[ -n "$BUILD_TOOLS" ]] || die "no build-tools under $ANDROID_HOME"
AAPT2="${BUILD_TOOLS}aapt2"
APKSIGNER="${BUILD_TOOLS}apksigner"

badging=$("$AAPT2" dump badging "$APK")
apk_code=$(sed -nE "s/.*versionCode='([0-9]+)'.*/\1/p" <<<"$badging" | head -1)
apk_name=$(sed -nE "s/.*versionName='([^']+)'.*/\1/p" <<<"$badging" | head -1)
[[ "$apk_code" == "$VERSION_CODE" ]] || die "APK versionCode $apk_code != gradle $VERSION_CODE"
[[ "$apk_name" == "$VERSION_NAME" ]] || die "APK versionName $apk_name != gradle $VERSION_NAME"

"$APKSIGNER" verify --verbose "$APK" >/dev/null 2>&1 || die "APK signature invalid"
verify_out=$("$APKSIGNER" verify --verbose "$APK" 2>/dev/null)
grep -q 'v2 scheme (APK Signature Scheme v2): true' <<<"$verify_out" || die "APK is not v2-signed"
grep -q 'v3 scheme (APK Signature Scheme v3): true' <<<"$verify_out" || die "APK is not v3-signed"

# A valid signature is not enough: it must be the key users already have,
# otherwise every installed client rejects the update.
if [[ -n "$CERT_SHA256" ]]; then
    apk_cert=$("$APKSIGNER" verify --print-certs "$APK" 2>/dev/null \
        | sed -n 's/^Signer #1 certificate SHA-256 digest: //p' | head -1)
    [[ "$apk_cert" == "$CERT_SHA256" ]] \
        || die "APK signer $apk_cert != pinned $CERT_SHA256 (wrong keystore?)"
fi

# Check the signed artifact itself, including externally supplied --apk builds:
# enforces full release library/skel completeness, Hexagon ISA e_flags, and 16 KB ELF alignment.
python3 -B "$ROOT/scripts/ci/check-apk-packaging.py" --full-release "$APK" \
    || die "release APK failed packaging/16KB/ABI validation"

mkdir -p "$DIST"
DIST_APK="$DIST/MobiInfer-Android-v$VERSION_NAME.apk"
[[ "$APK" -ef "$DIST_APK" ]] || cp -f "$APK" "$DIST_APK"
sha=$(sha256_of "$DIST_APK")
size=$(size_of "$DIST_APK")
( cd "$DIST" && printf '%s  %s\n' "$sha" "$(basename "$DIST_APK")" > SHA256SUMS )
log "APK $DIST_APK ($size bytes, sha256 $sha)"

# ---------------------------------------------------------------- tag + GitCode

if (( DO_PUSH )); then
    command -v gc >/dev/null || die "gc (GitCode CLI) not on PATH"

    prepare_release_tags "$BUILD_COMMIT"

    if [[ -z "$NOTES_FILE" ]]; then
        NOTES_FILE="$DIST/release-notes-$TAG.md"
        {
            printf '## MobiInfer-Android %s\n\n' "$TAG"
            printf -- '- versionName `%s` (versionCode %s)\n' "$VERSION_NAME" "$VERSION_CODE"
            printf -- '- 安装包：`MobiInfer-Android-v%s.apk`\n' "$VERSION_NAME"
            printf -- '- 校验：见 `SHA256SUMS`\n'
        } > "$NOTES_FILE"
    fi

    log "publishing GitCode release $TAG"
    if gc release view "$TAG" -R "$GITCODE_REPO" >/dev/null 2>&1; then
        asset_list=$(gc release view "$TAG" -R "$GITCODE_REPO" --json 2>/dev/null \
            | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
assets = data.get("assets", []) if isinstance(data, dict) else []
for a in assets:
    if a.get("id"):
        print(a.get("id"), a.get("name"))
' || true)

        if grep -q " $(basename "$DIST_APK")\$" <<<"$asset_list"; then
            if (( ! REPLACE )); then
                die "release $TAG already has $(basename "$DIST_APK"); bump versionName or pass --replace"
            fi
            log "replacing published assets (--replace)"
            while read -r asset_id asset_name; do
                [[ -n "$asset_id" ]] || continue
                case "$asset_name" in
                    MobiInfer-Android-*.apk|MobiInfer-Android-*.mpatch|SHA256SUMS)
                        gc release delete-asset "$TAG" "$asset_id" -R "$GITCODE_REPO" --yes >/dev/null
                        ;;
                esac
            done <<<"$asset_list"
        fi
    else
        create_args=(release create "$TAG" -R "$GITCODE_REPO" --title "$TAG" --notes-file "$NOTES_FILE")
        (( PRERELEASE )) && create_args+=(--prerelease)
        gc "${create_args[@]}"
    fi

    gc release upload "$TAG" "$DIST_APK" "$DIST/SHA256SUMS" -R "$GITCODE_REPO"

    if (( DO_GITHUB )); then
        log "publishing GitHub release $TAG"
        if gh release view "$TAG" -R "$GITHUB_REPO" >/dev/null 2>&1; then
            existing=$(gh release view "$TAG" -R "$GITHUB_REPO" --json assets \
                --jq '.assets[].name')
            if grep -qxF "$(basename "$DIST_APK")" <<<"$existing" && (( ! REPLACE )); then
                die "GitHub release $TAG already has $(basename "$DIST_APK"); pass --replace"
            fi
            gh release upload "$TAG" "$DIST_APK" "$DIST/SHA256SUMS" -R "$GITHUB_REPO" --clobber
        else
            create=(release create "$TAG" --verify-tag -R "$GITHUB_REPO" --title "$TAG" --notes-file "$NOTES_FILE")
            (( PRERELEASE )) && create+=(--prerelease)
            gh "${create[@]}" "$DIST_APK" "$DIST/SHA256SUMS"
        fi
    fi
fi

# ---------------------------------------------------------------- debug channel

DEBUG_SHA=""
DEBUG_SIZE=""
if (( DO_DEBUG )); then
    if (( DO_DEBUG_BUILD )); then
        log "building debug channel APK"
        ( cd "$APP_DIR" && ./gradlew :app:assembleDebug )
    fi

    src_debug=${DEBUG_APK_SRC:-$APP_DIR/app/build/outputs/apk/debug/app-debug.apk}
    [[ -f "$src_debug" ]] || die "debug APK not found: $src_debug"

    debug_badging=$("$AAPT2" dump badging "$src_debug")
    debug_code=$(sed -nE "s/.*versionCode='([0-9]+)'.*/\1/p" <<<"$debug_badging" | head -1)
    debug_name=$(sed -nE "s/.*versionName='([^']+)'.*/\1/p" <<<"$debug_badging" | head -1)
    [[ "$debug_code" == "$VERSION_CODE" ]] \
        || die "debug APK versionCode $debug_code != $VERSION_CODE"
    [[ "$debug_name" == "$VERSION_NAME-debug" ]] \
        || die "debug APK versionName $debug_name != $VERSION_NAME-debug"
    "$APKSIGNER" verify --verbose "$src_debug" >/dev/null 2>&1 \
        || die "debug APK signature invalid"
    python3 -B "$ROOT/scripts/ci/check-apk-packaging.py" --full-release "$src_debug" \
        || die "debug APK failed packaging/16KB/ABI validation"

    DEBUG_APK="$DIST/MobiInfer-Android-v$VERSION_NAME-debug.apk"
    [[ "$src_debug" -ef "$DEBUG_APK" ]] || cp -f "$src_debug" "$DEBUG_APK"
    DEBUG_SHA=$(sha256_of "$DEBUG_APK")
    DEBUG_SIZE=$(size_of "$DEBUG_APK")
    log "debug APK $DEBUG_APK ($DEBUG_SIZE bytes, sha256 $DEBUG_SHA)"

    if (( DO_PUSH )); then
        gc release upload "$TAG" "$DEBUG_APK" -R "$GITCODE_REPO"
    fi
    if (( DO_GITHUB )); then
        gh release upload "$TAG" "$DEBUG_APK" -R "$GITHUB_REPO" --clobber
    fi
fi

# ---------------------------------------------------------------- binary delta patches (optional)

REL_PATCH_FILE=""
REL_PATCH_FROM_CODE=""
REL_PATCH_FROM_SHA=""
REL_PATCH_SHA=""
REL_PATCH_SIZE=""
REL_PATCH_GITCODE_URL=""
REL_PATCH_GITHUB_URL=""
DBG_PATCH_FILE=""
DBG_PATCH_FROM_CODE=""
DBG_PATCH_FROM_SHA=""
DBG_PATCH_SHA=""
DBG_PATCH_SIZE=""
DBG_PATCH_GITCODE_URL=""
DBG_PATCH_GITHUB_URL=""

build_delta_patch() {
    local old_apk=$1 new_apk=$2 suffix=$3 prefix=$4
    local old_badging old_code old_sha patch_name patch_path patch_size patch_sha new_size
    old_badging=$("$AAPT2" dump badging "$old_apk")
    old_code=$(sed -nE "s/.*versionCode='([0-9]+)'.*/\1/p" <<<"$old_badging" | head -1)
    [[ -n "$old_code" && "$old_code" -lt "$VERSION_CODE" ]] \
        || die "delta base $old_apk versionCode ($old_code) must be < $VERSION_CODE"
    old_sha=$(sha256_of "$old_apk")
    new_size=$(size_of "$new_apk")
    patch_name="MobiInfer-Android-v$VERSION_NAME${suffix}-from-${old_code}.mpatch"
    patch_path="$DIST/$patch_name"
    log "generating delta patch $patch_name"
    python3 -B "$ROOT/scripts/make-apk-patch.py" --verify "$old_apk" "$new_apk" "$patch_path"
    patch_size=$(size_of "$patch_path")
    if (( new_size > 0 && patch_size * 100 >= new_size * 75 )); then
        log "skipping $patch_name ($patch_size B >= 75% of $new_size B full APK)"
        rm -f "$patch_path"
        return 0
    fi
    patch_sha=$(sha256_of "$patch_path")
    printf -v "${prefix}_PATCH_FILE" '%s' "$patch_path"
    printf -v "${prefix}_PATCH_FROM_CODE" '%s' "$old_code"
    printf -v "${prefix}_PATCH_FROM_SHA" '%s' "$old_sha"
    printf -v "${prefix}_PATCH_SHA" '%s' "$patch_sha"
    printf -v "${prefix}_PATCH_SIZE" '%s' "$patch_size"
}

if [[ -n "$FROM_APK" ]]; then
    build_delta_patch "$FROM_APK" "$DIST_APK" "" "REL"
    if [[ -n "$REL_PATCH_FILE" ]]; then
        if (( DO_PUSH )); then
            gc release upload "$TAG" "$REL_PATCH_FILE" -R "$GITCODE_REPO"
            [[ -n "$GITCODE_REPO" ]] && REL_PATCH_GITCODE_URL="https://gitcode.com/$GITCODE_REPO/releases/download/$TAG/$(basename "$REL_PATCH_FILE")"
        fi
        if (( DO_GITHUB )); then
            gh release upload "$TAG" "$REL_PATCH_FILE" -R "$GITHUB_REPO" --clobber
            [[ -n "$GITHUB_REPO" ]] && REL_PATCH_GITHUB_URL="https://github.com/$GITHUB_REPO/releases/download/$TAG/$(basename "$REL_PATCH_FILE")"
        fi
    fi
fi

if (( DO_DEBUG )) && [[ -n "$FROM_DEBUG_APK" ]]; then
    build_delta_patch "$FROM_DEBUG_APK" "$DEBUG_APK" "-debug" "DBG"
    if [[ -n "$DBG_PATCH_FILE" ]]; then
        if (( DO_PUSH )); then
            gc release upload "$TAG" "$DBG_PATCH_FILE" -R "$GITCODE_REPO"
            [[ -n "$GITCODE_REPO" ]] && DBG_PATCH_GITCODE_URL="https://gitcode.com/$GITCODE_REPO/releases/download/$TAG/$(basename "$DBG_PATCH_FILE")"
        fi
        if (( DO_GITHUB )); then
            gh release upload "$TAG" "$DBG_PATCH_FILE" -R "$GITHUB_REPO" --clobber
            [[ -n "$GITHUB_REPO" ]] && DBG_PATCH_GITHUB_URL="https://github.com/$GITHUB_REPO/releases/download/$TAG/$(basename "$DBG_PATCH_FILE")"
        fi
    fi
fi

# ---------------------------------------------------------------- update.json

GITCODE_URL=""
[[ -n "$GITCODE_REPO" ]] && GITCODE_URL="https://gitcode.com/$GITCODE_REPO/releases/download/$TAG/MobiInfer-Android-v$VERSION_NAME.apk"
CHENGDU_URL=""
if (( DO_CHENGDU && DO_MIRROR_APK )) && [[ -n "$PUBLIC_BASE" ]]; then
    CHENGDU_URL="$PUBLIC_BASE/apk/MobiInfer-Android-v$VERSION_NAME.apk"
fi
GITHUB_URL=""
[[ -n "$GITHUB_REPO" ]] && GITHUB_URL="https://github.com/$GITHUB_REPO/releases/download/$TAG/MobiInfer-Android-v$VERSION_NAME.apk"
GITHUB_DEBUG_URL=""
[[ -n "$GITHUB_REPO" ]] && GITHUB_DEBUG_URL="https://github.com/$GITHUB_REPO/releases/download/$TAG/MobiInfer-Android-v$VERSION_NAME-debug.apk"
GITCODE_DEBUG_URL=""
[[ -n "$GITCODE_REPO" ]] && GITCODE_DEBUG_URL="https://gitcode.com/$GITCODE_REPO/releases/download/$TAG/MobiInfer-Android-v$VERSION_NAME-debug.apk"
CHENGDU_DEBUG_URL=""
if (( DO_CHENGDU && DO_MIRROR_APK )) && [[ -n "$PUBLIC_BASE" ]]; then
    CHENGDU_DEBUG_URL="$PUBLIC_BASE/apk/MobiInfer-Android-v$VERSION_NAME-debug.apk"
fi

NOTES_ZH="MobiInfer-Android $TAG"
if [[ -n "$NOTES_FILE" && -f "$NOTES_FILE" ]]; then
    NOTES_ZH=$(sed '1{/^## /d;}' "$NOTES_FILE" | sed '/./,$!d')
fi
NOTES_EN="$NOTES_ZH"
if [[ -n "$NOTES_EN_FILE" && -f "$NOTES_EN_FILE" ]]; then
    NOTES_EN=$(sed '1{/^## /d;}' "$NOTES_EN_FILE" | sed '/./,$!d')
fi

UPDATE_JSON="$DIST/update.json"
UPDATE_JSON_TMP="$DIST/.update.json.tmp.$$"
trap 'rm -f "${UPDATE_JSON_TMP:-}"' EXIT
VERSION_CODE="$VERSION_CODE" VERSION_NAME="$VERSION_NAME" MIN_SUPPORTED="$MIN_SUPPORTED" \
SHA256="$sha" SIZE="$size" NOTES_ZH="$NOTES_ZH" NOTES_EN="$NOTES_EN" \
GITCODE_REPO="$GITCODE_REPO" GITHUB_REPO="$GITHUB_REPO" \
GITCODE_URL="$GITCODE_URL" CHENGDU_URL="$CHENGDU_URL" GITHUB_URL="$GITHUB_URL" \
DEBUG_ENABLED="$DO_DEBUG" DEBUG_SHA256="$DEBUG_SHA" DEBUG_SIZE="$DEBUG_SIZE" \
GITCODE_DEBUG_URL="$GITCODE_DEBUG_URL" CHENGDU_DEBUG_URL="$CHENGDU_DEBUG_URL" \
GITHUB_DEBUG_URL="$GITHUB_DEBUG_URL" \
REL_PATCH_FROM_CODE="$REL_PATCH_FROM_CODE" REL_PATCH_FROM_SHA="$REL_PATCH_FROM_SHA" \
REL_PATCH_SHA="$REL_PATCH_SHA" REL_PATCH_SIZE="$REL_PATCH_SIZE" \
REL_PATCH_GITCODE_URL="$REL_PATCH_GITCODE_URL" REL_PATCH_GITHUB_URL="$REL_PATCH_GITHUB_URL" \
DBG_PATCH_FROM_CODE="$DBG_PATCH_FROM_CODE" DBG_PATCH_FROM_SHA="$DBG_PATCH_FROM_SHA" \
DBG_PATCH_SHA="$DBG_PATCH_SHA" DBG_PATCH_SIZE="$DBG_PATCH_SIZE" \
DBG_PATCH_GITCODE_URL="$DBG_PATCH_GITCODE_URL" DBG_PATCH_GITHUB_URL="$DBG_PATCH_GITHUB_URL" \
python3 - > "$UPDATE_JSON_TMP" <<'PY'
import json, os, re, sys
from datetime import datetime, timezone
from urllib.parse import urlparse

env = os.environ
HEX64 = re.compile(r"^[0-9a-f]{64}$")

def validate_urls(label, urls):
    if not urls:
        raise ValueError(f"{label} must be non-empty")
    seen = set()
    for u in urls:
        parsed = urlparse(u)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"{label} contains non-HTTPS URL: {u!r}")
        if u in seen:
            raise ValueError(f"{label} contains duplicate URL: {u!r}")
        seen.add(u)

version_code = int(env["VERSION_CODE"])
version_name = env["VERSION_NAME"]
min_supported = int(env["MIN_SUPPORTED"])
sha256 = env["SHA256"]
size_bytes = int(env["SIZE"])
notes_zh = env["NOTES_ZH"]
notes_en = env["NOTES_EN"]

if version_code <= 0:
    raise ValueError(f"versionCode must be > 0, got {version_code}")
if not version_name:
    raise ValueError("versionName must be non-empty")
if min_supported < 0:
    raise ValueError(f"minSupportedVersionCode must be >= 0, got {min_supported}")
if not HEX64.match(sha256):
    raise ValueError(f"sha256 must be 64 lowercase hex chars, got {sha256!r}")
if size_bytes <= 0:
    raise ValueError(f"sizeBytes must be > 0, got {size_bytes}")
if not notes_zh.strip() or not notes_en.strip():
    raise ValueError("notes.zh and notes.en must be non-empty")

apk_urls = [u for u in (env["GITCODE_URL"], env["CHENGDU_URL"], env["GITHUB_URL"]) if u]
validate_urls("apkUrls", apk_urls)

has_dual = bool(env.get("GITCODE_REPO") and env.get("GITHUB_REPO"))
if has_dual:
    if apk_urls[0] != env["GITCODE_URL"]:
        raise ValueError(f"dual-channel invariant failed: apkUrls[0] must be GitCode, got {apk_urls!r}")
    if env["GITHUB_URL"] not in apk_urls:
        raise ValueError(f"dual-channel invariant failed: GitHub URL missing from apkUrls: {apk_urls!r}")

doc = {
    "versionCode": version_code,
    "versionName": version_name,
    "minSupportedVersionCode": min_supported,
    "apkUrls": apk_urls,
    "sha256": sha256,
    "sizeBytes": size_bytes,
    "publishedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "notes": {"zh": notes_zh, "en": notes_en},
}

def build_patch_list(prefix):
    from_code_raw = env.get(f"{prefix}_PATCH_FROM_CODE", "").strip()
    if not from_code_raw:
        return []
    from_code = int(from_code_raw)
    from_sha = env[f"{prefix}_PATCH_FROM_SHA"].strip()
    p_sha = env[f"{prefix}_PATCH_SHA"].strip()
    p_size = int(env[f"{prefix}_PATCH_SIZE"])
    p_urls = [u for u in (env.get(f"{prefix}_PATCH_GITCODE_URL", ""), env.get(f"{prefix}_PATCH_GITHUB_URL", "")) if u]
    if not p_urls and not (env.get("GITCODE_URL") or env.get("GITHUB_URL")):
        return []
    if from_code <= 0 or p_size <= 0 or not HEX64.match(from_sha) or not HEX64.match(p_sha) or not p_urls:
        raise ValueError(f"invalid {prefix} delta patch metadata")
    validate_urls(f"{prefix}.patchUrls", p_urls)
    return [{
        "fromVersionCode": from_code,
        "fromSha256": from_sha,
        "patchSha256": p_sha,
        "patchSizeBytes": p_size,
        "patchUrls": p_urls,
    }]

rel_patches = build_patch_list("REL")
if rel_patches:
    doc["patches"] = rel_patches

if env.get("DEBUG_ENABLED") == "1":
    dbg_sha = env["DEBUG_SHA256"]
    dbg_size = int(env["DEBUG_SIZE"])
    if not HEX64.match(dbg_sha):
        raise ValueError(f"debug.sha256 must be 64 lowercase hex chars, got {dbg_sha!r}")
    if dbg_size <= 0:
        raise ValueError(f"debug.sizeBytes must be > 0, got {dbg_size}")
    dbg_urls = [u for u in (env["GITCODE_DEBUG_URL"], env["CHENGDU_DEBUG_URL"], env["GITHUB_DEBUG_URL"]) if u]
    validate_urls("debug.apkUrls", dbg_urls)
    if has_dual:
        if dbg_urls[0] != env["GITCODE_DEBUG_URL"]:
            raise ValueError(f"dual-channel invariant failed: debug.apkUrls[0] must be GitCode, got {dbg_urls!r}")
        if env["GITHUB_DEBUG_URL"] not in dbg_urls:
            raise ValueError(f"dual-channel invariant failed: GitHub URL missing from debug.apkUrls: {dbg_urls!r}")
    rel_hosts = [urlparse(u).netloc for u in apk_urls]
    dbg_hosts = [urlparse(u).netloc for u in dbg_urls]
    if dbg_hosts != rel_hosts:
        raise ValueError(f"mirror order mismatch: apkUrls hosts {rel_hosts!r} != debug.apkUrls hosts {dbg_hosts!r}")
    doc["debug"] = {
        "versionCode": version_code,
        "versionName": version_name + "-debug",
        "apkUrls": dbg_urls,
        "sha256": dbg_sha,
        "sizeBytes": dbg_size,
    }
    dbg_patches = build_patch_list("DBG")
    if dbg_patches:
        doc["debug"]["patches"] = dbg_patches

json.dump(doc, sys.stdout, ensure_ascii=False, indent=2)
print()
PY
mv -f "$UPDATE_JSON_TMP" "$UPDATE_JSON"

log "update.json"
cat "$UPDATE_JSON"

if (( DO_GITHUB && DO_PUSH )); then
    log "uploading update.json to GitHub release $TAG"
    gh release upload "$TAG" "$UPDATE_JSON" -R "$GITHUB_REPO" --clobber
fi

# ---------------------------------------------------------------- Chengdu

if (( DO_CHENGDU )); then
    log "deploying to $CHENGDU_HOST"
    scp_opts=(-F "${HOME}/.ssh/config" -o BatchMode=yes)
    if (( DO_MIRROR_APK )); then
        ssh "${scp_opts[@]}" "$CHENGDU_HOST" "mkdir -p '$CHENGDU_WEBROOT/apk'"
        scp "${scp_opts[@]}" "$DIST_APK" "$DIST/SHA256SUMS" \
            "$CHENGDU_HOST:$CHENGDU_WEBROOT/apk/"
        if (( DO_DEBUG )); then
            scp "${scp_opts[@]}" "$DEBUG_APK" "$CHENGDU_HOST:$CHENGDU_WEBROOT/apk/"
        fi
    else
        ssh "${scp_opts[@]}" "$CHENGDU_HOST" "mkdir -p '$CHENGDU_WEBROOT'"
    fi
    scp "${scp_opts[@]}" "$UPDATE_JSON" "$CHENGDU_HOST:$CHENGDU_WEBROOT/update.json"

    if (( DO_MIRROR_APK )); then
        remote_sha=$(ssh "${scp_opts[@]}" "$CHENGDU_HOST" \
            "sha256sum '$CHENGDU_WEBROOT/apk/$(basename "$DIST_APK")'" | cut -d' ' -f1)
        [[ "$remote_sha" == "$sha" ]] || die "uploaded APK hash mismatch on $CHENGDU_HOST"
        if (( DO_DEBUG )); then
            remote_dbg_sha=$(ssh "${scp_opts[@]}" "$CHENGDU_HOST" \
                "sha256sum '$CHENGDU_WEBROOT/apk/$(basename "$DEBUG_APK")'" | cut -d' ' -f1)
            [[ "$remote_dbg_sha" == "$DEBUG_SHA" ]] || die "uploaded debug APK hash mismatch on $CHENGDU_HOST"
        fi
        log "mirror APK hash verified"
    fi
fi

# ---------------------------------------------------------------- verify public URLs

if (( VERIFY )); then
    log "verifying public URLs"
    verify_sha() {
        local url=$1 expected=${2:-$sha} tmp got
        tmp=$(mktemp)
        if ! curl -fsSL --max-time 300 -o "$tmp" "$url"; then
            rm -f "$tmp"
            die "cannot download $url"
        fi
        got=$(sha256_of "$tmp")
        rm -f "$tmp"
        [[ "$got" == "$expected" ]] || die "sha256 mismatch: $url"
        log "ok $url"
    }

    if (( DO_PUSH )) && [[ -n "$GITCODE_URL" ]]; then
        verify_sha "$GITCODE_URL"
        if (( DO_DEBUG )); then
            verify_sha "$GITCODE_DEBUG_URL" "$DEBUG_SHA"
        fi
        [[ -n "$REL_PATCH_GITCODE_URL" ]] && verify_sha "$REL_PATCH_GITCODE_URL" "$REL_PATCH_SHA"
        [[ -n "$DBG_PATCH_GITCODE_URL" ]] && verify_sha "$DBG_PATCH_GITCODE_URL" "$DBG_PATCH_SHA"
    fi
    if (( DO_GITHUB )) && [[ -n "$GITHUB_URL" ]]; then
        verify_sha "$GITHUB_URL"
        if (( DO_DEBUG )); then
            verify_sha "$GITHUB_DEBUG_URL" "$DEBUG_SHA"
        fi
        [[ -n "$REL_PATCH_GITHUB_URL" ]] && verify_sha "$REL_PATCH_GITHUB_URL" "$REL_PATCH_SHA"
        [[ -n "$DBG_PATCH_GITHUB_URL" ]] && verify_sha "$DBG_PATCH_GITHUB_URL" "$DBG_PATCH_SHA"
        gh_manifest_url="https://github.com/$GITHUB_REPO/releases/download/$TAG/update.json"
        gh_manifest_code=$(curl -fsSL --max-time 30 "$gh_manifest_url" \
            | python3 -c 'import json, sys; print(json.load(sys.stdin)["versionCode"])')
        [[ "$gh_manifest_code" == "$VERSION_CODE" ]] \
            || die "GitHub update.json advertises $gh_manifest_code, expected $VERSION_CODE"
        log "ok $gh_manifest_url"
    fi
    if (( DO_CHENGDU )); then
        if (( DO_MIRROR_APK )); then
            verify_sha "$CHENGDU_URL"
            if (( DO_DEBUG )); then
                verify_sha "$CHENGDU_DEBUG_URL" "$DEBUG_SHA"
            fi
        fi
        manifest_code=$(curl -fsS --max-time 30 "$PUBLIC_BASE/update.json" \
            | python3 -c 'import json, sys; print(json.load(sys.stdin)["versionCode"])')
        [[ "$manifest_code" == "$VERSION_CODE" ]] \
            || die "update.json advertises $manifest_code, expected $VERSION_CODE"
        log "ok $PUBLIC_BASE/update.json"
    fi

    if [[ -n "$GITHUB_URL" ]] && (( DO_PUSH || DO_CHENGDU )) \
        && ! curl -fsSIL --max-time 30 "$GITHUB_URL" >/dev/null 2>&1; then
        log "note: GitHub fallback not published yet ($GITHUB_URL)"
    fi
fi

log "done"
[[ -n "$GITCODE_URL" ]] && printf '  APK      %s\n' "$GITCODE_URL"
[[ -n "$GITHUB_URL" ]]  && printf '  GitHub   %s\n' "$GITHUB_URL"
[[ -n "$PUBLIC_BASE" ]] && printf '  manifest %s/update.json\n' "$PUBLIC_BASE"
printf '  local    %s\n' "$DIST_APK"
