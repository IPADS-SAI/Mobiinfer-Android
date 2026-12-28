# Linux Terminal runtime

On arm64 devices running Android 8 and later, users can enable an optional Alpine Linux shell from Model Configuration. The first installation needs a network connection. Commands run locally without root, a model or an external terminal.

## Build

From `Android-App/MobiInfer-Android`, run `./gradlew :app:prepareDebugLinuxShell` or build the APK as usual. Gradle registers the assets and native files separately for each variant. Use Python 3.9 or newer and the same Android NDK as the app. Only the Python standard library is needed.

A normal online build populates the Gradle user cache. To prepare the Linux inputs ahead of an offline build, run the following on the build host with the same Gradle user home.

```sh
python3 tools/linux-shell/prepare.py --fetch-only \
    --cache "${GRADLE_USER_HOME:-$HOME/.gradle}/caches/mobi-linux-shell"
./gradlew --offline :app:prepareDebugLinuxShell
```

The other Android dependencies must already be in the Gradle cache for offline builds. Every input is verified against its pinned SHA-256 before unpacking. If the cache contains a corrupt file, remove the single file named in the error and repeat the download.

The build compiles the launcher, PRoot, the guest loader and talloc with the NDK. Android extracts them under `nativeLibraryDir` at install time. The launcher and PRoot are separate programs packaged with a `.so` suffix so Android can install them. The app never loads them with JNI. The guest loader is a static PIE with no interpreter or runtime relocations. PRoot uses a stub offset relative to the entry point at runtime.

## Download sources

The phone downloads only the upstream Alpine minirootfs after the user turns on the switch. The build host fetches all three inputs to compile the native programs and generate the signed image index. Outside mainland China, both use the original sources directly.

| File | Sources for mainland China | Original source |
|---|---|---|
| Alpine minirootfs | Huawei Cloud and Alibaba Cloud Alpine mirrors | Alpine CDN |
| PRoot source | [GitCode](https://gitcode.com/YYDH2121/MobiInfer-Android/releases/download/deps-proot-5.1.107.106/proot-5.1.107.106.zip) and upstream | Termux on GitHub |
| talloc source | Huawei Cloud and Alibaba Cloud Gentoo distfiles | Samba |

The mainland route probes both endpoints in parallel, downloads one copy at a time and falls back on network or verification failures. Alpine and talloc have their upstream source as a final fallback. The phone checks its system time zone against the app updater’s mainland list. The user interface language has no effect. No location permission or IP lookup is required. The build defaults to the host time zone. Override it for remote builds by setting `MOBI_LINUX_REGION=cn` or `MOBI_LINUX_REGION=global` before running Gradle or the Python helper.

## Runtime and data

* The app APK carries the expected length, SHA-256 and version in `assets/linux-shell/image.properties`. The build reads the verified tar archive and records paths, file ranges, modes and relative link targets in `image.tsv`. Only the instrumentation APK contains an offline image fixture.
* Opening the screen never starts an image download. Enabling the terminal fetches the 4.05 MB image if needed. Turning the switch off or leaving the screen during a download cancels it. A successful install is reusable offline, including after turning the switch off and on.
* The installer verifies the complete compressed image before reading the indexed byte ranges. It writes regular files to a private staging directory outside Android backups, creates symlinks last and publishes by atomic rename. A new image version needs explicit installation.
* Each run starts `/bin/sh -c` in `/workspace`. A separate private directory supplies both the working directory and `HOME`. Keep documents there. A new image version gets a fresh system directory. Clearing app data or uninstalling the app also removes the workspace.
* The shell is non-interactive. Stdin is closed. The terminal combines stdout and stderr, drains the pipe even after its display limit and reports the exit code. Manual commands run for up to 60 seconds. Stop and leaving the screen cancel the command. Rotation keeps the current job.
* PRoot translates filesystem paths and simulates a root user inside Alpine. It shares the app UID and the Android kernel. It provides **no security boundary** for untrusted code. Only run commands you trust. The activity is private and ignores incoming commands. The optional `linux_shell` handler is bound only to the in-app chat coordinator. No Intent, HTTP API or external MCP endpoint can invoke the handler.
* The terminal switch controls installation. The separate Agent switch starts off, requires an installed image and persists for that image only. Normal mode shows the decoded command for each decision. The additional danger switch requires a warning and grants automatic approval only for terminal calls until the process exits or access is revoked. Changing a grant invalidates pending calls and cancels any running Agent job. The normal manual approval stays independent.
* Manual and Agent calls are mutually exclusive. The chat tool uses the remaining turn budget (up to 45 seconds) and returns a bounded, untrusted output envelope. Raw commands and output are excluded from the tool trace. The regular chat model can see and quote the result.
* The base image includes BusyBox and Alpine's package manager. It does not include Bash, Python or Git. Network services, DNS resolution and package installation depend on the device and environment.

## Upstream inputs and distribution

| Component | Input | License information in the APK |
|---|---|---|
| [Termux PRoot 5.1.107.106](https://github.com/termux/proot/tree/v5.1.107.106) | Source archive, compiled as a separate process with its loader | GPL-2.0-or-later in `PRoot-COPYING.txt` |
| [Samba talloc 2.4.3](https://www.samba.org/ftp/talloc/talloc-2.4.3.tar.gz) | Source archive, built as a shared library with `replace.h` for Android | LGPL-3.0-or-later in `talloc-LICENSE.txt` |
| [Alpine 3.25.1](https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/aarch64/) | Official aarch64 minirootfs | Per-package versions, licenses and pinned aports recipes in `sources.txt` |

The notices, source URLs and hashes are under `assets/linux-shell/`. The Alpine package database is retained under `/lib/apk/db/installed`. When distributing binaries, include the applicable notices and provide the corresponding sources, patches and build instructions for the exact packaged versions. Preserve these files with each release. Use the inventory to locate the matching package recipes and upstream sources.

When changing a pinned archive, check the upstream release and hash, review the package and license inventory, and verify the loader symbols. Bump the image revision in `prepare.py` if changing the installed image without changing the Alpine version. Update the displayed download size and verify the mirrored bytes whenever the image changes. Do not check build outputs or the download cache into Git.

## Tests

```sh
python3 -B -m unittest discover -s tools/linux-shell
./gradlew :app:testDebugUnitTest --tests 'com.mobiinfer.demo.Linux*'
./gradlew :app:connectedDebugAndroidTest \
    -Pandroid.testInstrumentationRunnerArguments.class=com.mobiinfer.demo.LinuxShellActivityTest
```

Use a dedicated arm64 Android 8+ test device for instrumentation. The device tests verify the offline fixture against the same pinned hash, toggle the terminal, start the packaged programs, run real pipelines, check files across runs, cancel a job with a child process, and exercise manual approval and screen changes.

The device suite also drives the Agent switches, checks both choices in the command dialog, verifies automatic execution and checks cancellation during revocation. It feeds deterministic tool calls to the same chat coordinator that handles model output.

For a check with a real model, use a dedicated test installation with a tool-capable model. In the manual terminal, write a fresh random number to `/workspace/agent-proof.txt`. Enable Agent access and ask the chat model to run `cat agent-proof.txt` and return the number. Keep the number out of the prompt. Check the displayed command, approve it and verify the tool trace and the answer. Repeat with a different number in danger mode. Expect no confirmation. Restart the app process and check that Agent access remains on, automatic approval is off and disabling the terminal revokes both.
