# Third-Party Notices

MobiInfer-Android is distributed under the Apache License 2.0 plus additional
terms for commercial use — see [LICENSE](LICENSE).

This repository is a fork of, and builds on, the open-source components listed
below. Those components remain under their own licenses. The Apache License 2.0
(and the additional commercial-use terms in `LICENSE`) apply only to the
original work of this repository's copyright holder, `Copyright 2026 Erhu Feng`,
and do not alter, restrict, or revoke the license grants of any third-party
component.

The full text of each license is stored under [`licenses/`](licenses/) or
alongside the component it covers.

---

## Inference engine

| Component | Upstream | License | License text |
|---|---|---|---|
| llama.cpp | https://github.com/ggml-org/llama.cpp | MIT | [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp) |
| llama.cpp-omni | https://github.com/OpenBMB/llama.cpp-omni | MIT | [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp) |
| ggml | https://github.com/ggml-org/ggml | MIT | [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp) |

The engine at the root of this repository (`src/`, `ggml/`, `common/`, `tools/`,
`examples/`) is derived from llama.cpp and llama.cpp-omni. The MIT license
requires the copyright and permission notices to be retained in all copies; they
are reproduced in full in [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp).

    Copyright (c) 2023-2026 The ggml authors

## Vendored libraries

| Component | License | License text |
|---|---|---|
| cpp-httplib | MIT | [vendor/cpp-httplib/LICENSE](vendor/cpp-httplib/LICENSE) |
| nlohmann/json | MIT | [licenses/LICENSE-jsonhpp](licenses/LICENSE-jsonhpp) |
| libcurl | curl (MIT-like) | [licenses/LICENSE-curl](licenses/LICENSE-curl) |
| linenoise | BSD-2-Clause | [licenses/LICENSE-linenoise](licenses/LICENSE-linenoise) |
| stable-diffusion.cpp / image ggml (submodule + patches) | MIT and see below | [third_party/stable-diffusion.cpp/LICENSE](third_party/stable-diffusion.cpp/LICENSE) |

### Image-engine submodule (`third_party/stable-diffusion.cpp`)

`third_party/stable-diffusion.cpp/` pins upstream `leejet/stable-diffusion.cpp`
(which in turn pins `leejet/ggml` under its `ggml/` gitlink) and is patched at
build time from [`patches/sdcpp/`](patches/sdcpp/) into an isolated build copy.
Initialize both levels with:

```bash
git submodule sync -- third_party/stable-diffusion.cpp
git submodule update --init --checkout -- third_party/stable-diffusion.cpp
git -C third_party/stable-diffusion.cpp submodule sync -- ggml
git -C third_party/stable-diffusion.cpp submodule update --init --checkout -- ggml
```

The submodule tree bundles additional components with their own terms. Consult
the `LICENSE` / `COPYING` / `LICENSE.md` file inside each directory before
redistribution:

- `third_party/stable-diffusion.cpp/ggml/LICENSE` — MIT
- `third_party/stable-diffusion.cpp/ggml/src/ggml-cuda/sageattention/LICENSE`
- `third_party/stable-diffusion.cpp/thirdparty/oniguruma/COPYING` — BSD-2-Clause
- `third_party/stable-diffusion.cpp/thirdparty/utf8proc/LICENSE.md` — MIT and Unicode data licenses
- `third_party/stable-diffusion.cpp/thirdparty/LICENSE.darts_clone.txt` — BSD-3-Clause

Offline source bundles must include the verified prepared `src/` tree (output
of `tools/imagegen/prepare-sdcpp`), its `READY` metadata, and these license
texts.

## Python tooling

| Component | License | License text |
|---|---|---|
| gguf-py | MIT | [gguf-py/LICENSE](gguf-py/LICENSE) |

## Android application

`Android-App/` carries its own license file at
[Android-App/LICENSE](Android-App/LICENSE), which points back to this file for
third-party attributions.

---

## Model weights

Model weights (GGUF / mmproj / CoreML and similar) are not distributed with this
repository. They are downloaded at runtime and are governed by the terms of
their respective publishers. They are not covered by the license of this
repository.
