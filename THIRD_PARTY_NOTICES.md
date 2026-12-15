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
| SDCPP / ggml vendored tree | MIT and see below | [vendor/sdcpp-hexagon/LICENSE](vendor/sdcpp-hexagon/LICENSE) |

### Vendored SDCPP tree

`vendor/sdcpp-hexagon/` bundles additional components with their own terms.
Consult the `LICENSE` / `COPYING` / `LICENSE.md` file inside each bundled
directory before redistribution:

- `vendor/sdcpp-hexagon/ggml/LICENSE` — MIT
- `vendor/sdcpp-hexagon/ggml/src/ggml-cuda/sageattention/LICENSE`
- `vendor/sdcpp-hexagon/thirdparty/oniguruma/COPYING` — BSD-2-Clause
- `vendor/sdcpp-hexagon/thirdparty/utf8proc/LICENSE.md` — MIT and Unicode data licenses
- `vendor/sdcpp-hexagon/thirdparty/LICENSE.darts_clone.txt` — BSD-3-Clause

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
