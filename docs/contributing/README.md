# Contributing to MobiInfer-Android

MobiInfer-Android runs language and multimodal models on Android devices.
Start with the [README](../../README.md) and the [contribution guidelines](../../CONTRIBUTING.md).
Check the [task list](roadmap/tasks.toml) and related issues before starting work.

---

## Where to start

**Find a task**

- [Community task list](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Aroadmap)
  - the roadmap, grouped by difficulty. **Start here.**
- [Good first issues](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  - small and newcomer-safe
- [Help wanted](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
  - we would like a hand with these
- [Open research areas](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22research+%F0%9F%94%AC%22)
  - problems where we do not have an answer yet

**Or browse by area**

| Area | What it covers | Issues |
|------|----------------|--------|
| Vision | Vision encoder, image slicing, preprocessing | [vision](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Avision) |
| Audio | Audio encoder, streaming audio input | [audio](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Aaudio) |
| TTS | Speech synthesis, voice cloning, prompt cache | [tts](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Atts) |
| Full-duplex | Scheduling, interruption, context management | [duplex](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Aduplex) |
| Server | HTTP API, streaming endpoints | [server](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Aserver) |
| Model | Architectures, new module support | [model](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Amodel) |
| Backends | ggml operators and hardware paths | [ggml](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Aggml) |
| Conversion | Model conversion and quantization | [conversion](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3Aconversion) |

**Or by difficulty**

[easy](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22difficulty%3A+easy%22) -
[medium](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22difficulty%3A+medium%22) -
[hard](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22difficulty%3A+hard%22) -
[expert](https://github.com/IPADS-SAI/Mobiinfer-Android/issues?q=is%3Aissue+is%3Aopen+label%3A%22difficulty%3A+expert%22)

---

## How to claim a task

1. **Comment on the issue** linked from the task, saying how you plan to approach it.
2. A maintainer assigns it to you.
3. Open a pull request and link it in that issue.

**Please talk to us before writing code.** For anything above `easy`, we would
much rather agree on the approach first than review a large pull request that
went the wrong way.

Tasks are released if there is no pull request or draft pull request within
14 days of claiming. That is not a penalty - it just keeps tasks from being
parked. If you are stuck, say so and we will help break it down.

---

## Where to talk

Use [GitHub issues](https://github.com/IPADS-SAI/Mobiinfer-Android/issues)
to claim tasks, discuss designs and record decisions. If a discussion starts
elsewhere, summarize the outcome in the related issue.

---

## Difficulty levels

All four levels mean the same thing everywhere in this repo. The line between
`hard` and `expert` is the useful one: `hard` work has a known path, `expert`
work does not.

| Level | What it means |
|-------|---------------|
| Easy | One file, no architecture knowledge needed, you can verify it locally. |
| Medium | You need to understand one submodule. Touches 2-3 files. May need a model run to verify. |
| Hard | Large but understood work: a port, a restructure, or offloading to an existing backend. Weeks of effort, but no invention required. |
| Expert | Original development. The approach is not known yet, so it needs design work and probably a written proposal before any code. Real risk of a dead end. |

`easy` does not automatically mean newcomer-safe. Tasks that are both are
additionally labelled `good first issue`.

For anything at `hard` or `expert`, please talk to a maintainer before starting -
on `expert` items the approach itself is usually still an open question.

---

## Other ways to help

- **Answer questions.** Many open issues are deployment questions. A good answer
  is a real contribution.
- **Improve the docs.** If something confused you, it will confuse the next
  person too.
- **Report bugs with a reproduction.** See the issue templates.

---

## For maintainers

The task list is generated. Do not edit the roadmap issue description by hand -
it is overwritten on the next sync.

- Spec and schema: [`docs/contributing/roadmap/README.md`](roadmap/README.md)
- Task data: [`docs/contributing/roadmap/tasks.toml`](roadmap/tasks.toml)
- Label definitions: [`docs/contributing/roadmap/labels.toml`](roadmap/labels.toml)

```bash
python3 scripts/roadmap/render.py --check          # validate
python3 scripts/roadmap/render.py --out /tmp/body.md
python3 scripts/roadmap/apply-labels.py            # dry run
python3 scripts/roadmap/sync-issue.py              # dry run
```

All three scripts are dry-run by default and require an explicit `--apply` to
write to GitHub.
