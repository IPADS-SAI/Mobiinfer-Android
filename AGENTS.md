# Contributing to MobiInfer Android

**We welcome AI-assisted and fully AI-generated contributions.** Contributors and authorized AI agents are welcome to propose changes, edit the project, write and run tests, commit code, push branches, and open or update pull requests. This includes fixes, features, documentation, and code review.

We evaluate every contribution on its usefulness, correctness, and maintainability. There is no minimum share of human-written code. The contributor who submits or authorizes a change takes responsibility for it and helps address review feedback.

## Working on a change

- Check existing issues and pull requests for related work. Keep the change focused and explain the problem it solves.
- Follow the contributor's instructions and the repository's permissions. Authorization to submit a PR covers the commits and branch pushes needed to prepare and revise it. Merging still requires authorization and the usual repository checks.
- Review the diff, run relevant tests, and report what passed, failed, or could not be tested. Distinguish host tests from device validation.
- Briefly describe substantial AI involvement in the PR. Routine autocomplete needs no disclosure.
- Respect other contributors' work. Avoid duplicate submissions and keep credentials, private data, and build artifacts out of commits.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution process. The [archived upstream instructions](AGENTS.llama.cpp.md) are historical context.

## Experimental Changes and Records

- Do not commit experimental reports, benchmark logs/results, or research notes. Keep them in local artifacts; normal user-facing documentation should describe supported behavior and configuration, not experiment history.
- Keep speculative optimizations such as adaptive prefetch and ready-expert execution off `main` until end-to-end benefit is demonstrated and the contributor explicitly approves their inclusion. Retain them on experiment branches instead.

## DCO Sign-off Requirement

Every commit **must** include a `Signed-off-by` trailer matching the author identity:

```
Signed-off-by: <name> <email>
```

- `format.signOff = true` is set at repo level — `git commit` auto-appends the trailer using the committer's identity
- Author email and Signed-off-by email **must match**
- Merge commits and automated PR merges are exempt
- AI agents must **not** generate commits without signoff

## Useful Resources

To conserve context space, load these resources as needed:

- [CONTRIBUTING.md](CONTRIBUTING.md)
- [Existing issues](https://github.com/IPADS-SAI/Mobiinfer-Android/issues) and [Existing PRs](https://github.com/IPADS-SAI/Mobiinfer-Android/pulls) - always search here first
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if user asks to implement a new feature, be sure that it falls inside server's scope defined in this documentation)
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model's output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detect model-specific features
- [Jinja engine](common/jinja/README.md)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)
- [Negative results & hardware invariants](docs/mobiinfer-negative-results.md) - verified dead ends, falsified hypotheses, and hard engine/HTP/UFS invariants
