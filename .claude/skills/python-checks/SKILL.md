---
name: python-checks
description: Run Python verification before reporting a change or when asked to check lint, formatting, types, or tests. Diagnose Ruff and mypy findings in the project's environment.
---

Read the affected package's CI commands, Make targets, and config. Work from the same directory and environment as CI. If tools are pinned, use those versions. In a monorepo, use the scope of each affected package and include typed callers when an interface changed.

| Check | Command when the repository has no equivalent target |
| --- | --- |
| Lint | `python -m ruff check .` |
| Formatting (read-only) | `python -m ruff format --check .` |
| Types | `python -m mypy` when targets are configured. Otherwise pass the actual package path, e.g. `python -m mypy src/my_package`. |
| Behavior | Run the existing test for the changed path, then the required suite. For a pytest project the full command is `python -m pytest`. |

Use `python -m compileall src` when relevant to the change or required by CI. Substitute the actual package directory in a flat-layout project. Review `git diff` and the staged diff or new files when applicable, so the review covers the whole proposed change.

For a check-only request, leave source and configuration untouched. For an implementation task, fix findings introduced by the change and rerun affected checks. Apply requested formatting to touched paths. Trace a type error to its source, narrow the value or correct the contract, and keep a justified suppression local with its error code. Confirm baseline failures before classifying them as pre-existing.

Report each command and its actual outcome. Record scope, failing locations, and the smallest supported correction. Report a missing tool, dependency, or test data with the exact check it prevented. A successful scoped check supports claims about that scope only.

When setting up a new Python project, use the [example tool configuration](assets/pyproject.toml.example) and [tested tool pins](assets/requirements-quality.txt). Merge the relevant sections into existing config only when tooling setup is in scope. Set the target Python version to the project's supported minimum.
