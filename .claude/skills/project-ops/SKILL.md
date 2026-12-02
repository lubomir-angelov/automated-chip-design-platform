---
name: project-ops
description: Use when writing or checking Dockerfiles, Docker Compose services, Makefile targets, or Bash automation. Covers health checks, diagnostics, ShellCheck, and safe local operations.
---

## Docker and Make

- Use Docker as the default orchestrator and prefer Compose for local multi-service workflows. Keep build contexts narrow. Declare ports, volumes, environment variables, and health checks explicitly. Prefer portable paths and document necessary host-specific paths.
- Give services that others depend on meaningful health checks. If startup order depends on readiness, express that dependency in Compose. Document required environment variable names and update `.env.example` with names only.
- Make repeatable operations available through existing Makefile targets. Use clear, composable names. Keep the default target, `make test`, `make lint`, and `make check` safe to run against existing data. Give destructive resets their own explicit target and follow the shared approval rule.

## Bash

- Use Bash for shell orchestration. Where its failure semantics fit, use `set -Eeuo pipefail`. Validate required arguments and handle expected nonzero statuses deliberately.
- Quote expansions such as `"${input_path}"`. Validate arguments before use. Prefer descriptive long options and short, composable functions. Return data on stdout, diagnostics on stderr, and a nonzero exit status for failure.
- Keep tracing off when credentials may be involved. If tracing is already on, use `set +x` before reading or expanding a secret. Isolate secret retrieval and creation from ordinary command construction.

## Verify the affected surface

| Change | Check |
| --- | --- |
| Bash script | Run `bash -n path/to/script.sh` and `shellcheck path/to/script.sh` where available. Exercise the affected argument or failure path. |
| Compose definition | Run `docker compose config --quiet` to validate the effective configuration without displaying interpolated values. |
| Running Compose service | Use `docker compose ps` and, when needed, inspect `docker compose logs --tail=100` for the affected service. Redact sensitive details before sharing output. |
| Make target | Inspect its prerequisites and recipe, then exercise the relevant safe target. |
