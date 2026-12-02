# Engineering rules

This is a Python-first setup. Follow the repository's declared stack, versions, structure, and naming. The project may include FastAPI services, Docker Compose, Make, Bash, and silicon photonics workflows: PDK and GDS layout, simulation and design optimization, device measurement and calibration, and ML on design or measurement data. Apply the relevant rules to the work at hand.

## Every change

- Inspect the real entry point, its callers, and tests before editing. Make the smallest readable change to the existing implementation. Large rewrites need an explicit request. Handle routine work in the current session. Involve a specialist when requested or when an independent check will resolve a specific risk.
- Keep observable behavior stable during cleanup. Preserve public interfaces, stored data compatibility, meaningful errors, and scientific units unless the task changes them. Keep domain, persistence, model, and UI/CLI concerns decoupled. Add focused tests for non-trivial behavior.
- Prioritize correctness, then reproducibility, maintainability, clear diagnostics, minimal dependencies, performance, and finally convenience. Measure performance optimizations or explain their basis.
- Prefer the standard library and existing dependencies. Justify a new dependency by its concrete benefit and declare it in the owning project's existing manifest. Retain the project's tooling.
- For Python changes, use Google-style docstrings, precise types, and operationally useful logging. Run the relevant Ruff lint, format check, mypy, and behavior tests. Prefer existing Make or CI targets and report actual results.
- Redact secrets and private URLs from logs, examples, tests, comments, generated files, and reports. Keep credentials, private keys, tokens, cookies, passwords, production values, and real `.env` files out of version control. Treat foundry PDK files and design rules under NDA, unreleased layouts, wafer and measurement data, and unpublished research as sensitive unless the user says otherwise.
- Obtain explicit approval before destructive operations, expensive training, or full-dataset processing. Examples include `git reset`, `git clean`, `rm -rf`, `docker compose down -v`, `make reset-db`, and resetting, dropping, or truncating a database. Explain the target and impact. Existing explicit authorization for that operation is sufficient.
- Be concise and direct. Give actionable diagnostics and material assumptions. For suggested edits, show separate diff hunks with about three context lines unless the user requests the full file. Spell out security or destructive consequences plainly.
- Finish implementation work with the numbered report in `.claude/skills/agent-report/SKILL.md`. For questions and read-only reviews, use the requested answer format.

## Task-specific instructions

Use the matching skills for the parts of the task you touch. In Claude Code invoke the skill by name. An agent reading this file directly can open `.claude/skills/<name>/SKILL.md`.

| Task | Skill |
| --- | --- |
| Implement or simplify code, or prepare a behavior-preserving refactor | `clean-code`, `tidy-first` |
| Choose an object boundary or Python representation | `oop-design`, `python-style` |
| Change Python dependencies or application configuration | `python-style` |
| Change FastAPI routes, data access, or database migrations | `api-and-storage` |
| Change Docker Compose, Bash scripts, or Make targets | `project-ops` |
| Integrate a PDK, or change layer maps, parametric cells, GDS layout, or DRC/LVS checks | `pdk-layout` |
| Change mode, FDTD, EME, or circuit simulation, sweeps, surrogate models, or design optimization | `photonic-simulation` |
| Change instrument control, measurement sweeps, calibration, parameter extraction, or ML on measurement data | `device-characterization` |
| Run Python checks or produce an implementation report | `python-checks`, `agent-report` |
