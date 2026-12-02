---
name: python-style
description: Apply Google Python style when writing or reviewing Python APIs, names, imports, annotations, docstrings, logging, dependencies, and runtime configuration.
---

Follow PEP 8 and the Zen of Python. Use the repository's formatter and supported Python version. For a new project, use four-space indentation and an 80-column formatting target. For other languages use the applicable Google guide alongside the project's tool configuration.

- Use module names and functions in `snake_case`, classes in `CapWords`, and module constants in `UPPER_SNAKE_CASE`. Include units where they disambiguate a value, e.g. `wavelength_nm`.
- Group standard-library, third-party, and local imports. Prefer importing modules when this helps the reader locate a symbol.
- Type parameters and return values at public boundaries. Use a collection interface matching the operations performed. Preserve `None` in the type when absence is valid. Validate untrusted input before using it as a narrower type.
- Give public modules, classes, and functions a useful docstring. Start with one sentence. Use Google-style `Args:`, `Returns:` or `Yields:`, and `Raises:` when they clarify the contract. Document units, ranges, ownership, side effects, or domain errors where relevant. Keep types in the annotations.
- Use comments for rationale, assumptions, or a numerical limitation that code cannot express. A comment explaining why ordering matters is more valuable than one restating a sort.
- Raise an explicit exception with an actionable diagnostic when an operation cannot fulfill its contract. Preserve the underlying cause when translating an error.
- Log at the boundary that can act on a failure. Follow the project's structured logging conventions. Use a module logger and lazy formatting. Record operation and non-sensitive identifiers. Use `logger.exception(...)` in a handler when a traceback will help, and avoid logging the same failure at each stack frame. Leave logging configuration to the application entry point.

## Dependencies and runtime configuration

- Use built-ins, the standard library, and installed project dependencies first. Declare any justified addition in the owning `pyproject.toml`, `requirements.txt`, or service-specific requirements file, following the existing pinning convention. Keep runtime dependencies explicit. Suggest Poetry, `python-dotenv`, or similar tooling only when already used or explicitly requested.
- Prefer explicit environment variables for runtime settings and safe local defaults. Validate required configuration at startup and fail with the missing setting's name. Keep secret values outside the source tree. Put only variable names or empty assignments in `.env.example` when adding required environment variables.
- Isolate secret retrieval and creation from application logic. Report configuration failures using names and safe context. Never include secret values in a diagnostic.

[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) · [Google style guides by language](https://google.github.io/styleguide/)
