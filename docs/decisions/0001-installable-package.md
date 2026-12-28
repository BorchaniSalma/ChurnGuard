# 0001. Make the pipeline an installable package with a src layout

**Status:** accepted (step 1)

## Context

The pipeline was eleven scripts at the repository root. Each one read `config.json`
when imported and used paths relative to the current folder, so they only worked
when run from the root, and the tests had to `chdir` there. Imports between scripts
(`from scoring import ...`) only worked because they were in the same folder.

## Decision

Move the code to `src/churnguard/` and make it a package that `uv sync` installs.
Functions take their paths as arguments; only the command line reads the settings.

## Alternatives

- **Keep the flat scripts** and fix the import-time config reads. Smaller change,
  but MLflow, FastAPI and Prefect (steps 4 to 6) all import the pipeline as a
  library, which needs a package.
- **A package at the root (`churnguard/` without `src/`).** Simpler, but Python then
  imports the folder instead of the installed package, so tests can pass locally
  while the installed package is broken. The src layout makes tests use what is
  installed.

## Consequences

- Any folder can be used, which the tests do with temporary folders.
- `pyproject.toml` declares the package (hatchling) and the `churnguard` command.
- Contributors run `uv sync` once; `uv run` or the activated environment does the rest.
