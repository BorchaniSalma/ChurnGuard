# 0002. Typed settings with pydantic-settings, a TOML file and environment variables

**Status:** accepted (step 1)

## Context

`config.json` held the folder paths. It was read by every script at import, a typo
in a key raised a `KeyError` only when that script ran, and the only way to change
a value was to edit the file. Docker and CI (steps 5 and 6) configure applications
with environment variables.

## Decision

A `Settings` class (pydantic-settings) in `config.py`. Each value comes from, in
order: arguments to `Settings(...)`, `CHURNGUARD_*` environment variables,
`churnguard.toml`, then the defaults in the class. Unknown keys are an error.

## Alternatives

- **Keep JSON**: no comments allowed, and still untyped.
- **YAML (with Hydra or OmegaConf)**: powerful for experiment configs, but an
  extra dependency and more than this project needs today. Can be added for
  model hyperparameters later.
- **Only environment variables**: fine for Docker, inconvenient for local runs.

## Consequences

- Paths are `Path` objects, checked when the settings load.
- `CHURNGUARD_MODEL_DIR=/tmp/x churnguard train` works without editing a file,
  and the tests use the same mechanism.
- TOML is the format Python already uses for `pyproject.toml`, and it allows comments.
