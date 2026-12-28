# Design decisions

Short records of the main choices: the context, what was decided, the alternatives,
and what it costs. They follow the
[Architecture Decision Record](https://adr.github.io/) format. A decision is never
edited after it is merged; a new record replaces it instead.

| # | Decision | Step |
|---|---|---|
| [0001](0001-installable-package.md) | Make the pipeline an installable package with a src layout | 1 |
| [0002](0002-typed-settings.md) | Typed settings with pydantic-settings, a TOML file and environment variables | 1 |
| [0003](0003-command-line.md) | One `churnguard` command with a sub-command per step (Typer) | 1 |
| [0004](0004-fail-loudly.md) | Steps that change production fail loudly instead of logging and going on | 1 |
