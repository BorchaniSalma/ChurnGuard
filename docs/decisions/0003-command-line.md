# 0003. One churnguard command with a sub-command per step (Typer)

**Status:** accepted (step 1)

## Context

Each step was run with `python <script>.py`, and the monitoring loop ran some steps
as subprocesses. There was no single entry point, and no `--help`.

## Decision

A `churnguard` command, built with Typer, with one sub-command per lifecycle step:
`ingest`, `train`, `score`, `deploy`, `monitor`, `report`, `diagnose`, `serve` and
`api-report`. Logging is configured once, by the command.

## Alternatives

- **argparse** (standard library): no dependency, but more code for sub-commands,
  help and tests.
- **Click**: what Typer is built on; Typer reads the options from type hints, so
  the code stays shorter.
- **A Makefile**: convenient, but not available on Windows and not testable.

## Consequences

- Every step can be run, scripted and tested the same way (Typer's `CliRunner`).
- Cron, Docker and Prefect call the same command (`churnguard monitor`).
- Heavy libraries are imported inside each sub-command, so `churnguard --help` is fast.
