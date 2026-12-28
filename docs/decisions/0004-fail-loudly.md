# 0004. Steps that change production fail loudly

**Status:** accepted (step 1)

## Context

Several steps caught every exception, logged it and went on:

- deployment logged a missing score file and still copied the model, which is how
  a new model went live with the old model's score;
- ingestion logged a file it could not read and trained on the rest;
- the API answered 400 ("your request is wrong") for any error, including its own.

In a scheduled job nobody reads the logs until something breaks, so these errors
stayed invisible.

## Decision

- Deployment checks that every file exists before copying any, and raises if one
  is missing (all or nothing).
- Ingestion raises on a file it cannot parse, and when there is no data at all.
  Empty files are still skipped with a warning.
- The API answers 400 only when the request itself is wrong; other errors are 500.

## Consequences

- A broken run stops with an error and a non-zero exit code, which cron, CI and
  Prefect (step 6) all report, instead of leaving production in a mixed state.
- The data contract in step 2 will make ingestion errors more precise (which file,
  which column, which rule).
