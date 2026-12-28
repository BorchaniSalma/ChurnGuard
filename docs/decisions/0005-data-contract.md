# 0005. Check every incoming file against a data contract (Pandera)

**Status:** accepted (step 2)

## Context

Ingestion read any CSV file in the source folder. Nothing checked the data
itself: a new country was silently encoded as -1, an age of 130 or a missing
column went straight into training, and an extra column would have become a
model feature.

## Decision

`contract.py` describes a valid batch with a Pandera schema: the columns and
their types, value ranges taken from the reference data with a margin, the known
countries and genders, binary flags, unique customer ids, and no unexpected
columns. Ingestion checks every file before merging it, collects every problem
(lazy validation) and stops with one line per broken rule.

## Alternatives

- **Great Expectations:** the best known option, with data docs and a UI, but
  heavy (its own project folder, contexts, stores) for one table.
- **Pydantic models per row:** good for API requests (step 5), slow and verbose
  for whole files.
- **Hand-written checks:** no dependency, but every rule and error message would
  be code to maintain.
- **Quarantine bad files instead of stopping:** keeps the loop running, and is
  what large pipelines do. Here a bad file is rare and should be looked at, so
  stopping (see [0004](0004-fail-loudly.md)) is simpler and more visible.

## Consequences

- A bad file stops the loop with a message that names the file, the column, the
  rule and example values.
- The ranges are a choice: a real customer of 101 would be rejected. Changing a
  range is a one-line, reviewed change in `contract.py`.
- The same schema can check prediction requests in step 5 (without the target).
