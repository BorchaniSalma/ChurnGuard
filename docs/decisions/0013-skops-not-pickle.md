# 0013. Save models with skops and a reviewed list of types, not pickle

**Status:** accepted (step 4)

## Context

Models were saved with pickle. Loading a pickle runs whatever code the file
contains, so anyone who can replace a model file can run code on the machine
that loads it. With a registry, models are files in an artifact store that
other people and services can write to.

MLflow 3 saves scikit-learn models with skops by default. skops rebuilds the
object from a description of it and refuses any type that is not trusted. Our
model needs nine types that skops does not trust by default.

## Decision

Keep skops, and pass the nine types explicitly (`TRUSTED_TYPES` in
`registry.py`), after reviewing them: scikit-learn's own classes for the tree
predictor of gradient boosting, threshold tuning (`_CurveScorer`, `f1_score`,
`StratifiedKFold`), metadata routing, and `functools.partial`.

A test builds both model kinds and fails if they need a type that is not on the
list, so a scikit-learn update cannot silently widen what is trusted: someone
has to review the new type and add it.

## Alternatives

- **Pickle or cloudpickle** (`serialization_format="pickle"`): one line, no
  list to maintain, and the risk described above.
- **Trust every type in the file** (`skops.io.get_untrusted_types` passed
  straight back): the same as pickle, with extra steps.
- **ONNX:** a safe, portable format, but converting the threshold-tuning
  wrapper and native categorical support is not straightforward, and the model
  would no longer be a scikit-learn object for SHAP (phase 2).

## Consequences

- Loading a tampered model file fails instead of running code, for every type
  except those listed.
- The tree predictor does not check its node indices, so a crafted file could
  still make it read out of bounds. It is trusted because every model comes
  from our own training runs; this is written next to the list.
- The list may need an update when scikit-learn changes; the test says when.
