"""
Data drift: has the population changed since the model was trained?

When a model is trained, it keeps a profile of its training data: for each
column, the share of rows in each bin (numeric columns, cut at the deciles)
or with each value (columns with few values). A new batch is compared to that
profile with the Population Stability Index, the usual measure in credit risk:

    PSI = sum over bins of (new share - reference share) * ln(new share / reference share)

Rule of thumb: below 0.1 the population is stable, from 0.1 to 0.25 it has
shifted, above 0.25 it has changed a lot.

Unlike the F1 score, PSI needs no labels, so it can raise the alarm before
anyone knows which customers actually left.
"""

import numpy as np
import pandas as pd

from churnguard.preprocessing import TARGET_COLUMN, split_features_target

BINS = 10
EPSILON = 1e-4  # stands in for an empty bin, so that the logarithm stays finite
UNSEEN = "unseen"  # bin for values a categorical column never had in training


def monitored_columns(cleaned: pd.DataFrame) -> pd.DataFrame:
    """The model features plus the target: what drift is measured on."""
    features, target = split_features_target(cleaned)
    return features if target is None else features.assign(**{TARGET_COLUMN: target})


def build_profile(df: pd.DataFrame) -> dict:
    """Summarise each column of df as bins (numeric) or value shares (few values)."""
    profile = {}
    for column in df.columns:
        values = df[column]
        if values.nunique() <= BINS:
            shares = values.value_counts(normalize=True).sort_index()
            profile[column] = {"values": shares.index.tolist(), "shares": shares.tolist()}
        else:
            # Inner edges only: the first and last bins are open-ended
            edges = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1)))[1:-1]
            profile[column] = {"edges": edges.tolist(), "shares": _bin_shares(values, edges).tolist()}
    return profile


def _bin_shares(values: pd.Series, inner_edges) -> np.ndarray:
    bins = np.searchsorted(inner_edges, values, side="right")
    return np.bincount(bins, minlength=len(inner_edges) + 1) / len(values)


def psi(reference_shares, new_shares) -> float:
    """Population Stability Index between two distributions over the same bins."""
    reference = np.clip(np.asarray(reference_shares, dtype=float), EPSILON, None)
    new = np.clip(np.asarray(new_shares, dtype=float), EPSILON, None)
    return float(np.sum((new - reference) * np.log(new / reference)))


def column_psi(column_profile: dict, values: pd.Series) -> float:
    """PSI of one column of a new batch against its training profile."""
    if "edges" in column_profile:
        return psi(column_profile["shares"], _bin_shares(values, column_profile["edges"]))
    known = column_profile["values"]
    shares = values.value_counts(normalize=True)
    new = [shares.get(v, 0.0) for v in known] + [shares[~shares.index.isin(known)].sum()]
    return psi([*column_profile["shares"], 0.0], new)


def data_drift(profile: dict, df: pd.DataFrame) -> dict[str, float]:
    """PSI of every profiled column present in df, highest first."""
    scores = {column: column_psi(profile[column], df[column]) for column in profile if column in df}
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
