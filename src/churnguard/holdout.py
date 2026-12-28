"""
The recent evaluation set: new customers that neither model was trained on.

After a change in the population, the fixed test data describes customers who
no longer look like today's: in the simulated shock, a challenger trained on
the first shocked month and the pre-shock champion both score F1 0.627 on it,
while on the next, unseen month the challenger scores 0.696 and the champion
0.654 (means over three simulations). So when the loop retrains, part of the
new data is held out: the challenger is not trained on it, and the gate
compares both models on these same customers (see promotion.py).

The held-out rows are only held out for that one decision: once ingested,
they are part of the training data of every later model.
"""

import hashlib
import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from churnguard.preprocessing import TARGET_COLUMN

logger = logging.getLogger(__name__)


def split_recent(new_data: pd.DataFrame, fraction: float, min_rows: int, seed: int = 0) -> pd.DataFrame | None:
    """
    Hold out a stratified share of the new (cleaned) data.

    Returns:
        The held-out rows, or None when they would be fewer than min_rows or
        have a single class: F1 on so few customers is mostly noise, and the
        gate then uses the test data alone.
    """
    size = int(len(new_data) * fraction)
    target = new_data[TARGET_COLUMN]
    if size < min_rows or target.nunique() < 2 or target.value_counts().min() < 2:
        logger.warning(
            "Not enough new data to hold out %d customers (%d new rows): the gate uses the test data only",
            min_rows,
            len(new_data),
        )
        return None
    _, held_out = train_test_split(new_data, test_size=size, stratify=target, random_state=seed)
    logger.info("Holding out %d of %d new customers to judge the challenger", len(held_out), len(new_data))
    return held_out.sort_index()


# Surnames are encoded by their sorted order in the data being cleaned (see
# preprocessing.encode_categoricals), so the same customer gets another code
# once merged with other files. The model does not use them.
NOT_COMPARED = ["Surname"]


def without(data: pd.DataFrame, rows: pd.DataFrame | None) -> pd.DataFrame:
    """The rows of data that are not in rows (both cleaned), compared on every column but the surname."""
    if rows is None or rows.empty:
        return data
    columns = [c for c in rows.columns if c not in NOT_COMPARED]
    marked = data[columns].merge(rows[columns].drop_duplicates(), how="left", indicator=True)
    return data[(marked["_merge"] == "left_only").to_numpy()]


def fingerprint(data: pd.DataFrame) -> str:
    """SHA-256 of a DataFrame's content, to trace exactly which rows a model saw."""
    return hashlib.sha256(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes()).hexdigest()
