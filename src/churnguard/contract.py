"""
The data contract: what a batch of customer data must look like.

Every file is checked against it before it is used, so a bad file is
rejected with a clear report instead of silently becoming a bad model.
The ranges come from the reference data, with a margin. The API's request
model (schemas.py) uses the same ranges, so a customer the API accepts is one
ingestion would accept too.
"""

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

from churnguard.preprocessing import CATEGORY_ORDER, TARGET_COLUMN

BINARY = Check.isin([0, 1])

# Inclusive ranges of the numeric features
CREDIT_SCORE = (300, 900)
AGE = (18, 100)
TENURE = (0, 50)
NUM_OF_PRODUCTS = (1, 10)

CUSTOMER_SCHEMA = pa.DataFrameSchema(
    {
        "RowNumber": Column(int, Check.ge(1)),
        "CustomerId": Column(int, Check.ge(1), unique=True),
        "Surname": Column(str),
        "CreditScore": Column(int, Check.in_range(*CREDIT_SCORE)),
        "Geography": Column(str, Check.isin(CATEGORY_ORDER["Geography"])),
        "Gender": Column(str, Check.isin(CATEGORY_ORDER["Gender"])),
        "Age": Column(int, Check.in_range(*AGE)),
        "Tenure": Column(int, Check.in_range(*TENURE)),
        "Balance": Column(float, Check.ge(0)),
        "NumOfProducts": Column(int, Check.in_range(*NUM_OF_PRODUCTS)),
        "HasCrCard": Column(int, BINARY),
        "IsActiveMember": Column(int, BINARY),
        "EstimatedSalary": Column(float, Check.gt(0)),
        TARGET_COLUMN: Column(int, BINARY),
    },
    strict=True,  # an unexpected column would otherwise become a model feature
    coerce=True,  # "30.0" in a CSV is still a valid age
    name="customer batch",
)


class DataContractError(ValueError):
    """A file does not respect the data contract."""


def validate_batch(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Check a batch of raw customer data against the contract.

    Every problem is collected before failing (lazy validation), so one run
    lists all of them.

    Args:
        df: Raw data, as read from the CSV file.
        source: Name of the file, used in the error message.

    Returns:
        The data with the contract's types applied.

    Raises:
        DataContractError: With one line per broken rule, the number of rows
            concerned and a few example values.
    """
    try:
        return CUSTOMER_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        raise DataContractError(f"{source} breaks the data contract:\n{_describe(e.failure_cases)}") from None


# Pandera's names for table-level problems, in plain words
_TABLE_CHECKS = {
    "column_in_dataframe": "missing column",
    "column_in_schema": "unexpected column",
}


def _describe(failures: pd.DataFrame) -> str:
    lines = []
    for (column, check), group in failures.groupby(["column", "check"], dropna=False, sort=False):
        examples = ", ".join(map(str, group["failure_case"].drop_duplicates().head(3)))
        if check in _TABLE_CHECKS:
            lines.append(f"  - {_TABLE_CHECKS[check]}: {examples}")
        else:
            lines.append(f"  - column {column}: {check} ({len(group)} rows; e.g. {examples})")
    return "\n".join(lines)
