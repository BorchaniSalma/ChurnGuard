"""
Ingestion: merge the CSV batches in the source folder into one clean dataset.
"""

import logging
from pathlib import Path

import pandas as pd

from churnguard.artifacts import MERGED_DATA, read_ingested_record, write_ingested_record
from churnguard.contract import validate_batch
from churnguard.preprocessing import clean_dataset

logger = logging.getLogger(__name__)


def ingest(source_dir: Path, output_dir: Path) -> list[str]:
    """
    Merge every CSV in source_dir into output_dir/finaldata.csv.

    Rows are concatenated, duplicates removed and categorical columns
    encoded (see preprocessing.clean_dataset). The names of the files used
    are recorded in output_dir/ingestedfiles.txt.

    Every file is checked against the data contract (see contract.py).
    Empty files are skipped. A file that cannot be parsed, or breaks the
    contract, stops ingestion with an error: training on partial or wrong
    data without noticing is worse.

    Args:
        source_dir: Folder containing the source CSV files.
        output_dir: Folder for finaldata.csv and ingestedfiles.txt.

    Returns:
        Names of the ingested files, sorted.

    Raises:
        DataContractError: If a file breaks the data contract.
        ValueError: If there is no data to ingest.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames, ingested = [], []
    # Sorted so that the merged file is the same on every platform
    for path in sorted(source_dir.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        if df.empty:
            logger.warning("Skipping empty file: %s", path)
            continue
        frames.append(validate_batch(df, path.name))
        ingested.append(path.name)

    if not frames:
        raise ValueError(f"No data to ingest in {source_dir}")

    output_file = output_dir / MERGED_DATA
    clean_dataset(frames).to_csv(output_file, index=False)
    write_ingested_record(ingested, output_dir)
    logger.info("Merged %d files into %s", len(ingested), output_file)
    return ingested


def find_new_files(source_dir: Path, *records: Path) -> list[str]:
    """
    List the CSV files in source_dir that are in none of the given records.

    Args:
        source_dir: Folder where new data files arrive.
        records: File records, such as the deployed model's
            ingestedfiles.txt and checkedfiles.txt.

    Returns:
        Sorted names of the new CSV files.
    """
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        return []
    seen = set().union(*(read_ingested_record(record) for record in records))
    return sorted(p.name for p in source_dir.glob("*.csv") if p.name not in seen)
