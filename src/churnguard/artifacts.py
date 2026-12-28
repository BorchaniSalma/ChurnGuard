"""
The files the pipeline steps share, and helpers to read and write them.

Models, their scores and profiles live in the MLflow registry (registry.py);
what remains here are the ingested data and the records of which source files
were ingested or checked.
"""

from pathlib import Path

MERGED_DATA = "finaldata.csv"
INGESTED_RECORD = "ingestedfiles.txt"
CHECKED_RECORD = "checkedfiles.txt"


def write_ingested_record(file_names: list[str], folder: Path) -> Path:
    """Record which source files the data in folder was built from."""
    path = Path(folder) / INGESTED_RECORD
    path.write_text("".join(f"{name}\n" for name in file_names))
    return path


def read_record(path: Path) -> set[str]:
    """Names in a file record (ingested or checked); empty if it does not exist."""
    path = Path(path)
    return set(path.read_text().split()) if path.exists() else set()


def add_to_record(file_names: list[str], path: Path) -> None:
    """Append file names to a record, creating it if needed."""
    with Path(path).open("a") as f:
        f.writelines(f"{name}\n" for name in file_names)
