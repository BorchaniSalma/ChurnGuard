"""
The files the pipeline writes, and helpers to read and write them.

Keeping the file names in one place means a rename cannot leave one step
looking for a file that another step no longer writes.
"""

import json
import pickle
from pathlib import Path

from sklearn.base import BaseEstimator

MODEL_FILE = "bettertrainedmodel.pkl"
SCORE_FILE = "latestscore.txt"
INGESTED_RECORD = "ingestedfiles.txt"
MERGED_DATA = "finaldata.csv"
PROFILE_FILE = "reference_profile.json"
CHECKED_RECORD = "checkedfiles.txt"


def save_model(model: BaseEstimator, folder: Path) -> Path:
    """Pickle a model into folder and return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / MODEL_FILE
    with path.open("wb") as f:
        pickle.dump(model, f)
    return path


def load_model(folder: Path) -> BaseEstimator:
    """Load the model pickled in folder. Only load models this pipeline wrote."""
    with (Path(folder) / MODEL_FILE).open("rb") as f:
        return pickle.load(f)  # noqa: S301 - our own artifact, never user input


def write_score(score: float, folder: Path) -> Path:
    """Write a model's F1 score next to it."""
    path = Path(folder) / SCORE_FILE
    path.write_text(str(score))
    return path


def read_score(folder: Path) -> float:
    """Read the F1 score stored in folder."""
    return float((Path(folder) / SCORE_FILE).read_text())


def write_ingested_record(file_names: list[str], folder: Path) -> Path:
    """Record which source files the data in folder was built from."""
    path = Path(folder) / INGESTED_RECORD
    path.write_text("".join(f"{name}\n" for name in file_names))
    return path


def read_ingested_record(path: Path) -> set[str]:
    """Names in a file record (ingested or checked); empty if it does not exist."""
    path = Path(path)
    return set(path.read_text().split()) if path.exists() else set()


def add_to_record(file_names: list[str], path: Path) -> None:
    """Append file names to a record, creating it if needed."""
    with Path(path).open("a") as f:
        f.writelines(f"{name}\n" for name in file_names)


def save_profile(profile: dict, folder: Path) -> Path:
    """Save the profile of a model's training data next to the model."""
    path = Path(folder) / PROFILE_FILE
    path.write_text(json.dumps(profile, indent=1))
    return path


def load_profile(folder: Path) -> dict:
    """Load the training-data profile stored in folder."""
    return json.loads((Path(folder) / PROFILE_FILE).read_text())
