"""
Reporting: plot the confusion matrix of a model on the test data.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn import metrics  # noqa: E402

from churnguard.artifacts import load_model  # noqa: E402
from churnguard.preprocessing import clean_dataset, split_features_target  # noqa: E402

logger = logging.getLogger(__name__)

CONFUSION_MATRIX_FILE = "confusionmatrix.png"


def save_confusion_matrix(model_dir: Path, test_data: Path, output_dir: Path) -> Path:
    """
    Plot the confusion matrix of the model in model_dir on test_data.

    Returns:
        Path of the saved image (output_dir/confusionmatrix.png).
    """
    X, y = split_features_target(clean_dataset(pd.read_csv(test_data)))
    matrix = metrics.confusion_matrix(y, load_model(model_dir).predict(X))

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix")

    path = Path(output_dir) / CONFUSION_MATRIX_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", path)
    return path
