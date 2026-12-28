"""
Reporting: the confusion matrix of a model on the test data.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn import metrics  # noqa: E402

from churnguard.preprocessing import clean_dataset, split_features_target  # noqa: E402

logger = logging.getLogger(__name__)

CONFUSION_MATRIX_FILE = "confusion_matrix.png"


def confusion_matrix_figure(model, test_data: Path) -> Figure:
    """Plot the confusion matrix of a model on test_data."""
    X, y = split_features_target(clean_dataset(pd.read_csv(test_data)))
    matrix = metrics.confusion_matrix(y, model.predict(X))

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["stays", "leaves"],
        yticklabels=["stayed", "left"],
        ax=ax,
    )
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix on the test data")
    fig.tight_layout()
    plt.close(fig)  # the figure stays usable; pyplot just stops tracking it
    return fig


def save_confusion_matrix(model, test_data: Path, output_dir: Path) -> Path:
    """Save the confusion matrix of a model as output_dir/confusion_matrix.png."""
    path = Path(output_dir) / CONFUSION_MATRIX_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    confusion_matrix_figure(model, test_data).savefig(path)
    logger.info("Confusion matrix saved to %s", path)
    return path
