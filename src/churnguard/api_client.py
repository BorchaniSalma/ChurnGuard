"""
Call every endpoint of a running API and save the answers in one JSON file.
"""

import json
import logging
from pathlib import Path

import httpx2
import pandas as pd

from churnguard.schemas import Customer

logger = logging.getLogger(__name__)

REPORT_FILE = "apireturns.txt"


def customers_from_csv(path: Path) -> list[dict]:
    """The rows of a data file, with only the fields the API expects."""
    return pd.read_csv(path)[list(Customer.model_fields)].to_dict(orient="records")


def collect_api_report(client: httpx2.Client, test_data: Path, output_dir: Path) -> Path:
    """
    Query /predict (with the first 1,000 test customers), /explain (with the
    first 10), /model, /summarystats and /diagnostics.

    Args:
        client: An HTTP client whose base URL is the API, such as
            httpx2.Client(base_url="http://127.0.0.1:8000").

    Raises:
        httpx2.HTTPError: If the API is not reachable or an endpoint fails.

    Returns:
        Path of the saved report (output_dir/apireturns.txt).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    def call(method: str, endpoint: str, allowed: tuple[int, ...] = (), **kwargs):
        response = client.request(method, endpoint, **kwargs)
        if response.status_code not in allowed:
            response.raise_for_status()
        return response.json()

    report = {
        "predict": call("POST", "/predict", json={"customers": customers_from_csv(test_data)[:1000]}),
        "explain": call("POST", "/explain", json={"customers": customers_from_csv(test_data)[:10]}),
        "model": call("GET", "/model"),
        "summarystats": call("GET", "/summarystats"),
        # 404 until the diagnostics flow or `churnguard diagnose` has run: recorded as it is
        "diagnostics": call("GET", "/diagnostics", allowed=(404,)),
    }
    path = Path(output_dir) / REPORT_FILE
    path.write_text(json.dumps(report))
    logger.info("API answers saved to %s", path)
    return path
