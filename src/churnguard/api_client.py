"""
Call every endpoint of a running API and save the answers in one JSON file.
"""

import json
import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

REPORT_FILE = "apireturns.txt"


def collect_api_report(base_url: str, test_data: Path, output_dir: Path, timeout: float = 60) -> Path:
    """
    Query /prediction, /scoring, /summarystats and /diagnostics.

    Raises:
        requests.RequestException: If the API is not reachable or an endpoint fails.

    Returns:
        Path of the saved report (output_dir/apireturns.txt).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    base_url = base_url.rstrip("/")

    def call(method: str, endpoint: str, **kwargs):
        response = requests.request(method, f"{base_url}/{endpoint}", timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()

    report = {
        "prediction": call("POST", "prediction", json={"file_name": str(test_data)}),
        "scoring": call("GET", "scoring"),
        "summarystats": call("GET", "summarystats"),
        "diagnostics": call("GET", "diagnostics"),
    }
    path = Path(output_dir) / REPORT_FILE
    path.write_text(json.dumps(report))
    logger.info("API answers saved to %s", path)
    return path
