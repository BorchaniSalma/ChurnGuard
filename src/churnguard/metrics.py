"""
Prometheus metrics, served by the API at /metrics.

Two kinds:

- **The service**, counted as requests arrive: requests by route and status,
  their duration, customers scored, how many were predicted to leave and the
  distribution of their churn probabilities (a shift there is the first sign
  of drift that needs no labels at all), and the champion's version.
- **The latest monitoring report** (see reports.py), read when Prometheus
  scrapes: PSI and Evidently score of each column, F1 on the new files and on
  the test data, the share of leavers, the time of the report. The loop runs
  as short jobs that Prometheus could not scrape; the report it leaves behind
  is what the API exposes, so there is no Pushgateway to run.

The alert rules on these metrics are in monitoring/prometheus/alerts.yml.
"""

import time
from datetime import datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from churnguard.reports import latest_summary

PREFIX = "churnguard"


class MonitoringCollector(Collector):
    """The latest monitoring report, as gauges, read at every scrape."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = Path(reports_dir)

    def collect(self):
        summary = latest_summary(self.reports_dir)
        if summary is None:
            return
        drift = summary["data_drift"]

        def gauge(name, documentation, labels=(), values=()):
            family = GaugeMetricFamily(f"{PREFIX}_monitoring_{name}", documentation, labels=list(labels))
            for label_values, value in values:
                family.add_metric(list(label_values), value)
            return family

        yield gauge(
            "report_timestamp_seconds",
            "When the latest monitoring report was written (Unix time).",
            values=[((), _timestamp(summary["generated_at"]))],
        )
        yield gauge("new_rows", "Customers in the files of the latest report.", values=[((), summary["rows"])])
        yield gauge(
            "champion_version",
            "Version of the champion that the latest report judged.",
            values=[((), summary["champion_version"])],
        )
        yield gauge(
            "psi",
            "Population Stability Index of each column, new files against the champion's training data.",
            ["column"],
            [((column,), value) for column, value in drift["psi"].items()],
        )
        yield gauge("psi_threshold", "PSI at which the loop retrains.", values=[((), drift["psi_threshold"])])
        yield gauge(
            "evidently_score",
            "Evidently's drift score of each column (reported, not acted on).",
            ["column", "method"],
            [((column, test["method"]), test["score"]) for column, test in drift["evidently"].items()],
        )
        yield gauge(
            "f1",
            "F1 of the champion on the new files and on the test data.",
            ["data"],
            [((data,), metrics["f1"]) for data, metrics in summary["quality"].items()],
        )
        if "leaver_share" in summary:  # reports written before step 9 lack it
            yield gauge(
                "leaver_share",
                "Share of customers who left, in the champion's training data and in the new files.",
                ["data"],
                [((data,), share) for data, share in summary["leaver_share"].items()],
            )
        yield gauge(
            "retrained",
            "1 if the latest report's run trained a challenger, 0 otherwise.",
            values=[((), float(summary["challenger_version"] is not None))],
        )


def _timestamp(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


class ServiceMetrics:
    """The API's own metrics, in a registry of their own (one per app, so tests do not share counters)."""

    def __init__(self, reports_dir: Path) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            f"{PREFIX}_http_requests",
            "HTTP requests, by route and status code.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            f"{PREFIX}_http_request_duration_seconds",
            "Time to answer an HTTP request, by route.",
            ["route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
            registry=self.registry,
        )
        self.customers = Counter(f"{PREFIX}_customers_scored", "Customers scored by /predict.", registry=self.registry)
        self.analyses = Counter(
            f"{PREFIX}_analyses",
            "Analyses written by /analyze, by source (a Claude model or rules).",
            ["source"],
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            f"{PREFIX}_llm_tokens",
            "Tokens used by the risk analyst, by kind (input, output).",
            ["kind"],
            registry=self.registry,
        )
        self.leavers = Counter(
            f"{PREFIX}_customers_predicted_to_leave",
            "Customers that /predict predicted would leave.",
            registry=self.registry,
        )
        self.probability = Histogram(
            f"{PREFIX}_churn_probability",
            "Churn probabilities returned by /predict.",
            buckets=[round(0.1 * i, 1) for i in range(1, 11)],
            registry=self.registry,
        )
        self.champion = Gauge(
            f"{PREFIX}_champion_version", "Version of the model the API serves.", registry=self.registry
        )
        self.registry.register(MonitoringCollector(reports_dir))

    def observe_analysis(self, source: str, usage: dict) -> None:
        self.analyses.labels(source=source).inc()
        self.observe_tokens(usage)

    def observe_tokens(self, usage: dict) -> None:
        for kind, tokens in usage.items():
            self.llm_tokens.labels(kind=kind.removesuffix("_tokens")).inc(tokens)

    def observe_request(self, method: str, route: str, status: int, started: float) -> None:
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(route).observe(time.perf_counter() - started)

    def observe_predictions(self, probabilities, decisions, version: int) -> None:
        self.customers.inc(len(probabilities))
        self.leavers.inc(int(sum(decisions)))
        for p in probabilities:
            self.probability.observe(float(p))
        self.champion.set(version)
