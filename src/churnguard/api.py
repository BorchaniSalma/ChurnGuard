"""
HTTP API: churn predictions from the champion model, and what the model is.

Run it with `churnguard serve`, or in Docker (see the Dockerfile). The
interactive documentation is at /docs.

The champion is looked up on every request (a few milliseconds) and reloaded
only when it changes, so a newly promoted model is served without a restart.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from churnguard import __version__, demo, diagnostics, incidents, reports
from churnguard.analyst import Analyst, Facts, monitoring_facts
from churnguard.artifacts import MERGED_DATA
from churnguard.config import Settings, get_settings
from churnguard.explain import ExplainerCache, ExplanationError
from churnguard.incidents import IncidentWriter
from churnguard.metrics import ServiceMetrics
from churnguard.preprocessing import encode_categoricals
from churnguard.registry import ChampionCache, NoChampionError, Registry
from churnguard.schemas import (
    AnalysisResponse,
    Customer,
    Explanation,
    ExplanationResponse,
    ModelInfo,
    Prediction,
    PredictionRequest,
    PredictionResponse,
    Reason,
)

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, registry: Registry | None = None) -> FastAPI:
    """
    Build the app.

    A factory rather than a module-level app, so that tests (and later,
    other deployments) can give it their own settings and registry.
    """
    s = settings or get_settings()
    champion = ChampionCache(registry or Registry.from_settings(s))
    metrics = ServiceMetrics(s.reports_dir)
    explainers = ExplainerCache()
    analyst = Analyst(s.analyst.model, s.analyst.daily_limit, s.analyst.effort)
    incident_writer = IncidentWriter(s.analyst.model, s.analyst.effort)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model before the first request, not during it
        try:
            version = champion.get().version
            metrics.champion.set(version)
            logger.info("Serving champion version %d", version)
        except NoChampionError as e:
            logger.warning("%s", e)
        yield

    app = FastAPI(
        title="ChurnGuard",
        version=__version__,
        summary="Predicts which bank customers are about to leave, with the champion model of the registry.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        # The route's template (/predict), never the raw path: unknown paths
        # would otherwise make a new time series each
        route = getattr(request.scope.get("route"), "path", "unmatched")
        metrics.observe_request(request.method, route, response.status_code, started)
        return response

    @app.get("/metrics", tags=["operations"], include_in_schema=False)
    def prometheus_metrics() -> Response:
        """Metrics for Prometheus: the service's, and the latest monitoring report's."""
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(NoChampionError)
    def no_champion(request: Request, error: NoChampionError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(ExplanationError)
    def cannot_explain(request: Request, error: ExplanationError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.get("/health", tags=["operations"])
    def health() -> dict[str, str]:
        """The process is up. Says nothing about the model: see /ready."""
        return {"status": "ok"}

    @app.get("/ready", tags=["operations"])
    def ready() -> dict[str, int]:
        """A champion model is loaded and predictions can be served (503 otherwise)."""
        return {"model_version": champion.get().version}

    @app.post("/predict", tags=["model"])
    def predict(request: PredictionRequest) -> PredictionResponse:
        """Churn probability and decision for up to 1,000 customers."""
        current = champion.get()
        rows = pd.DataFrame([customer.model_dump() for customer in request.customers])
        features = encode_categoricals(rows)[list(current.model.feature_names_in_)]
        probabilities = current.model.predict_proba(features)[:, 1]
        decisions = current.model.predict(features)
        metrics.observe_predictions(probabilities, decisions, current.version)
        return PredictionResponse(
            model_version=current.version,
            threshold=round(float(current.model.best_threshold_), 4),
            predictions=[
                Prediction(churn_probability=round(float(p), 4), will_churn=bool(d))
                for p, d in zip(probabilities, decisions, strict=True)
            ],
        )

    @app.post("/explain", tags=["model"])
    def explain(
        request: PredictionRequest,
        top: Annotated[int, Query(ge=1, le=10, description="Reasons per customer")] = 3,
    ) -> ExplanationResponse:
        """The prediction for each customer and the features that drove it (SHAP values)."""
        current = champion.get()
        return explain_customers(current, [customer.model_dump() for customer in request.customers], top)

    def explain_customers(current, sent: list[dict], top: int) -> ExplanationResponse:
        features = encode_categoricals(pd.DataFrame(sent))[list(current.model.feature_names_in_)]
        explainer = explainers.get(current)
        contributions = explainer.contributions(features)
        probabilities = current.model.predict_proba(features)[:, 1]
        decisions = current.model.predict(features)
        explanations = []
        for i, (probability, decision) in enumerate(zip(probabilities, decisions, strict=True)):
            largest = contributions.iloc[i].abs().sort_values(ascending=False).index[:top]
            reasons = [
                Reason(
                    feature=name,
                    value=sent[i][name],
                    contribution=round(float(contributions.iloc[i][name]), 4),
                    effect="raises" if contributions.iloc[i][name] > 0 else "lowers",
                )
                for name in largest
            ]
            explanations.append(
                Explanation(churn_probability=round(float(probability), 4), will_churn=bool(decision), reasons=reasons)
            )
        return ExplanationResponse(
            model_version=current.version,
            threshold=round(float(current.model.best_threshold_), 4),
            base_score=round(explainer.base_value, 4),
            explanations=explanations,
        )

    @app.post("/analyze", tags=["model"])
    def analyze(customer: Customer) -> AnalysisResponse:
        """
        A short written analysis of one customer: why the model scores them as
        it does and what could keep them, by Claude when an API key is set
        (by rules otherwise; `source` says which).
        """
        current = champion.get()
        explained = explain_customers(current, [customer.model_dump()], top=5)
        one = explained.explanations[0]
        facts = Facts(
            customer=customer.model_dump(),
            churn_probability=one.churn_probability,
            will_churn=one.will_churn,
            threshold=explained.threshold,
            model_version=current.version,
            reasons=[reason.model_dump() for reason in one.reasons],
            monitoring=monitoring_facts(reports.latest_summary(s.reports_dir)),
        )
        result = analyst.analyze(facts)
        metrics.observe_analysis(result.source, result.usage)
        return AnalysisResponse(
            model_version=current.version,
            churn_probability=one.churn_probability,
            will_churn=one.will_churn,
            risk=facts.risk,
            reasons=one.reasons,
            analysis=result.analysis,
            source=result.source,
            note=result.note,
        )

    @app.get("/model", tags=["model"])
    def model_info() -> ModelInfo:
        """The champion: its version, threshold, test metrics and training data."""
        current = champion.get()
        return ModelInfo(
            version=current.version,
            threshold=round(float(current.model.best_threshold_), 4),
            test_metrics={
                name.removeprefix("test_"): value for name, value in current.metrics.items() if name.startswith("test_")
            },
            trained_on=sorted(current.trained_on),
            run_id=current.run_id,
        )

    @app.get("/summarystats", tags=["data"])
    def summary_stats() -> dict[str, dict[str, float]]:
        """Mean, median and standard deviation of each feature of the ingested data."""
        return diagnostics.summary_statistics(s.ingested_dir / MERGED_DATA)

    @app.get("/diagnostics", tags=["operations"])
    def diagnostics_report() -> dict:
        """The latest diagnostics report (missing data, pipeline timing, outdated dependencies).

        Produced by the scheduled diagnostics flow or `churnguard diagnose`, never in the request.
        """
        report = diagnostics.latest_report(s.reports_dir)
        if report is None:
            raise HTTPException(404, "No diagnostics report yet: run `churnguard diagnose` or the diagnostics flow")
        return report

    @app.get("/monitoring", tags=["operations"])
    def monitoring_report() -> dict:
        """The summary of the latest monitoring report: drift of each column, quality, the loop's decision.

        Written by the monitoring loop whenever it finds new data. The full
        Evidently reports are HTML files in the folder named by `reports`.
        """
        summary = reports.latest_summary(s.reports_dir)
        if summary is None:
            raise HTTPException(404, "No monitoring report yet: it is written when the loop finds new data")
        return summary

    @app.get("/monitoring/incident", tags=["operations"])
    def monitoring_incident() -> dict:
        """
        The incident note of the latest monitoring report, if that run retrained.

        Written by the loop with the report, by Claude when an API key is set
        (every number checked against the report) and by rules otherwise.
        """
        incident = incidents.latest(s.reports_dir, incident_writer)
        if incident is None:
            raise HTTPException(404, "No incident: the latest monitoring run did not retrain")
        metrics.observe_tokens(incident.pop("usage", {}))
        return incident

    @app.get("/monitoring/report", tags=["operations"], response_class=FileResponse)
    def monitoring_html() -> FileResponse:
        """The latest Evidently data drift report, as an HTML page."""
        folder = reports.latest_folder(s.reports_dir)
        if folder is None:
            raise HTTPException(404, "No monitoring report yet: it is written when the loop finds new data")
        return FileResponse(folder / reports.DRIFT_REPORT, media_type="text/html")

    @app.get("/", include_in_schema=False)
    def demo_page() -> FileResponse:
        """The demo page: score a customer, read the analysis, follow a simulated year."""
        return FileResponse(demo.PAGE, media_type="text/html")

    @app.get("/demo/timeline", tags=["demo"])
    def demo_timeline() -> list[dict]:
        """The simulated year replayed for the demo, month by month (`churnguard demo-prepare`)."""
        timeline = demo.timeline()
        if timeline is None:
            raise HTTPException(404, "No simulated year: run `churnguard demo-prepare`")
        return timeline

    return app
