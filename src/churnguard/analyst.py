"""
The risk analyst: a short written analysis of one customer, by Claude.

The facts come from the platform, never from the model: the prediction and
its threshold, the customer's main SHAP reasons, and the latest monitoring
report (is the data drifting, is the champion still as good, is churn
rising). Claude only writes about them, in a fixed structure (structured
outputs), and the risk level is set by the code from the prediction, so the
text cannot contradict the score.

Every field the model reads is validated by the data contract (numbers and
fixed categories) or produced by the platform, so no free text from a
visitor reaches the prompt.

Without an API key, past the daily limit, or when the API fails, the
analysis is written by rules from the same facts and says so: the demo keeps
working, and nothing pretends to come from a model when it does not.
Answers are cached per facts, so the same customer never costs twice.
"""

import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Literal

import anthropic
import pydantic
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

RULES = "rules"
# A customer is "medium" risk from this probability: the share of customers
# who left in the training data (20.4%), i.e. riskier than average
MEDIUM_RISK_FROM = 0.2
CACHE_SIZE = 512

SYSTEM_PROMPT = """You are a customer-retention analyst at a retail bank. A churn \
model has scored one customer. You receive the facts as JSON: the customer's \
data, the model's churn probability and decision, the features that moved the \
model's score most (SHAP values, in log-odds: positive raises the risk of \
leaving), and the latest monitoring report of the model.

Write for a relationship manager who has two minutes:
- summary: two or three sentences on how likely this customer is to leave and why.
- drivers: one short line for each of the main reasons, in plain language, \
with the customer's value. No log-odds, no jargon.
- retention_actions: one to three concrete actions a bank could take, each \
tied to a reason. Never base an action on the customer's gender or country, \
even when they are among the reasons: say instead that the model relies on \
them and that this should not drive how the customer is treated.
- caveats: what limits this analysis. SHAP values describe what the model \
learnt, not what causes churn. If the monitoring report shows data drift, a \
drop of quality or a rise of churn, say what it means for this prediction.

Use only the facts given. Do not invent numbers, products or history."""


class Analysis(BaseModel):
    summary: str = Field(description="Two or three sentences")
    drivers: list[str] = Field(description="One line per main reason, in plain language")
    retention_actions: list[str] = Field(description="One to three actions, each tied to a reason")
    caveats: list[str] = Field(description="What limits this analysis")


@dataclass(frozen=True)
class Facts:
    """Everything the analyst may use, gathered by the platform."""

    customer: dict
    churn_probability: float
    will_churn: bool
    threshold: float
    model_version: int
    reasons: list[dict]
    monitoring: dict | None = None

    @property
    def risk(self) -> Literal["high", "medium", "low"]:
        if self.will_churn:
            return "high"
        return "medium" if self.churn_probability >= MEDIUM_RISK_FROM else "low"

    def as_prompt(self) -> str:
        return json.dumps(
            {
                "customer": self.customer,
                "model": {
                    "version": self.model_version,
                    "churn_probability": self.churn_probability,
                    "threshold": self.threshold,
                    "predicted_to_leave": self.will_churn,
                    "risk_level": self.risk,
                },
                "main_reasons": self.reasons,
                "monitoring": self.monitoring or "no monitoring report yet",
            },
            sort_keys=True,
        )


@dataclass(frozen=True)
class AnalystResult:
    analysis: Analysis
    source: str  # the Claude model, or "rules"
    note: str | None = None
    usage: dict = field(default_factory=dict)


def monitoring_facts(summary: dict | None) -> dict | None:
    """The parts of a monitoring report summary that bear on one prediction."""
    if not summary:
        return None
    quality = summary.get("quality", {})
    return {
        "report_date": summary.get("generated_at"),
        "drift_found_in": summary.get("data_drift", {}).get("retrain_on", []),
        "champion_f1_on_test_data": quality.get("test_data", {}).get("f1"),
        "champion_f1_on_new_data": quality.get("new_files", {}).get("f1"),
        "share_of_customers_who_left": summary.get("leaver_share"),
        "loop_decision": summary.get("decision"),
    }


def by_rules(facts: Facts, note: str) -> AnalystResult:
    """The same structure, written by rules from the facts."""
    raises = [r for r in facts.reasons if r["effect"] == "raises"]
    lowers = [r for r in facts.reasons if r["effect"] == "lowers"]
    summary = (
        f"The model gives this customer a {facts.churn_probability:.0%} probability of leaving "
        f"({facts.risk} risk; predicted to leave from {facts.threshold:.0%})."
    )
    if raises:
        summary += " Mainly because of " + ", ".join(f"{r['feature']} ({r['value']})" for r in raises[:2]) + "."
    drivers = [f"{r['feature']} = {r['value']}: {r['effect']} the risk" for r in facts.reasons]
    sensitive = {"Gender", "Geography"} & {r["feature"] for r in facts.reasons}
    caveats = ["Reasons describe what the model learnt, not what causes churn."]
    if sensitive:
        verb, pronoun = ("is", "it") if len(sensitive) == 1 else ("are", "them")
        caveats.append(
            f"{' and '.join(sorted(sensitive))} {verb} among the reasons: the model relies on {pronoun}, "
            f"but {pronoun} should not drive how a customer is treated."
        )
    if facts.monitoring and facts.monitoring.get("drift_found_in"):
        caveats.append(f"The latest monitoring report found drift ({', '.join(facts.monitoring['drift_found_in'])}).")
    actions = ["Review the customer's main risk factors above with the relationship manager."] if raises else []
    if lowers:
        actions.append(f"Keep what holds the customer: {', '.join(r['feature'] for r in lowers[:2])}.")
    return AnalystResult(
        Analysis(summary=summary, drivers=drivers, retention_actions=actions, caveats=caveats), RULES, note
    )


class Analyst:
    """Claude when an API key is set, rules otherwise; cached and capped per day."""

    def __init__(self, model: str, daily_limit: int, effort: str = "low", client: anthropic.Anthropic | None = None):
        self.model, self.daily_limit, self.effort = model, daily_limit, effort
        if client is None and os.environ.get("ANTHROPIC_API_KEY"):
            client = anthropic.Anthropic(timeout=30.0)
        self.client = client
        self._cache: OrderedDict[str, AnalystResult] = OrderedDict()
        self._day, self._calls = date.min, 0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def _take_a_call(self) -> bool:
        with self._lock:
            today = datetime.now(UTC).date()
            if today != self._day:
                self._day, self._calls = today, 0
            if self._calls >= self.daily_limit:
                return False
            self._calls += 1
            return True

    def analyze(self, facts: Facts) -> AnalystResult:
        if not self.enabled:
            return by_rules(facts, "No Anthropic API key is set: written by rules from the same facts, not by an LLM.")
        key = facts.as_prompt()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        if not self._take_a_call():
            return by_rules(facts, f"The daily limit of {self.daily_limit} LLM analyses is reached: written by rules.")
        result = self._ask_claude(facts)
        if result.source != RULES:
            with self._lock:
                self._cache[key] = result
                while len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        return result

    def _ask_claude(self, facts: Facts) -> AnalystResult:
        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=4000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": facts.as_prompt()}],
                output_format=Analysis,
                output_config={"effort": self.effort},
            )
        except anthropic.AuthenticationError:
            logger.error("The Anthropic API key was refused")
            return by_rules(facts, "The Anthropic API key was refused: written by rules.")
        except anthropic.RateLimitError:
            return by_rules(facts, "The LLM is rate limited: written by rules.")
        except anthropic.APIStatusError as error:
            logger.error("Anthropic API error %s (request %s)", error.status_code, getattr(error, "request_id", None))
            return by_rules(facts, "The LLM could not answer: written by rules.")
        except anthropic.APIConnectionError:
            return by_rules(facts, "The LLM could not be reached: written by rules.")
        except pydantic.ValidationError:
            return by_rules(facts, "The LLM's answer was incomplete: written by rules.")
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            logger.warning("Analyst stopped with %s", response.stop_reason)
            return by_rules(facts, f"The LLM gave no usable answer ({response.stop_reason}): written by rules.")
        usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        return AnalystResult(response.parsed_output, self.model, usage=usage)
