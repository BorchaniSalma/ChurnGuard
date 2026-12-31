"""
Incident notes: when the monitoring loop retrains, a short note for the team.

Whenever drift or a drop of quality makes the loop train a challenger, the
report's facts (what drifted and by how much, how the champion did on the new
data, what the gate decided and why) become an incident note: title, summary,
what happened, impact, actions taken and follow-up. Claude Haiku writes it in
a fixed structure (structured outputs); the severity is set by the code.

Every number in the note is checked against the facts. A number the facts do
not contain (or a rounding of one) is sent back to Claude once, named; if the
second answer still has one, the note is written by rules from the same
facts. So a note may be clumsy, but its numbers are the report's. Without an
API key, or when the API fails, the note is written by rules and says so.

The note is saved with its report (incident.json), so it is written once per
event. A note written by rules for want of a key is rewritten by Claude the
first time it is asked for once a key is configured.
"""

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anthropic
import pydantic
from pydantic import BaseModel, Field

from churnguard.analyst import RULES

logger = logging.getLogger(__name__)

INCIDENT_FILE = "incident.json"
ATTEMPTS = 2

SYSTEM_PROMPT = """You write incident notes for the team that runs a churn \
model in production. The monitoring loop found drift or a drop of quality in \
new data, trained a challenger model, and a promotion gate decided whether it \
replaces the champion. You receive the facts of the monitoring report as JSON.

Write a short, factual note for an engineer reading it later:
- title: one line naming what drifted and what the loop did.
- summary: two or three sentences.
- what_happened: the events in order, one line each.
- impact: what this means for the predictions now being served.
- actions_taken: what the loop did (retraining, the gate's decision and its reasons).
- follow_up: one to three things a person should check.

Every number you write must be copied from the facts, or rounded from one of \
them (a share such as 0.2767 can be written 27.7% or 28%). Do not compute \
new numbers, such as differences, unless the facts give them. Do not invent \
causes: the facts say what changed, not why. Be brief."""


class IncidentNote(BaseModel):
    title: str
    summary: str = Field(description="Two or three sentences")
    what_happened: list[str] = Field(description="The events in order, one line each")
    impact: list[str] = Field(description="What this means for the predictions being served")
    actions_taken: list[str] = Field(description="What the loop did, with the gate's decision and reasons")
    follow_up: list[str] = Field(description="One to three things a person should check")


def needs_incident(summary: dict) -> bool:
    """A note is written when the loop had a reason to retrain."""
    return bool(summary.get("data_drift", {}).get("retrain_on"))


def severity(summary: dict) -> Literal["critical", "warning", "info"]:
    """
    critical: the champion lost quality and no better model replaced it.
    warning: a challenger was rejected, or quality dropped (even if replaced).
    info: drift, and a challenger that passed the gate replaced the champion.
    """
    dropped = "F1 drop" in summary["data_drift"]["retrain_on"]
    promoted = str(summary.get("gate") or "").startswith("promoted")
    if dropped and not promoted:
        return "critical"
    if dropped or not promoted:
        return "warning"
    return "info"


def facts(summary: dict) -> dict:
    """What the note may say: the report's summary without the per-column Evidently details."""
    drift = summary["data_drift"]
    quality = summary.get("quality", {})
    test_f1 = quality.get("test_data", {}).get("f1")
    new_f1 = quality.get("new_files", {}).get("f1")
    leavers = summary.get("leaver_share", {})
    drifted = {
        column: detail["score"] for column, detail in drift.get("evidently", {}).items() if detail.get("drifted")
    }
    result = {
        "severity": severity(summary),
        "report_date": summary.get("generated_at"),
        "new_files": summary.get("new_files"),
        "customers_checked": summary.get("rows"),
        "champion_version": summary.get("champion_version"),
        "challenger_version": summary.get("challenger_version"),
        "retrained_because": drift["retrain_on"],
        "psi_threshold": drift.get("psi_threshold"),
        "psi_of_drifted_columns": {
            c.removeprefix("PSI "): drift["psi"][c.removeprefix("PSI ")]
            for c in drift["retrain_on"]
            if c.startswith("PSI ")
        },
        "evidently_drifted_columns": drifted,
        "champion_quality_on_test_data": quality.get("test_data"),
        "champion_quality_on_new_data": quality.get("new_files"),
        "share_of_customers_who_left": leavers,
        "loop_decision": summary.get("decision"),
        "gate_decision": summary.get("gate"),
    }
    # The differences a note naturally mentions, computed here so they are facts too
    if test_f1 is not None and new_f1 is not None:
        result["champion_f1_change_on_new_data"] = round(new_f1 - test_f1, 4)
    if leavers.get("training") is not None and leavers.get("new_files") is not None:
        result["leaver_share_change_in_points"] = round(100 * (leavers["new_files"] - leavers["training"]), 1)
    return result


# Numbers as a reader sees them: 0.649, 27.7%, -0.019, 600, 3x. Not the digits
# inside names (F1, batch_2025_07.csv, v3: versions are checked on their own).
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:,\d{3})*(?:\.\d+)?)(%|x|×)?(?![\w])")
VERSION = re.compile(r"\bv(?:ersion\s*)?(\d+)\b", re.IGNORECASE)
DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?(?:[T ][\d:.]+(?:Z|[+-]\d{2}:\d{2})?)?\b")


def _fact_numbers(value) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, str):
        return [float(n.replace(",", "")) for n, _ in NUMBER.findall(DATE.sub(" ", value))] + [
            float(v) for v in VERSION.findall(value)
        ]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _fact_numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _fact_numbers(v)]
    return []


def _supported(number: float, decimals: int, percent: bool, known: list[float]) -> bool:
    for x in known:
        for candidate in (100 * x, x) if percent else (x,):
            if abs(round(candidate, decimals) - number) < 1e-9 or abs(candidate - number) < 1e-9:
                return True
    return False


def unsupported_numbers(text: str, known_facts: dict) -> list[str]:
    """The numbers in text that are neither in the facts nor a rounding of one of them."""
    known = _fact_numbers(known_facts)
    known += [abs(x) for x in known]  # "fell by 0.019" for a change of -0.019
    facts_text = json.dumps(known_facts)
    problems = [d for d in DATE.findall(text) if d not in facts_text]
    text = DATE.sub(" ", text)
    for raw, percent in NUMBER.findall(text):  # percent: "%", "x" (a multiple) or ""
        number = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        if not _supported(number, decimals, percent == "%", known):
            problems.append(raw + percent)
    problems += [f"v{v}" for v in VERSION.findall(text) if float(v) not in known]
    return problems


def note_text(note: IncidentNote) -> str:
    return "\n".join(
        [note.title, note.summary, *note.what_happened, *note.impact, *note.actions_taken, *note.follow_up]
    )


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def by_rules(summary: dict, reason: str, *, llm_tried: bool) -> dict:
    """The same structure, written by rules from the facts."""
    f = facts(summary)
    reasons = ", ".join(f["retrained_because"])
    new_q, test_q = f["champion_quality_on_new_data"] or {}, f["champion_quality_on_test_data"] or {}
    leavers = f["share_of_customers_who_left"]
    promoted = str(f["gate_decision"] or "").startswith("promoted")
    challenger = f"version {f['challenger_version']}"
    gate_head = str(f["gate_decision"] or "").split(":", 1)[0]
    note = IncidentNote(
        title=f"{reasons}: the loop retrained and the challenger was {'promoted' if promoted else 'rejected'}",
        summary=(
            f"{f['customers_checked']} new customers ({', '.join(f['new_files'] or [])}) triggered retraining "
            f"({reasons}). The challenger, {challenger}, was {gate_head}."
        ),
        what_happened=[f"Retraining triggered by {reason_}" for reason_ in f["retrained_because"]]
        + [f"PSI of {c}: {v} (threshold {f['psi_threshold']})" for c, v in f["psi_of_drifted_columns"].items()],
        impact=[
            f"Champion version {f['champion_version']}: F1 {_fmt(new_q.get('f1'))} on the new customers, "
            f"{_fmt(test_q.get('f1'))} on the test data",
            f"Share of customers who left: {_pct(leavers.get('new_files'))} in the new data, "
            f"{_pct(leavers.get('training'))} in training",
        ],
        actions_taken=[f"Trained {challenger}", f"Gate: {f['gate_decision']}"],
        follow_up=["Check the drift report for the columns above", "Check where the new data comes from"],
    )
    return {
        "severity": f["severity"],
        "source": RULES,
        "note": note.model_dump(),
        "reason": reason,
        "llm_tried": llm_tried,
        "unsupported_numbers": [],
        "attempts": 0,
    }


@dataclass
class IncidentWriter:
    """Claude when an API key is set, rules otherwise."""

    model: str
    effort: str = "low"
    client: anthropic.Anthropic | None = None

    def __post_init__(self):
        if self.client is None and os.environ.get("ANTHROPIC_API_KEY"):
            self.client = anthropic.Anthropic(timeout=60.0)

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def write(self, summary: dict) -> dict:
        if not self.enabled:
            return by_rules(summary, "No Anthropic API key is set: written by rules, not by an LLM.", llm_tried=False)
        known = facts(summary)
        messages = [{"role": "user", "content": json.dumps(known, sort_keys=True)}]
        usage = {"input_tokens": 0, "output_tokens": 0}
        unsupported: list[str] = []
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self.client.messages.parse(
                    model=self.model,
                    max_tokens=4000,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    output_format=IncidentNote,
                    output_config={"effort": self.effort},
                )
            except (anthropic.APIError, pydantic.ValidationError) as error:
                logger.error("The incident note could not be written by the LLM: %s", type(error).__name__)
                return by_rules(summary, "The LLM could not write the note: written by rules.", llm_tried=True)
            usage["input_tokens"] += response.usage.input_tokens
            usage["output_tokens"] += response.usage.output_tokens
            if response.stop_reason != "end_turn" or response.parsed_output is None:
                return by_rules(
                    summary, f"The LLM gave no usable note ({response.stop_reason}): written by rules.", llm_tried=True
                )
            note = response.parsed_output
            unsupported = unsupported_numbers(note_text(note), known)
            if not unsupported:
                return {
                    "severity": known["severity"],
                    "source": self.model,
                    "note": note.model_dump(),
                    "reason": None,
                    "llm_tried": True,
                    "unsupported_numbers": [],
                    "attempts": attempt,
                    "usage": usage,
                }
            logger.warning("Incident note attempt %d has numbers not in the report: %s", attempt, unsupported)
            # Append-only: Claude's answer as it came, then what to fix
            messages += [
                {"role": "assistant", "content": response.content},
                {
                    "role": "user",
                    "content": "These numbers are not in the facts, nor roundings of them: "
                    + ", ".join(unsupported)
                    + ". Write the note again without them.",
                },
            ]
        result = by_rules(
            summary, "The LLM's note had numbers that are not in the report: written by rules.", llm_tried=True
        )
        return result | {"unsupported_numbers": unsupported, "attempts": ATTEMPTS, "usage": usage}


_lock = threading.Lock()


def write_for(folder: Path, writer: IncidentWriter) -> dict | None:
    """Write the note of the report in folder, if its run had a reason to retrain."""
    from churnguard.reports import SUMMARY_FILE

    summary = json.loads((Path(folder) / SUMMARY_FILE).read_text())
    if not needs_incident(summary):
        return None
    incident = writer.write(summary)
    incident["report"] = Path(folder).name
    (Path(folder) / INCIDENT_FILE).write_text(json.dumps(incident, indent=2))
    logger.info("Incident note (%s, %s): %s", incident["severity"], incident["source"], incident["note"]["title"])
    return incident


def latest(reports_dir: Path, writer: IncidentWriter) -> dict | None:
    """
    The note of the latest report, or None if that report needed none.

    A note written by rules only because no key was set is rewritten once by
    Claude when a key is configured.
    """
    from churnguard.reports import latest_folder

    folder = latest_folder(reports_dir)
    if folder is None:
        return None
    path = folder / INCIDENT_FILE
    with _lock:
        incident = json.loads(path.read_text()) if path.exists() else None
        if incident is not None and incident["source"] == RULES and not incident["llm_tried"] and writer.enabled:
            incident = write_for(folder, writer)
        return incident


def as_markdown(incident: dict) -> str:
    note = incident["note"]
    lines = [f"## Incident ({incident['severity']}): {note['title']}", "", note["summary"], ""]
    for title, key in [
        ("What happened", "what_happened"),
        ("Impact", "impact"),
        ("Actions taken", "actions_taken"),
        ("Follow-up", "follow_up"),
    ]:
        lines += [f"**{title}**", *[f"- {item}" for item in note[key]], ""]
    written = f"Written by {incident['source']}" + (f" ({incident['reason']})" if incident.get("reason") else "")
    return "\n".join([*lines, f"_{written}._"])
