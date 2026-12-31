# Case study: from a course project to a churn model that watches itself

**Live demo:** [churnguard-srfh.onrender.com](https://churnguard-srfh.onrender.com) ·
**Code:** this repository · **Design records:** [docs/decisions/](decisions/)

![ChurnGuard architecture](images/architecture.svg)

## The starting point

ChurnGuard began as the capstone of Udacity's Machine Learning DevOps
Engineer course: a logistic regression that predicts which bank customers
leave, and scripts that retrained it on any new file and deployed the result.
On the 2,000 test customers it found 27 of the 393 who left, below what
"nobody leaves" scores on accuracy. And it would deploy a worse model as
readily as a better one.

The goal was to rebuild it into what a team would run: a model that notices
when the world changes, retrains, and replaces itself only when that is safe,
with every decision recorded and explained.

## What it does now

- **A monitoring loop** (Prefect, every 10 minutes) checks new data against
  the data contract, measures drift per column (PSI, with Evidently reports
  beside it) and the champion's F1 on the new customers, and retrains when
  either moves.
- **A promotion gate** lets a challenger replace the champion only if it is
  not worse on the test data, not worse on new customers it never saw, and
  not less fair to any gender or country.
- **An MLflow registry** keeps every version with its metrics, training data
  and explanations; the API serves whichever version holds the champion
  alias.
- **The API** scores customers, explains each score with SHAP values, and
  writes a short analysis for a relationship manager with Claude.
- **When the loop retrains,** Claude writes an incident note for the team,
  and code checks every number in it against the report.
- **Operations:** Prometheus and Grafana with tested alert rules; CI that
  fails a pull request that makes the model worse; a public demo redeployed
  on every merge.

The gradient boosting model now finds 268 of the 393 leavers (F1 0.649,
ROC-AUC 0.872), with 165 false alarms among the 1,607 who stayed.

## Five decisions that mattered

### 1. Judge a challenger on the customers it will serve

Measured before writing any code: after a simulated shock, the champion and
a challenger scored the same on the old test data (0.627 and 0.627), while
on the next month's customers the challenger was clearly better (0.696
against 0.654). The gate was judging on customers who were no longer there.
Now half of each new batch is held out from training and both models are
compared on it, as well as on the test data. Keeping the test data matters
too: when a broken feed inverts the labels, the held-out customers are
inverted as well and the bad model looks better on them; the test data is
what rejects it. ([0018](decisions/0018-judge-on-new-customers.md))

### 2. Fairness is part of "not worse"

The gate also compares the gap in recall between women and men, and between
countries, with a tolerance set from measurement: retraining on the same
data moves the gap by up to 0.057, so the tolerance is 0.06. In the
simulated year this mattered. July's challenger was better on the new
customers (F1 0.643 against 0.586) but widened the gender gap from 0.024 to
0.086. The gate kept the champion for a month, and August's challenger
passed. That is the trade-off made explicit: a slightly better model waited
a month because it treated women and men less evenly.
([0021](decisions/0021-fairness-in-the-gate.md))

### 3. Explanations that are right, and checked

shap's TreeExplainer misreads scikit-learn's native categorical splits
without a warning: on the champion, its values were off the model's score by
up to 1.9 log-odds, and gender came out as the most important feature instead
of the fifth. The model now splits categories as numbers, which scores the
same (F1 0.640 against 0.639 over five seeds), and every explanation is
checked to add up to the model's score before it is returned.
([0022](decisions/0022-shap-explanations.md))

### 4. CI judges the model, not only the code

Every pull request retrains the model and runs it through the same gate
against a committed baseline. Testing the gate with deliberately worse
models showed F1 alone was not enough: an under-trained model lost only 0.009
of F1 but 0.055 of PR-AUC, so PR-AUC is judged too, with a tolerance taken
from bootstrap resamples (largest difference 0.0225, tolerance 0.02).
([0023](decisions/0023-ci-quality-gate.md))

### 5. LLMs write; code decides and checks

Claude Haiku writes the customer analysis and the incident notes, but the
code gathers the facts, sets the risk level and the severity, and checks the
notes: every number must be in the report or a rounding of one. On the
demo's report, the checker refused "F1 fell by 0.019 to 0.630" (F1 had in
fact risen, from 0.649 to 0.655) and accepted "churn 28%, up 7.1 points".
A note with invented numbers gets one retry naming them, then falls back to
a note written by rules. Without an API key, everything still works and says
it was written by rules. Both are single structured calls, not agents: the
facts are known before the call.
([0024](decisions/0024-llm-risk-analyst.md), [0027](decisions/0027-incident-notes.md))

## What the measurements showed

- **Drift is caught in its first month.** In a replayed year with a made-up
  economic shock in Germany from July, PSI flags Balance in July (0.158,
  threshold 0.1) and goes quiet once the model has seen enough of the new
  population.
- **F1 on a small batch is noisy.** The same year without the shock still
  triggers one retraining, in September: F1 on 600 customers fell to 0.559
  with no drift. The gate keeps such a false alarm from doing harm; its cost
  is a wasted retraining.
- **Feature drift can miss what a business sees first.** In July the share
  of customers who left rose from 20.3% to 27.7%, yet neither PSI (0.030)
  nor Evidently (0.061) flagged it. The share of leavers is now monitored and
  alerted on separately.

All months after the reference data are simulated, and the demo says so.

## Limits

- Claude's writing has not been evaluated: the tests check what is sent and
  every fallback, not the quality of the prose. An eval set is next.
- The incident checker verifies numbers, not words: a note could say "rose"
  for a fall while citing the right numbers.
- A committed quality baseline can go stale, letting small losses add up
  over many pull requests.
- The public demo runs on a free instance that sleeps when unused, and shows
  MLflow, Prefect and Grafana only through their effects.

## Stack

Python 3.12, uv, scikit-learn, Optuna, Pandera, fairlearn, SHAP, MLflow,
Prefect, FastAPI, Evidently, Prometheus, Grafana, Docker Compose, the
Anthropic SDK (Claude Haiku 5.5), GitHub Actions, Render.
