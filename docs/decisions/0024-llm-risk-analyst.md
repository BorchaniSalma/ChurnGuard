# 0024. An LLM risk analyst: one structured call to Claude Haiku 5.5 over facts the platform gathers

**Status:** accepted (step 13)

## Context

`/explain` gives the reasons behind a prediction as SHAP values in log-odds:
exact, but not what a relationship manager reads. The person deciding how to
keep a customer needs a few sentences: how likely, why, what to try, and
what to be careful about, including what the monitoring loop knows (is the
data drifting, is the model still as good).

## Decision

- **`POST /analyze`** takes one customer and returns the prediction, its
  five main reasons, a risk level and a written analysis: summary, drivers in
  plain language, one to three retention actions, caveats.
- **One call, not an agent.** The code gathers every fact (prediction,
  threshold, SHAP reasons, the parts of the latest monitoring report that bear
  on a prediction) and Claude writes about them. Nothing here needs the model
  to choose its own tools, and a fixed input is easier to test, cap and audit.
- **Structured outputs** (`messages.parse` with a pydantic `Analysis`): the
  answer always has the same four fields, validated.
- **The numbers stay the platform's.** The risk level is set by the code from
  the prediction (high if predicted to leave, medium from a 20% probability,
  the share of leavers in the training data), so the text cannot contradict
  the score; the prompt forbids inventing numbers.
- **No action based on gender or country.** Both are model features
  (decisions 0021, 0022); the prompt says to name them as reasons the model
  relies on and never to base an action on them. The rules fallback says the
  same.
- **Claude Haiku 5.5, effort `low`:** about $0.0005 per analysis (about
  2,000 tokens in, 500 out), for a public demo anyone can click. The model
  and effort are settings (`[analyst]` in `churnguard.toml`).
- **Cost control:** answers cached per facts (the demo's sample customers
  cost once), at most 200 LLM calls a day (about $0.10), and Prometheus
  counts analyses by source and the tokens used.
- **Always an answer, never a pretend one.** Without `ANTHROPIC_API_KEY`,
  past the daily limit, or when the API fails, refuses or stops early, the
  same structure is written by rules from the same facts, with
  `"source": "rules"` and a note that says why.
- **No free text reaches the prompt:** every customer field is validated by
  the data contract (numbers and fixed categories); the rest is produced by
  the platform.

## Alternatives

- **An agent with tools over the API** (look up the customer, read the
  report): more cost and latency for facts the code can gather in one go.
- **A larger model** (Claude Opus 5.6, about $0.02 per analysis): better
  writing, forty times the cost for a public demo.
- **Prompt caching:** the system prompt is under the minimum cacheable size,
  so it would not apply.
- **A template only:** that is the fallback; it states the facts but cannot
  weigh them or suggest actions in context.

## Consequences

- The writing has not been evaluated yet: tests check what is sent and every
  fallback, with a fake client, not the quality of Claude's answers. An eval
  set is in the roadmap's known limitations.
- The key is a secret of the deployment (an environment variable), never in
  the repository or the image.
