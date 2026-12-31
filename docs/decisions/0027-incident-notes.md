# 0027. Incident notes by Claude, with every number checked against the report

**Status:** accepted (step 15)

## Context

When the loop retrains, what happened is spread over a summary JSON, two
Evidently reports and a long gate reason. Someone looking later wants a
short note: what drifted, what it did to the model, what the loop did, what
to check. An LLM writes such notes well, but its one dangerous failure here
is a plausible number that is not in the report: a made-up drop, date or
version reads exactly like a real one.

## Decision

- **A note when the loop had a reason to retrain** (drift or a drop of F1),
  written with the report (`incident.json`) and shown by
  `GET /monitoring/incident`, `churnguard incident`, the Prefect UI and the
  demo page. A failure to write it is logged; it never fails the loop.
- **A workflow, not an agent.** The facts are known before the call, so the
  code gathers them and Claude writes, in a fixed structure (structured
  outputs). An agent with tools to read the report would add cost and
  freedom where none is needed. The roadmap's "incident agent" is this.
- **The severity is set by the code:** critical when F1 dropped and no
  better model replaced the champion, warning when a challenger was rejected
  or F1 dropped, info when a challenger that passed the gate replaced it.
- **Every number is checked.** The note's numbers (decimals, percentages,
  thousands, multiples such as 3x, dates, versions) must be in the facts or
  roundings of them; the absolute values of the facts count too ("fell by
  0.019"). The differences a note naturally mentions (F1 change, change of
  the leaver share) are computed by the code and given as facts.
- **One correction round, then rules.** A draft with unsupported numbers is
  sent back once, naming them; the conversation is append-only (Claude's
  answer is sent back as it came). A second failure, an API error or no key
  gives a note written by rules from the same facts, which says why.
- **Rewritten when a key appears.** A note written by rules only for want of
  a key is rewritten once by Claude the first time it is asked for, then
  saved: the demo's note, prepared at build time without the key, becomes
  Claude's once the key is set on Render.
- **Same model and effort as the analyst** (Claude Haiku 5.5, low), from the
  `[analyst]` settings. A note costs about as much as an analysis, once per
  retraining, so no daily limit.

## Alternatives

- **Ask the model to quote its sources** (citations): checks that numbers
  are attributed, not that they are right; the check here is mechanical.
- **A second LLM call to review the note:** a judge that can itself be
  wrong, for a property code can test exactly.
- **Templates only:** that is the fallback; it cannot order the events or
  say what matters.

## Consequences

- Numbers are checked, words are not: a note can name the right numbers with
  a wrong direction ("rose" for a fall) or an invented cause. The prompt
  forbids causes; checking direction words is in the roadmap.
- A small integer can pass by coinciding with a fact (a "2" that matches
  version 2).
- The check is strict: a correct ratio the report does not give ("1.6 times
  the threshold") is refused and must be dropped.
