# Two-minute demo video: script

Recorded on the live demo, [churnguard-srfh.onrender.com](https://churnguard-srfh.onrender.com),
plus the GitHub repository. About 270 words of narration, at a calm pace.

## Before recording

- Open the demo a few minutes before: the free instance sleeps when unused
  and takes about a minute to wake.
- Browser at 1920×1080, zoom 110%, one tab per scene, bookmarks bar hidden,
  no personal tabs or notifications.
- Click **At risk** once beforehand, so the first analysis is cached and
  answers at once.

## Script

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:12 | The demo page, top. Slow scroll to the model tiles. | "This is ChurnGuard: a churn model for a bank that watches itself. It started as a course project that retrained on any new file and deployed the result. I rebuilt it into a platform that only replaces its model when that's safe." |
| 0:12–0:40 | Click **At risk**. The 96% score, the reasons chart, then the analysis. | "Here's a customer: 58, three products, inactive. The model gives 96%. The bars are SHAP values: what pushed this score up or down, checked to add up to the model's output. Below, an analysis for a relationship manager. Code gathers the facts and sets the risk level; the LLM only writes, and it's told never to base an action on gender or country." |
| 0:40–1:15 | Scroll to **A simulated year**. Hover July, then August. | "Every month, the loop checks new data for drift and retrains when something moves. This is a simulated year with an economic shock from July. Drift is caught in its first month. Look at July: the new model was more accurate, but the gate rejected it, because it widened the recall gap between women and men beyond what retraining noise explains. August's model passed." |
| 1:15–1:35 | Scroll to **The latest monitoring report** and the incident note. | "When the loop retrains, it writes an incident note for the team. Every number in it is checked against the report by code; a note with an invented number gets one retry, then falls back to a template." |
| 1:35–1:52 | GitHub: the architecture diagram in the README, then the Actions tab with green checks. | "Underneath: Prefect runs the loop, MLflow keeps every model version, FastAPI serves it, Prometheus and Grafana watch it. Every pull request retrains the model, and CI fails if it got worse." |
| 1:52–2:00 | The `docs/decisions` folder. | "Each choice is a short design record, with what I measured and what I'd do next. Thanks for watching." |

## Notes

- Numbers said aloud (96%, July's rejection, August's promotion) come from
  the demo as deployed; if the model changes, check them before recording.
- The analysis is labelled "written by rules" until an Anthropic API key is
  set on Render. Either is fine to show; the label says which.
- Captions: upload the narration column as a transcript.
