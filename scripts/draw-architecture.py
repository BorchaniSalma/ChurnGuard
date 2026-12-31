# Draws docs/images/architecture.svg: python scripts/draw-architecture.py docs/images/architecture.svg
import html
import sys

W, H = 1200, 760
out = []


def esc(t):
    return html.escape(t)


def band(x, y, w, h, label):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#f6f8fa" stroke="#d0d7de"/>')
    out.append(f'<text x="{x + 16}" y="{y + 24}" class="band">{esc(label)}</text>')


def box(x, y, w, h, title, lines, accent=False):
    stroke = "#257de0" if accent else "#c2c2c2"
    width = 2 if accent else 1.2
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#ffffff"'
        f' stroke="{stroke}" stroke-width="{width}"/>'
    )
    out.append(f'<text x="{x + 14}" y="{y + 26}" class="title">{esc(title)}</text>')
    for i, line in enumerate(lines):
        out.append(f'<text x="{x + 14}" y="{y + 50 + i * 19}" class="line">{esc(line)}</text>')


def arrow(points, label=None, lx=None, ly=None, anchor="middle"):
    d = "M " + " L ".join(f"{x} {y}" for x, y in points)
    out.append(f'<path d="{d}" fill="none" stroke="#666" stroke-width="1.6" marker-end="url(#head)"/>')
    if label:
        out.append(f'<text x="{lx}" y="{ly}" class="label" text-anchor="{anchor}">{esc(label)}</text>')


out.append('<text x="24" y="40" class="h1">ChurnGuard</text>')
out.append('<text x="176" y="40" class="sub">a churn model that monitors, explains and retrains itself</text>')

# Band A: the monitoring loop
band(20, 62, 1160, 236, "MONITORING LOOP  ·  Prefect, every 10 minutes")
bw, by, bh = 196, 100, 176
xs = [36, 266, 496, 726, 956]
box(xs[0], by, bw, bh, "New data", ["monthly CSV files", "checked against the", "data contract (Pandera)"])
box(
    xs[1],
    by,
    bw,
    bh,
    "Drift check",
    ["PSI of every column", "champion F1 on new data", "Evidently reports", "share of leavers"],
)
box(xs[2], by, bw, bh, "Challenger", ["trained on old + new data", "300 new customers", "held out to judge it"])
box(
    xs[3],
    by,
    bw,
    bh,
    "Promotion gate",
    ["not worse: F1 on test data", "and on new customers", "not less fair: recall gap", "by gender and country"],
    accent=True,
)
box(
    xs[4],
    by,
    208,
    bh,
    "MLflow registry",
    ["every version, its metrics", "and training data", "skops model files", "alias: champion"],
)
mid = by + bh / 2
for a, b in zip(xs, xs[1:], strict=False):
    arrow([(a + bw, mid), (b - 4, mid)])
out.append(f'<text x="{xs[2] - 17}" y="{by + bh + 16}" class="label" text-anchor="middle">drift or F1 drop</text>')
out.append(f'<text x="{xs[4] - 17}" y="{by + bh + 16}" class="label" text-anchor="middle">promote</text>')

# Band B: serving
band(20, 318, 1160, 236, "SERVING  ·  FastAPI, one Docker image")
sy, sh = 356, 150
box(36, sy, 196, sh, "Clients", ["demo page (Render)", "any HTTP client", "OpenAPI docs at /docs"])
box(266, sy, 426, sh, "API", [])
for i, (path, what) in enumerate(
    [
        ("/predict", "scores, validated by the data contract"),
        ("/explain", "the reasons behind each score (SHAP)"),
        ("/analyze", "a written analysis of one customer"),
        ("/monitoring", "latest report and incident note"),
        ("/metrics", "for Prometheus"),
    ]
):
    out.append(f'<text x="280" y="{sy + 50 + i * 19}" class="code">{esc(path)}</text>')
    out.append(f'<text x="384" y="{sy + 50 + i * 19}" class="line">{esc(what)}</text>')
box(
    726,
    sy,
    196,
    sh,
    "Claude Haiku 5.5",
    [
        "writes analyses and",
        "incident notes from",
        "facts the code gathers;",
        "numbers checked;",
        "rules if no API key",
    ],
    accent=True,
)
box(
    956,
    sy,
    208,
    sh,
    "Prometheus + Grafana",
    ["requests, latency, errors", "drift, share of leavers", "tested alert rules", "one dashboard"],
)
smid = sy + sh / 2
arrow([(232, smid), (262, smid)])
arrow([(692, smid), (722, smid)])
arrow([(1060, by + bh), (1060, 308), (600, 308), (600, sy - 4)], "loads the champion", 610, 346, "start")
arrow(
    [(1060, sy + sh), (1060, sy + sh + 22), (600, sy + sh + 22), (600, sy + sh + 4)],
    "scrapes /metrics",
    830,
    sy + sh + 17,
)

# Band C: delivery
band(20, 574, 1160, 166, "DELIVERY  ·  GitHub Actions on every pull request")
cy, ch = 610, 112
box(
    36,
    cy,
    426,
    ch,
    "CI",
    [
        "lint, tests, coverage; secret scan",
        "model-quality gate against a committed baseline",
        "Docker, compose and demo-image smoke tests",
    ],
)
box(
    496,
    cy,
    296,
    ch,
    "Render (free tier)",
    ["the demo image, prepared at", "build time; redeployed on", "merge once CI passes"],
)
box(
    826,
    cy,
    338,
    ch,
    "Design records",
    ["27 decisions, each with its", "alternatives and measured limits", "docs/decisions/"],
)
arrow([(462, cy + ch / 2), (492, cy + ch / 2)])

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
STYLE = """
.h1 { font-size: 24px; font-weight: 700; fill: #191919 }
.sub { font-size: 15px; fill: #666 }
.band { font-size: 12px; font-weight: 600; letter-spacing: .06em; fill: #666 }
.title { font-size: 15px; font-weight: 650; fill: #191919 }
.line { font-size: 13px; fill: #444 }
.label { font-size: 12px; fill: #555 }
.code { font-size: 13px; fill: #1757ac; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace }
"""
ARROW_HEAD = (
    '<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"'
    ' orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#666"/></marker>'
)
svg = "\n".join(
    [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
        "<title>ChurnGuard architecture: the monitoring loop, serving, and delivery</title>",
        f"<defs>{ARROW_HEAD}<style>{STYLE}</style></defs>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        *out,
        "</svg>",
        "",
    ]
)
open(sys.argv[1], "w").write(svg)
