#!/usr/bin/env bash
# Check the whole platform: start it with docker compose, make sure Prefect
# schedules the flows, then drop a month of simulated shock data and run the
# monitoring flow, which must train a challenger in the MLflow server.
#
# Usage: scripts/compose-smoke-test.sh   (build first: docker compose build)
# Uses temporary data and report folders, and its own compose project, so it
# never touches data/, reports/ or a running platform. Needs ports 4200, 5000
# and 8000 free.
set -euo pipefail

work="$(mktemp -d)"
export COMPOSE_PROJECT_NAME="churnguard-smoke-$$"
export CHURNGUARD_DATA="$work/data" CHURNGUARD_REPORTS="$work/reports"
CHURNGUARD_UID="$(id -u)" CHURNGUARD_GID="$(id -g)"
export CHURNGUARD_UID CHURNGUARD_GID
compose=(docker compose -f "$(dirname "$0")/../compose.yaml")

cleanup() {
    if [ "$1" != 0 ]; then "${compose[@]}" logs --tail 40 || true; fi
    "${compose[@]}" down --volumes --remove-orphans >/dev/null 2>&1 || true
    rm -rf "$work"
}
trap 'cleanup $?' EXIT

mkdir -p "$work/data/source" "$work/reports"
cp data/reference/*.csv "$work/data/source/"
cp -r data/test data/reference "$work/data/"

echo "--- Starting the platform"
"${compose[@]}" up -d --no-build --wait
curl -fsS --noproxy '*' http://127.0.0.1:8000/ready && echo

echo "--- Prefect has scheduled the flows"
scheduled=0
for _ in $(seq 1 15); do
    scheduled="$(curl -fsS --noproxy '*' -X POST http://127.0.0.1:4200/api/flow_runs/count \
        -H 'Content-Type: application/json' -d '{"flow_runs": {"state": {"type": {"any_": ["SCHEDULED"]}}}}')"
    [ "$scheduled" -gt 0 ] && break
    sleep 2
done
echo "$scheduled scheduled runs"
[ "$scheduled" -gt 0 ]

echo "--- A month of simulated shock data arrives"
"${compose[@]}" run --rm --no-deps api simulate --months 1 --shock-month 1 >/dev/null
cp "$work"/data/simulated/batch_*.csv "$work/data/source/"

echo "--- The monitoring flow runs"
"${compose[@]}" exec -T scheduler prefect deployment run monitor/scheduled --watch --watch-timeout 300

versions="$(curl -fsS --noproxy '*' 'http://127.0.0.1:5000/api/2.0/mlflow/model-versions/search?filter=name%3D%27churnguard%27' \
    | python3 -c 'import json, sys; print(len(json.load(sys.stdin)["model_versions"]))')"
echo "$versions model versions in the registry"
[ "$versions" -eq 2 ]
curl -fsS --noproxy '*' http://127.0.0.1:8000/model \
    | python3 -c 'import json, sys; print("champion: version", json.load(sys.stdin)["version"])'

echo "--- The monitoring report of the run"
curl -fsS --noproxy '*' http://127.0.0.1:8000/monitoring | python3 -c '
import json, sys
summary = json.load(sys.stdin)
flagged = [column for column, test in summary["data_drift"]["evidently"].items() if test["drifted"]]
print(summary["decision"], "| Evidently flags:", ", ".join(flagged))
assert "Balance" in flagged'
ls "$work"/reports/monitoring/*/data_drift.html >/dev/null
echo "Compose smoke test passed"
