#!/usr/bin/env bash
# Build the Hugging Face Space as deploy.yml assembles it, start it, and
# check the demo page, the simulated year, the monitoring report and an
# analysis (written by rules: no API key here).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
space=$(mktemp -d)
trap 'docker rm -f churnguard-demo >/dev/null 2>&1 || true; rm -rf "$space"' EXIT

deploy/huggingface/assemble.sh "$space"
docker build -q -t churnguard:demo "$space" >/dev/null
docker run -d --name churnguard-demo -p 127.0.0.1:8001:8000 churnguard:demo >/dev/null

for _ in $(seq 1 60); do
    curl -fsS --noproxy '*' http://127.0.0.1:8001/ready >/dev/null 2>&1 && break
    sleep 2
done
api=http://127.0.0.1:8001
# Whole responses first: grep -q stops reading early, and curl would fail on the closed pipe
page=$(curl -fsS --noproxy '*' $api/)
[[ $page == *"<title>ChurnGuard"* ]]
test "$(curl -fsS --noproxy '*' $api/demo/timeline | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')" = 12
report=$(curl -fsS --noproxy '*' $api/monitoring/report)
[[ ${report,,} == *"<html"* ]]
curl -fsS --noproxy '*' -X POST $api/analyze -H 'Content-Type: application/json' -d '{
  "CreditScore": 619, "Geography": "Germany", "Gender": "Female", "Age": 58, "Tenure": 2, "Balance": 120000,
  "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 101348.88}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); assert r["source"] == "rules", r; print("risk", r["risk"], r["churn_probability"])'
echo "Demo smoke test passed"
