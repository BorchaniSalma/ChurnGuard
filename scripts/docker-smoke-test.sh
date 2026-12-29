#!/usr/bin/env bash
# Check a ChurnGuard image end to end: train, promote and serve a model in
# containers, with the data and the registry mounted from a temporary folder,
# then ask the API for a prediction.
#
# Usage: scripts/docker-smoke-test.sh [image]   (default: churnguard:dev)
set -euo pipefail

image="${1:-churnguard:dev}"
work="$(mktemp -d)"
name="churnguard-smoke-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

mkdir -p "$work/data/source" "$work/mlruns"
cp data/reference/*.csv "$work/data/source/"
cp -r data/test "$work/data/test"

# The same user as the folder's owner, so the container can write to it.
# A small model keeps the test fast.
run=(docker run --rm --user "$(id -u):$(id -g)"
    -v "$work/data:/app/data" -v "$work/mlruns:/app/mlruns"
    -e CHURNGUARD_MODEL__MAX_ITER=40 "$image")

"${run[@]}" ingest
"${run[@]}" train
"${run[@]}" promote
"${run[@]}" models

docker run -d --name "$name" --user "$(id -u):$(id -g)" -p 127.0.0.1:8000:8000 \
    -v "$work/data:/app/data" -v "$work/mlruns:/app/mlruns" "$image" >/dev/null

echo "Waiting for the container to be healthy..."
for _ in $(seq 1 30); do
    status="$(docker inspect --format '{{.State.Health.Status}}' "$name")"
    [ "$status" = healthy ] && break
    sleep 2
done
if [ "$status" != healthy ]; then
    docker logs "$name"
    echo "Container is $status" >&2
    exit 1
fi

curl -fsS --noproxy '*' http://127.0.0.1:8000/ready
echo
curl -fsS --noproxy '*' -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "customers": [{"CreditScore": 619, "Geography": "Germany", "Gender": "Female", "Age": 58, "Tenure": 2,
                 "Balance": 120000, "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0,
                 "EstimatedSalary": 101348.88}]}'
echo
curl -fsS --noproxy '*' -X POST 'http://127.0.0.1:8000/explain?top=2' -H 'Content-Type: application/json' -d '{
  "customers": [{"CreditScore": 619, "Geography": "Germany", "Gender": "Female", "Age": 58, "Tenure": 2,
                 "Balance": 120000, "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0,
                 "EstimatedSalary": 101348.88}]}'
echo
curl -fsS --noproxy '*' -X POST http://127.0.0.1:8000/analyze -H 'Content-Type: application/json' -d '{
  "CreditScore": 619, "Geography": "Germany", "Gender": "Female", "Age": 58, "Tenure": 2, "Balance": 120000,
  "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 101348.88}'
echo
echo "Smoke test passed"
