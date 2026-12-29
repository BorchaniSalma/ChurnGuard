#!/usr/bin/env bash
# Assemble the Hugging Face Space in a folder: the committed sources and
# reference data, the Space card, and the project's Dockerfile with the demo
# stage appended. Used by the deploy workflow, and to try the Space locally:
#   deploy/huggingface/assemble.sh /tmp/space && docker build /tmp/space
set -euo pipefail
out=${1:?usage: assemble.sh OUTPUT_DIR}
cd "$(git rev-parse --show-toplevel)"
rm -rf "$out" && mkdir -p "$out"
# Committed files only: nothing local or ignored reaches the Space
git archive HEAD src pyproject.toml uv.lock churnguard.toml data/reference data/test | tar -x -C "$out"
cp deploy/huggingface/README.md "$out/README.md"
cp deploy/huggingface/dockerignore "$out/.dockerignore"
cat Dockerfile deploy/huggingface/Dockerfile.demo > "$out/Dockerfile"
echo "Space assembled in $out"
