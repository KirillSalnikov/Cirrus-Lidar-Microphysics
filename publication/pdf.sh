#!/usr/bin/env bash
# Build from any directory. The plates in docs/plots are produced by publication.build.
set -euo pipefail
cd "$(dirname "$0")/.."
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
for pass in 1 2; do
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$build" publication/guide.tex >"$build/run.log" || { tail -30 "$build/run.log"; exit 1; }
done
if grep -E 'PAGE MISMATCH|Overfull|Missing character|undefined references' "$build/run.log"; then
  exit 1
fi
grep 'Output written' "$build/run.log"
cp "$build/guide.pdf" docs/cirrus-manual.pdf
