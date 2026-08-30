#!/usr/bin/env bash
# Compiles every probe and keeps the compiler's own report as the evidence.
#
# Each probe is compiled alone so that one unsupported operation cannot hide
# behind another. edgetpu_compiler -s prints the per-operation mapping, which is
# the whole point of the exercise.
set -euo pipefail

IMAGE=coral-edgetpu-compiler
REPORTS=build/probe_reports

docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker

rm -rf "$REPORTS"
mkdir -p "$REPORTS"

docker run --rm --platform linux/amd64 -v "$PWD:/work" "$IMAGE" '
  edgetpu_compiler --version | tee build/probe_reports/_version.txt
  for f in build/probes/*.tflite; do
    name=$(basename "$f" .tflite)
    edgetpu_compiler -s -o build/probe_reports "$f" \
      > "build/probe_reports/$name.stdout" 2>&1 || true
  done
'

echo "reports in $REPORTS"
