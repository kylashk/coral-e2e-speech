#!/usr/bin/env bash
# Compiles exported encoders and keeps the reports as evidence.
#
# The compiler's own --num_segments flag is not used. It aborts on this model's
# 24 inputs, see results/num_segments_crash.txt and ADR 0006. Splitting across
# two accelerators is done in the exporter instead, with --split-after.
set -euo pipefail

IMAGE=coral-edgetpu-compiler
REPORTS=build/encoder_reports

if [ "${REBUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker
fi

mkdir -p "$REPORTS"

docker run --rm --platform linux/amd64 -v "$PWD:/work" "$IMAGE" '
  for f in build/encoders/*.tflite; do
    name=$(basename "$f" .tflite)
    edgetpu_compiler -s -o build/encoder_reports "$f" \
      > "build/encoder_reports/$name.stdout" 2>&1 || true
  done
'
echo "reports in $REPORTS"
