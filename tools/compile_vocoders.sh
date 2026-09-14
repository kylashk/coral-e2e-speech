#!/usr/bin/env bash
# Compiles exported vocoders and keeps the reports as evidence.
set -euo pipefail

IMAGE=coral-edgetpu-compiler
REPORTS=build/vocoder_reports

if [ "${REBUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker
fi

mkdir -p "$REPORTS"

docker run --rm --platform linux/amd64 -v "$PWD:/work" "$IMAGE" '
  for f in build/vocoders/*.tflite; do
    name=$(basename "$f" .tflite)
    edgetpu_compiler -s -o build/vocoder_reports "$f" \
      > "build/vocoder_reports/$name.stdout" 2>&1 || true
  done
'
echo "reports in $REPORTS"
