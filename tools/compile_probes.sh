#!/usr/bin/env bash
# Compiles every probe and keeps the compiler's own report as the evidence.
#
# Each probe is compiled alone so that one unsupported operation cannot hide
# behind another. edgetpu_compiler -s prints the per-operation mapping, which is
# the whole point of the exercise.
set -euo pipefail

IMAGE=coral-edgetpu-compiler
REPORTS=build/probe_reports

# The image pins a released compiler and never changes, so rebuilding it on every
# run only adds a network dependency to a step that does not need one. Set
# REBUILD=1 to force it.
if [ "${REBUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker
fi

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
