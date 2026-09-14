#!/usr/bin/env bash
# Co-compiles pairs of models so they can be tested sharing one accelerator.
#
# ADR 0007 says never put two models on one accelerator, but it measured a pair
# that overflowed on-chip SRAM, so it was measuring eviction. These pairs separate
# the two effects: one fits in SRAM together, one does not. Passing both models
# to one compiler invocation lets it plan a shared parameter cache; the models
# compiled alone in build/probe_reports and build/encoder_reports are the
# comparison.
set -euo pipefail

IMAGE=coral-edgetpu-compiler
OUT=build/coresidency

if [ "${REBUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker
fi

mkdir -p "$OUT/fits" "$OUT/overflows"

docker run --rm --platform linux/amd64 -v "$PWD:/work" "$IMAGE" '
  edgetpu_compiler -s -o build/coresidency/fits \
    build/probes/block_vocoder_generator.tflite \
    build/probes/block_vocoder_generator_wide.tflite \
    > build/coresidency/fits/compile.stdout 2>&1
  edgetpu_compiler -s -o build/coresidency/overflows \
    build/encoders/dual_tpu_chunk8_seg0.tflite \
    build/encoders/dual_tpu_chunk8_seg1.tflite \
    > build/coresidency/overflows/compile.stdout 2>&1
'
echo "co-compiled models in $OUT"
