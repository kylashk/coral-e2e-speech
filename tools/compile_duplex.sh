#!/usr/bin/env bash
# Co-compiles ASR encoder segment 0 with the vocoder, for speech in and speech
# out on two accelerators.
#
# Segment 0 (2.59MiB) and the vocoder (3.77MiB) share one accelerator; segment 1
# (6.27MiB) keeps the other to itself, as the binary already deployed in
# results/m2_hardware.md. Compiled together, a pair that fits costs the same as
# two accelerators (ADR 0008). Compiled separately, the two would evict each
# other on every call.
#
#   VOCODER=build/vocoders/spectral_wide_chunk16.tflite OUT=build/duplex_spectral \
#     ./tools/compile_duplex.sh
set -euo pipefail

IMAGE=coral-edgetpu-compiler
OUT=${OUT:-build/duplex}
SEGMENT0=build/encoders/dual_tpu_chunk8_seg0.tflite
VOCODER=${VOCODER:-build/vocoders/wide_mulaw_step95k_chunk16_pqmf-host_clip99.9.tflite}

if [ "${REBUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker
fi

mkdir -p "$OUT"
docker run --rm --platform linux/amd64 -v "$PWD:/work" "$IMAGE" "
  edgetpu_compiler -s -o $OUT $SEGMENT0 $VOCODER > $OUT/compile.stdout 2>&1
"
echo "co-compiled models in $OUT"
