#!/usr/bin/env bash
# Co-compiles ASR encoder segment 1 with the text-to-mel encoder and decoder
# (ADR 0011), so the second accelerator can listen and speak without swapping.
#
# Segment 0 and the vocoder share the first accelerator (compile_duplex.sh).
# Segment 1 is listed first so it keeps its 6.27MiB on-chip; the text-to-mel
# models mostly stream their parameters from host memory. The three output
# models share one parameter cache and must be deployed together.
#
#   ./tools/compile_text_to_mel.sh
set -euo pipefail

IMAGE=coral-edgetpu-compiler
OUT=${OUT:-build/text_to_mel/edgetpu}
SEGMENT1=build/encoders/dual_tpu_chunk8_seg1.tflite
ENCODER=${ENCODER:-build/text_to_mel/text_to_mel_default_encoder.tflite}
DECODER=${DECODER:-build/text_to_mel/text_to_mel_default_decoder_chunk16.tflite}

if [ "${REBUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMAGE" -f docker/edgetpu-compiler.Dockerfile docker
fi

mkdir -p "$OUT"
docker run --rm --platform linux/amd64 -v "$PWD:/work" "$IMAGE" "
  edgetpu_compiler -s -o $OUT $SEGMENT1 $ENCODER $DECODER > $OUT/compile.stdout 2>&1
"
echo "co-compiled models in $OUT"
