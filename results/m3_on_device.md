# M3 on the Coral: the vocoder running on the Pi

Raspberry Pi 5, one Coral USB Accelerator. The μ-law vocoder at step 95,000
(`ckpt-107`), the better of the two trained checkpoints in INT8 (see
`results/m3_int8.md`), clipped at the 99.9th percentile. Copy synthesis on 16
dev-clean utterances: each recording's log-mel goes in and audio comes out.
`tools/vocode.py`, raw data in `results/m3_on_device.jsonl`.

The host path runs on the Pi without TensorFlow: the numpy log-mel frontend,
μ-law expansion, and streaming PQMF synthesis in `coral_speech/synthesis.py`.

## It runs in real time

| per 160ms chunk | |
|---|---|
| Edge TPU invoke, p50 | 10.28ms |
| whole host path, p50 | 10.80ms |
| whole host path, p99 | 11.34ms |
| whole host path, max | 31.14ms |
| missed deadlines | **0 of 773** |

About 15 times faster than real time. Expansion and synthesis on the Pi's CPU
cost about 0.5ms per chunk. The maximum is the first call, which loads the model
onto the accelerator. The Pi measured 49.4C, with only the sticky throttle flags
recorded in `results/m2_hardware.md`.

## The accelerator's arithmetic costs a little more than the CPU's

| | mel distance to recording |
|---|---|
| INT8 on the Pi's CPU | 1.039 |
| INT8 on the Edge TPU | **1.118** |

The CPU figure matches the 1.038 measured with TensorFlow's interpreter on the
pod, so the Pi's host path adds nothing. The Edge TPU's own fixed-point kernels
are a further 0.08 mel: its audio and the CPU INT8 audio agree at 13.5dB SNR,
0.607 mel apart. The encoder tolerated the same kind of difference without a
measurable change in word error rate (`results/m2_hardware.md`); a waveform does
not have an argmax to hide it behind.

For scale, the float model scores 0.723 on these utterances.

## Not yet verified

- Listening. The numbers are mel distance and SNR on 16 utterances.
- Speech in and speech out together. This runs the vocoder alone on one
  accelerator. Running it beside the ASR encoder means co-compiling it with
  encoder segment 0, per ADR 0008, and measuring that binary again.
