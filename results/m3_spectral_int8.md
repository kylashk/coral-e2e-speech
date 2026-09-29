# The spectral vocoder in INT8, on the Edge TPU

The step-175,000 spectral vocoder from `results/m3_inflect_distillation.md`,
exported to streaming INT8 and compiled for the Edge TPU. It compiles with
every operation on the accelerator. As trained, INT8 destroyed it: 1.9dB
against the float model with the same weights. Two range fixes bring that to
8.9dB, and to 0.659 mel against the recording, where float scores 0.551.

## What runs where

The network runs on the accelerator and emits, per 10ms frame, log magnitude,
cosine and sine for 257 bins. `exp` does not map to the Edge TPU (ADR 0010),
so the host expands and inverts in numpy (`coral_speech/istft.py`), because
the Pi runs tflite-runtime without TensorFlow. The numpy inversion matches
`spectral.inverse_transform` sample for sample across chunk boundaries
(`tests/test_istft.py`).

The three heads leave the model as one tensor of 771 channels. The runtime's
session expects one output plus states, and cosine and sine share a shape and
a range, so as separate outputs a reordering would pass every check and
produce noise. One INT8 tensor has one scale, so `spectral.pack` maps the log
magnitude's clamp range, [-11.5, 6], onto [-1, 1], where tanh already puts
cosine and sine. That is the same 17.5 / 255 step it would get as a tensor of
its own.

## Compilation

`tools/export_spectral.py`, 16-frame chunks, calibrated on 16 synthesised
utterances.

| | on-chip | off-chip | subgraphs | operations on CPU |
|---|---|---|---|---|
| vocoder alone | 3.59MiB | 36KiB | 1 | 0 of 69 |
| co-compiled with ASR segment 0 | 2.59MiB + 3.60MiB, 1.68MiB left | 14KiB + 4KiB | 1 each | 0 |

The mu-law vocoder took 3.77MiB beside segment 0 and left 958KiB.
`VOCODER=... OUT=build/duplex_spectral ./tools/compile_duplex.sh` builds the
pair.

## What INT8 costs

`tools/spectral_quantization_gap.py` on 16 held-out utterances. Float and INT8
run the same weights through the same host inversion, so the difference is
quantisation alone, and their waveforms stay phase aligned.

| model | INT8 vs recording, mel | INT8 vs float, SNR | clipping's own cost, float SNR |
|---|---|---|---|
| float | 0.551 | | |
| INT8 as trained | 1.019 | 1.9dB | |
| + tanh input clamped at ±4 | 0.946 | 5.5dB | |
| + residual clipped at 99.9th percentile | **0.659** | **8.9dB** | 28.5dB |
| + residual clipped at 99.5th | 0.674 | 9.3dB | 11.7dB |
| + residual clipped at 99th | 0.769 | 7.1dB | 7.4dB |

The 99.9th percentile is kept. Below it, clipping costs the float model more
than it saves INT8, as it did for the mu-law vocoder (`results/m3_int8.md`).
The first two rows of `m3_spectral_quantization_gap.jsonl` share a model name:
the first is before the tanh clamp.

## Why

The residual stream grows block by block, and INT8 has to cover its outliers.
Absolute values on the calibration audio:

| point | max | 99.9th percentile | median |
|---|---|---|---|
| block 0 sum | 6.9 | 4.8 | 0.6 |
| block 5 sum | 23.1 | 11.2 | 1.3 |
| block 6 sum | 78.2 | 45.7 | 1.9 |
| block 7 sum | 262.0 | 58.8 | 2.3 |
| cosine head, before tanh | 78.1 | 17.8 | 1.5 |

The converter covered block 7's sum with a step of 1.67 on a median of 2.3,
and the final activation that feeds all three heads with a step of 0.64.
The cosine and sine inputs moved in steps of 0.45, where tanh changes across
about -2 to 2.

The magnitude head was already fine. The converter carries a `clip_by_value`
range back into the convolution that feeds it, [-11.51, 6.61], so the clamp
bounded its INT8 range as well as its values. That is why a clamp before tanh
works too: `spectral.TANH_LIMIT` bounds the cosine and sine inputs at ±4, which
changes their outputs by under 0.0007 and narrows their INT8 range from about
117 to 8. It is part of the model, as the magnitude clamp is, so training sees
it too.

The residual stream gets percentile clipping at 25 tap points, measured on the
calibration audio (`--clip-percentile`). The limits sit beside the model in
`.clip.json`.

## What is left

About 0.10 mel between clipped float (0.559) and INT8 (0.659), which is
quantisation itself rather than range. Quantisation-aware training addresses
that, and needs a GPU.

Later: most of it was range after all. The clips never reached the pointwise
convolutions' INT8 ranges; FakeQuant taps fix that and bring INT8 to 0.617, and
quantisation-aware training did not beat that on the ASR round trip
(`results/m3_spectral_qat.md`).

## Audio sets

Synthesised with Inflect-Micro-v2 in its ONNX form (seed 7, variation 0.667,
speakable casing) and resampled to 16kHz. Calibration: 16 sentences drawn with
seed 0 from the first 2,603 dev-clean rows, the vocoder's training split.
Evaluation: the first 16 of the last 100, its held-out split. The script that
made them ran outside the repository; `tools/inflect_server.py` at commit
faa6a5f can regenerate them.
