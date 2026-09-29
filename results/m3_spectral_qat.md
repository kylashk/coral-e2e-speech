# The spectral vocoder's INT8 gap: an export fix, and quantisation-aware training

`results/m3_spectral_int8.md` left 0.10 mel between the clipped float vocoder
(0.559) and INT8 (0.659) on 16 held-out utterances, and put it down to
quantisation itself. Most of it was the export. Quantising each tap with a
FakeQuant op instead of `clip_by_value` brings INT8 to 0.617 with the same
weights, and that export is what ships. Quantisation-aware training, tried
three ways, reached 0.607 at best but made the speech less intelligible to the
ASR, so it does not ship.

Raw data: `m3_spectral_quantization_gap.jsonl` (the last row, labelled
`export`), `m3_spectral_qat_gap.jsonl`, and the rows of `m4_round_trip.jsonl`
and `m4_a2a.jsonl` whose vocoder is the fixed or the QAT export.

## The export fix

The converter did not carry a clip's range into every tensor. It used the
clipped range for the prologue, the dilated convolutions and the residual
sums, and the unclipped calibration range for all eight pointwise
convolutions, up to 4.2 times wider:

| tap | clip limit | INT8 range span | should be |
|---|---|---|---|
| block 1 pointwise | 2.24 | 13.75 | 4.48 |
| block 2 pointwise | 1.50 | 12.60 | 2.99 |
| block 5 pointwise | 7.94 | 27.25 | 15.89 |
| block 7 pointwise | 47.32 | 166.17 | 94.63 |

A FakeQuant op both clamps and fixes the range the converter uses
(`coral_speech/quantize.py`, pinned by `tests/test_quantize.py`). A tap whose
only reader is a ReLU now gets the ReLU fused in and is quantised over
[0, limit], which is finer again. The 50 MINIMUM and MAXIMUM ops the clips
compiled to are gone; 6 remain from the heads' clamps.

| same weights, 16 held-out utterances | INT8 vs recording, mel | INT8 vs float, SNR |
|---|---|---|
| clip taps, as deployed before | 0.659 | 8.9dB |
| FakeQuant taps | **0.617** | **11.0dB** |
| clipped float, the ceiling | 0.559 | |

The 99.9th percentile is still the right clip. With the ranges honoured,
99.5 scores 0.665 and 99 scores 0.766, because tighter clips cost the float
model more than INT8 gains. Compiled beside ASR segment 0, the vocoder takes the
same 3.60MiB and leaves the same 1.68MiB, with all 63 operations on the Edge
TPU (69 before).

Before the fix, simulating INT8 in float reproduced 0.071 of the 0.100 gap;
after it, simulation (0.630) and the real model (0.617 to 0.635, depending on
how ReLUs fuse) agree. So training against the simulation trains against the
real error.

## Quantisation-aware training

Each run fine-tunes the step-175,000 checkpoint on the 9,799-sentence
distilled corpus (`results/m4_text_to_mel.md`), through per-channel weight
rounding and FakeQuant taps at the 99.9th-percentile limits, on one L40S.
Checkpoints were exported at those limits and scored on the same 16 held-out
utterances.

| run | recipe | held-out INT8, mel | what happened |
|---|---|---|---|
| 1 | GAN losses, fresh Adam, 5e-5 | not exported | float model 0.555 to 0.657 on distil-dev crops in 2,500 steps; stopped at 3,550 |
| 2 | GAN losses, the run's own Adam state, 1.5e-5 | 0.642 at 2,500 | flat to 5,000; stopped |
| 3 | distilled: match ckpt-105's float audio, no discriminator, 3e-5 decaying | **0.607 at 20,000** | slow, steady |

Under the GAN losses, on a new corpus, the whole model moved faster than the
rounding gap closed: in run 2 the gap to its own float model shrank from 0.066
to 0.015 while the float model got 0.08 worse. Distilling from the float
checkpoint cannot drift that way. Its loss fell from 0.468 to about 0.45 in
500 steps and stayed there, and held-out INT8 went 0.611, 0.612, 0.613,
0.609, 0.611, 0.610, 0.610, 0.607 at each 2,500 steps. Its float weights drifted
to 0.600, which does not matter, since only the INT8 model runs.

## What the ASR hears

`tools/round_trip.py`, 200 held-out sentences, 6,533 words.

| vocoder | Mac: Inflect's mel | Mac: M4 | Pi: Inflect's mel | Pi: M4 |
|---|---|---|---|---|
| clip taps, before | 10.67% | 10.55% | 10.71% | 10.18% |
| **FakeQuant taps** | **10.49%** | **10.50%** | **10.39%** | **10.12%** |
| QAT, run 3 step 20,000 | 10.81% | 10.78% | 10.71% | 10.65% |

Inflect's own audio scores 9.83% on the Mac and 9.86% on the Pi throughout.
One point is 65 words. The fixed export is the best or tied in every column.
The QAT model is the worst for M4 on both hosts, 35 words behind the fixed
export on the Pi, although its mel distance is lower. In speech in and speech
out on the Pi (`tools/a2a.py`, the five utterances of `m4_text_to_mel.md`),
replies came back at 8 of 123 words wrong with either export and 11 of 123 with
the QAT model. First audio stayed at 42 to 49ms with all three.

## What this says

**The mel metric misled.** QAT bought 0.010 mel and lost intelligibility.
Mel distance to the recording rewards what an L1 over log-mel rewards, and the
ASR hears something else. The next vocoder change should be scored by the round
trip, not by mel alone.

**What remains is small.** INT8 sits 0.058 mel above clipped float, and the
fixed export's round trips sit 0.3 to 0.7 points of WER above Inflect's audio. Of the paths not tried, a
per-frame distillation loss and trainable clip ranges are the obvious next
ones.

## Reproducing

    .venv/bin/python tools/export_spectral.py --checkpoint build/train_spectral_inflect_cased/ckpt/ckpt-105 \
      --calibrate build/inflect_onnx/calibration --clip-percentile 99.9
    VOCODER=build/vocoders/spectral_wide_chunk16_clip99.9.tflite OUT=build/duplex_spectral_fq ./tools/compile_duplex.sh

On the Pi, `round_trip.py` and `a2a.py` take segment 0 and the vocoder from
`build/duplex_spectral_fq`. Run 3 was

    tools/train_spectral.py --config wide --subset distil-train --dev-subset distil-dev \
      --init-from ckpt-105 --quantise spectral_wide_chunk16_clip99.9.clip.json --distil \
      --steps 20000 --lr 3e-5 --warmup 0 --final-lr-fraction 0.1

and its checkpoints are in `build/train_spectral_qat3`.
