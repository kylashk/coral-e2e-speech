# INT8 quantisation gap

Measured with `tools/quantization_gap.py`.

## Method

A small encoder is overfitted to eight utterances until CTC loss reaches 0.0006,
so it transcribes them perfectly in float. The same weights are then exported to
fully INT8 TFLite, calibrated on real activations from those utterances, and the
same audio is streamed through with host-owned ring buffers. Any error the INT8
model makes is quantisation damage, separated from training quality.

The INT8 model runs on the TFLite reference interpreter. The Edge TPU executes
the same INT8 kernels, so this measures the arithmetic rather than the hardware.

## Result

| model | WER | errors |
|---|---|---|
| float | 0.0000 | 0/16 |
| INT8, real calibration | 0.0000 | 0/16 |

Mean absolute logit difference: 0.1187.

Post-training quantisation costs nothing measurable at the decode level for this
architecture. Quantisation-aware training is therefore not needed yet, which was
the main open risk in the plan.

## Two calibration traps found on the way

**Noise calibration is wrong, not merely approximate.** The export path
originally drew standard normal values for every input, including the ring
buffers. Activations after ReLU6 are non-negative and bounded, so noise sets the
quantisation range of every state tensor from a distribution the model never
produces. `--calibrate` now streams real audio through the float model and
captures the actual values each segment sees.

**Real zero is the zero point, not the zero byte.** Initialising INT8 ring
buffers with zeros injects an offset of `-zero_point * scale` into every state
at the start of every utterance. Nothing crashes and the logits stay plausible.
The first measurement of this gap reported 69% WER, and all of it was this bug.
`coral_speech.runtime.StreamingSession` owns the rule now, and
`tests/test_runtime.py` pins it against a genuinely INT8 fixture.

## Caveat

Eight utterances and a small model. This shows the architecture survives INT8,
not that a fully trained 9M model on 100 hours will show no gap at all. Re-run
once a real checkpoint exists.
