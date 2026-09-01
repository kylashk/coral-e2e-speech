# ADR 0005: Streaming state, not compute, is what keeps the encoder convolutional

Status: accepted
Date: 2026-08-31

## Context

ADR 0004 established that attention compiles to the Edge TPU, and kept the
convolution-only encoder on a streaming argument it explicitly labelled a
hypothesis: that a convolution stack ships less state across USB per call than
an attention block would. `tools/budget.py` now measures it.

The Edge TPU has no variable operations, so all recurrent state lives on the
host and crosses USB twice per call, once in and once out. For a model invoked
every 40 to 80ms this sits directly on the latency critical path, and it is
independent of how small the weights are.

## Measurement

From `results/budget.md`, comparing the all-convolution encoder against a hybrid
that keeps the same convolutional subsampling and replaces the depth with
attention over a window matched to the convolution receptive field:

| config | all-conv state | hybrid state | attention layers | ratio |
|---|---|---|---|---|
| `single_tpu` | 28.8KiB | 567.4KiB | 20 | 19.7x |
| `dual_tpu` | 45.8KiB | 918.5KiB | 20 | 20.1x |

## Decision

The encoder stays convolutional, now on measured grounds rather than a guess.

Kernel size drops to 5 throughout. Kernel width buys receptive field cheaply in
parameters and expensively in state: an earlier draft with kernels of 13 to 23
reached 15.8 seconds of left context for 192KiB of state per call. Kernel 5
reaches 3.5 seconds for 45.8KiB at the same 9M parameters, and 3.5 seconds is
already more left context than a streaming ASR encoder can use.

## Two ways this measurement was nearly wrong

The first version of the comparison put the whole convolution stack against a
single attention layer's KV cache over a one second window, and reported that
attention ships three times *less* state. Both halves of that were unfair. A KV
cache is held per attention layer exactly as convolution state is held per
sub-block, and a one second window does not see the same context as a 3.5 second
convolution stack. Correcting both flipped the ratio from 0.3x to 20x.

The lesson is the same one M0a taught: the probe or the metric is as likely to
be wrong as the hardware, and a result that confirms the previous decision
deserves more scrutiny than one that overturns it, not less.

## Consequences

- Attention stays available for a small number of layers at the very top of the
  stack, where the state cost is one KV cache rather than twenty. Whether that
  buys accuracy is an M2 experiment, not an architecture decision.
- State per call is now a first class number in `results/budget.md` and any
  config change is checked against it.
- 3.5 seconds of left context at 8x subsampling is the operating point. Neither
  the context nor the state cost has been validated against word error rate,
  because no model has been trained yet.
