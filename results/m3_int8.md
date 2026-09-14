# M3: getting the vocoder through INT8

The `wide` vocoder, 3.90M parameters, 16 mel frames per call. INT8 runs on the
TFLite reference interpreter, which executes the same INT8 arithmetic as the Edge
TPU, so these numbers measure quantisation rather than hardware. Every row scores
the same 16 dev-clean utterances of at least 4 seconds, calibrated on
train-clean-100. Raw data in `results/m3_quantization_gap.jsonl`.

Two measures. **Mel distance** is the mean absolute log-mel difference in the
frontend's own units. **INT8 against float SNR** is a waveform comparison, which
means something here only because both models run identical weights from
identical states and so stay phase aligned.

## Where it ended up

At matched float quality, the linear run's best checkpoint against the μ-law
run's, both clipped at the 99.9th percentile:

| model | float | clipped float | INT8 | INT8 penalty | INT8 vs float |
|---|---|---|---|---|---|
| linear, host synthesis (`ckpt-84`) | 0.715 | 0.729 | 1.959 | +1.24 | 12.2dB |
| linear, filterbank in graph (`ckpt-84`) | 0.715 | 0.729 | 1.843 | +1.13 | 12.1dB |
| **μ-law, host synthesis (`ckpt-107`)** | 0.723 | 0.742 | **1.038** | **+0.32** | **13.9dB** |

μ-law companding removes about three quarters of the INT8 penalty, and wins on
waveform SNR as well.

## How it got there

Each step was measured before the next was chosen.

**1. The first INT8 export lost most of the audio, and the harness was not why.**
At the step 15,000 checkpoint, INT8 scored 2.366 mel with the filterbank in the
graph and 2.202 with float synthesis on the host, against 0.859 float, at 7.7 to
7.8dB against float. Several state tensors share a shape, so crossed ring buffers
were the first suspect. `tests/test_vocoder_export.py` streams an unquantised
TFLite export through the same runtime and matches TensorFlow to 1e-4, which
rules that out.

**2. No layer quantises badly; ranges do.** The quantisation debugger found every
one of 85 tensors rounding at 0.27 to 0.32 of a step, against 0.29 for ideal
rounding (`m3_quantization_layers.csv`). But the first stage's residual stream
reaches a maximum of 150 with a 99.9th percentile near 32 and a median near 8
(`m3_activation_ranges.csv`), so its INT8 step was about one unit. Clipping every
tap point at a measured percentile:

| clip | INT8 vs float | mel to recording | clipping's own cost to float |
|---|---|---|---|
| none | 7.8dB | 2.202 | |
| 99.99th percentile | 14.9dB | 2.015 | 41.4dB |
| **99.9th percentile** | **15.7dB** | **1.925** | 25.7dB |
| 99th percentile | 10.5dB | 1.870 | 12.1dB, too aggressive |

`MINIMUM` and `clip_by_value` both compile to one Edge TPU subgraph.

**3. After clipping, the 8-bit output was the whole remaining problem.**
Quantising only the float model's output to the INT8 model's scale scored 1.961
mel against 1.925 for the full INT8 model (`m3_output_resolution.txt`). The
subbands leave tanh with 256 levels spread linearly over [-1, 1], so quiet
passages get a handful. The damage sat in the quieter half of frames: 2.598 there
against 1.325 in the louder half.

**4. μ-law companding fixed the output.** The network's tanh output is read as
companded subbands and expanded on the host, as 8-bit telephony does. Training
resumed from step 83,000 of the linear run with the loss taken after expansion,
and was back at the linear run's dev mel distance by step 100,000. Quantising
only its output now costs 0.764 against 0.742 clipped float
(`m3_output_resolution_mulaw.txt`).

## What is left

The remaining +0.30 is INT8 arithmetic inside the generator, not the output, and
it is still concentrated in quiet frames: 1.153 in the quieter half against 0.702
float, and 0.923 against 0.781 in the louder half. Quantisation-aware training is
the next lever if it is worth pulling.

## Consequences for deployment

- A μ-law model has to synthesise on the host, because expansion needs `LOG` and
  `ABS`, which the compiler does not map, and synthesis has to follow expansion.
  The in-graph filterbank measured in `m3_feasibility.md` is no longer an option.
- Clip limits are written beside each export as `.clip.json`, and the graph gains
  a `MINIMUM` and a `MAXIMUM` at every tap point.

## Training to the end made INT8 worse

The μ-law run finished 200,000 steps with a best dev mel distance of 0.607 at
step 195,000 (`ckpt-221`). Measured the same way as the step 95,000 checkpoint:

| | step 95,000 (`ckpt-107`) | step 195,000 (`ckpt-221`) |
|---|---|---|
| float | 0.723 | 0.615 |
| clipped float | 0.742 | 0.646 |
| output quantised only | 0.764 | 0.674 |
| INT8 | **1.038** | 1.136 |
| INT8 vs float | 13.9dB | 12.0dB |

The output still costs about 0.03. The generator's internal INT8 arithmetic grew
from about +0.27 to +0.46, in the louder half of frames (0.923 to 0.991) and the
quieter half (1.153 to 1.282) alike. Longer training made the model more
sensitive to quantising its activations, so the earlier checkpoint is the better
one to deploy in INT8, and quantisation-aware training is now the lever that
matters most.

## On the accelerator

The clipped μ-law export compiles fully: one subgraph, 3.77MiB on-chip, 7KiB
off-chip, nothing unmapped, with all 32 `MINIMUM` and 32 `MAXIMUM` ops mapped.
Streaming on one Coral, 300 runs, raw data in `results/m3_latency.jsonl`:

| export | p50 | p99 | real time per 160ms call |
|---|---|---|---|
| unclipped | 8.37ms | 8.65ms | 5.2% |
| clipped, μ-law | 10.38ms | 10.79ms | 6.5% |

Clipping costs 2.0ms per call, 24%, and leaves about 15x headroom. Both are
above the 2.82ms in `m3_feasibility.md` because that probe carried no state; the
streaming model moves 37.6KB in and 39.2KB out on every call.

## Not yet verified

- Listening. Everything above is mel distance and SNR on 16 utterances, and no
  one has formally compared these by ear.
- The Edge TPU's own output. These quality numbers come from the reference
  interpreter; the accelerator's fixed-point kernels differ slightly, as they did
  for the encoder, and have not been compared sample for sample here.
