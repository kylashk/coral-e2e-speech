# M3 feasibility: can a vocoder run on an Edge TPU at all

Two questions had to be answered before spending anything on training. Does the
compiler accept a generator, and can it keep up with 16,000 samples a second.
Both are now measured rather than estimated.

Geometry throughout: 16 mel frames at a 10ms hop, so one call covers 160ms of
audio. Four subbands at 4kHz, upsampled 40x as 5 then 4 then 2, recombined by a
fixed PQMF synthesis filter into 2,560 samples of 16kHz audio.

The generator is shaped as a SEANet decoder: each stage is a transposed
convolution with kernel twice its stride, then residual units of a dilated
kernel-7 convolution and a pointwise convolution at dilations 1, 3 and 9. SEANet
uses ELU and most published generators use LeakyReLU. The compiler maps neither,
so every activation here is ReLU.

## It maps, with nothing left on the host

From `results/op_support.md`, compiler 16.0.384591198:

| probe | on-chip | off-chip | subgraphs | unmapped |
|---|---|---|---|---|
| `transpose_conv_wide` | 439.00KiB | 0.00B | 1 | none |
| `block_residual_relu` | 390.00KiB | 0.00B | 1 | none |
| `block_pqmf_synthesis` | 1.00KiB | 0.00B | 1 | none |
| `block_vocoder_generator` | 1.04MiB | 0.00B | 1 | none |
| `block_vocoder_generator_wide` | 3.76MiB | 0.00B | 1 | none |
| `block_vocoder_full` | 1.04MiB | 0.00B | 1 | none |

`block_vocoder_full` is the generator and the filterbank in one graph, mel frames
to audio. One subgraph means the compiler never cut it, so no stage falls to the
CPU. The 512-channel version still fits with 3.49MiB of SRAM to spare.

The existing `transpose_conv` probe had been 32 channels producing 128 samples.
It proved the operation exists and nothing about a generator, where tensors grow
along the time axis at every stage. That is why these were added at real widths
before any training was considered.

## It is far faster than it needs to be

Measured on one accelerator, 200 runs each, raw data in `results/m3_latency.jsonl`.
The budget for real time is 160ms, the audio each call produces.

| model | p50 | p99 | cold | real time used | faster than real time |
|---|---|---|---|---|---|
| `block_vocoder_generator` | 2.71ms | 2.75ms | 7.39ms | 1.7% | 59x |
| `block_vocoder_full` | 2.82ms | 2.84ms | 7.55ms | **1.8%** | 57x |
| `block_vocoder_generator_wide` | 5.29ms | 5.37ms | 20.72ms | 3.3% | 30x |
| `block_pqmf_synthesis` alone | 0.40ms | 0.42ms | 0.57ms | 0.2% | |

`results/vocoder_budget.md` projects 15.1% of real time by scaling the encoder's
measured cost by arithmetic. The measurement is 1.8%, eight times better, for the
reason the projection states: the accelerator is not throughput bound, so a model
with more arithmetic does not take proportionally longer.

Two consequences.

**Width is nearly free.** 3.8 times the parameters cost 1.95x the time. Compute is
not what limits this model, so there is no reason to start narrow.

**Keep the filterbank inside the graph.** PQMF synthesis as its own model costs
0.40ms per call. Folded into the generator it costs 0.11ms, the difference
between `block_vocoder_full` and `block_vocoder_generator`. A separate invoke
pays the USB round trip again for arithmetic that is almost free.

Together with the ASR encoder at 5.8% of real time, speech in and speech out
would use roughly 7.6% of real time across two accelerators.

Temperature stayed between 48.0C and 50.1C. `get_throttled` read `0x50000`, which
is the sticky pair of flags recorded in `results/m2_hardware.md`; the low bits are
clear, so nothing was throttling during these runs.

## SEANet against the first draft

The first draft used residual units of two kernel-3 convolutions. Moving to the
SEANet unit, a dilated kernel-7 convolution and a pointwise one, costs little:

| | first draft | SEANet shape |
|---|---|---|
| parameters | 0.91M | 1.03M |
| streaming state per call | 8.1KiB | 18.1KiB |
| `block_vocoder_full` p50 | 2.67ms | 2.82ms |
| `block_vocoder_generator_wide` p50 | 4.89ms | 5.29ms |

State more than doubles because the dilated convolution's history grows with its
kernel, and the pointwise convolution needs none. At 18.1KiB it is still under
half the encoder's 45.8KiB. The first draft's rows are kept in
`results/m3_latency.jsonl` under their unprefixed labels.

## What is still unknown

Nothing here says the audio will sound acceptable. INT8 activations through 40x
learned upsampling is the real risk, and vocoders are far more sensitive to
quantisation than a CTC encoder: the encoder only has to keep an argmax on the
right side of a decision boundary, while a vocoder's output is the waveform
itself. The quantisation gap measured for the encoder in
`results/quantization_gap.md` says nothing about this.

That question needs a trained model, which is the next step. The compiler and the
clock have both stopped being reasons not to.
