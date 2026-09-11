# M3 feasibility: can a vocoder run on an Edge TPU at all

Two questions had to be answered before spending anything on training. Does the
compiler accept a generator, and can it keep up with 16,000 samples a second.
Both are now measured rather than estimated.

Geometry throughout: 16 mel frames at a 10ms hop, so one call covers 160ms of
audio. Four subbands at 4kHz, upsampled 40x as 5 then 4 then 2, recombined by a
fixed PQMF synthesis filter into 2,560 samples of 16kHz audio. Every activation
is ReLU, because `LEAKY_RELU` is unsupported.

## It maps, with nothing left on the host

From `results/op_support.md`, compiler 16.0.384591198:

| probe | on-chip | off-chip | subgraphs | unmapped |
|---|---|---|---|---|
| `transpose_conv_wide` | 439.00KiB | 0.00B | 1 | none |
| `block_residual_relu` | 294.00KiB | 0.00B | 1 | none |
| `block_pqmf_synthesis` | 1.00KiB | 0.00B | 1 | none |
| `block_vocoder_generator` | 931.00KiB | 0.00B | 1 | none |
| `block_vocoder_generator_wide` | 3.27MiB | 0.00B | 1 | none |
| `block_vocoder_full` | 932.00KiB | 0.00B | 1 | none |

`block_vocoder_full` is the generator and the filterbank in one graph, mel frames
to audio. One subgraph means the compiler never cut it, so no stage falls to the
CPU. The 512-channel version still fits with 3.98MiB of SRAM to spare.

The existing `transpose_conv` probe had been 32 channels producing 128 samples.
It proved the operation exists and nothing about a generator, where tensors grow
along the time axis at every stage. That is why these were added at real widths
before any training was considered.

## It is far faster than it needs to be

Measured on one accelerator, 200 runs each, raw data in `results/m3_latency.jsonl`.
The budget for real time is 160ms, the audio each call produces.

| model | p50 | p99 | cold | real time used | faster than real time |
|---|---|---|---|---|---|
| `block_vocoder_generator` | 2.55ms | 2.62ms | 6.64ms | 1.6% | 63x |
| `block_vocoder_full` | 2.67ms | 2.69ms | 6.80ms | **1.7%** | 60x |
| `block_vocoder_generator_wide` | 4.89ms | 4.94ms | 18.36ms | 3.1% | 33x |
| `block_pqmf_synthesis` alone | 0.40ms | 0.42ms | 0.57ms | 0.2% | |

`results/vocoder_budget.md` projected 11.9% of real time by scaling the encoder's
measured cost by arithmetic. The measurement is 1.7%, seven times better, for the
reason the projection stated: the accelerator is not throughput bound, so a model
with twice the arithmetic does not take twice the time.

Two consequences.

**Width is nearly free.** Four times the parameters cost 1.9x the time, not 4x.
Compute is not what limits this model, so there is no reason to start narrow.

**Keep the filterbank inside the graph.** PQMF synthesis as its own model costs
0.40ms per call. Folded into the generator it costs 0.12ms, the difference
between `block_vocoder_full` and `block_vocoder_generator`. A separate invoke
pays the USB round trip again for arithmetic that is almost free.

Together with the ASR encoder at 5.8% of real time, speech in and speech out
would use roughly 7.5% of real time across two accelerators.

Temperature was 48.5C throughout. `get_throttled` read `0x50000`, which is the
sticky pair of flags recorded in `results/m2_hardware.md`; the low bits are clear,
so nothing was throttling during these runs.

## What is still unknown

Nothing here says the audio will sound acceptable. INT8 activations through 40x
learned upsampling is the real risk, and vocoders are far more sensitive to
quantisation than a CTC encoder: the encoder only has to keep an argmax on the
right side of a decision boundary, while a vocoder's output is the waveform
itself. The quantisation gap measured for the encoder in
`results/quantization_gap.md` says nothing about this.

That question needs a trained model, which is the next step. The compiler and the
clock have both stopped being reasons not to.
