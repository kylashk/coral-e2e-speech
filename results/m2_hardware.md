# M2 on hardware: the trained model running on Coral Edge TPUs

Raspberry Pi 5 with two Coral USB Accelerators on a powered USB 3 hub,
libedgetpu1-std, tflite-runtime 2.14.0. Encoder split after block 4, one segment
per accelerator, 80ms chunks. Weights are the 464-hour checkpoint,
`checkpoints/train_460/best/ckpt-62` at step 95,000.

## The claim, and its evidence

> All learned computation runs on the Edge TPU. The compiled model has zero
> operations mapped to CPU.

From `results/encoder_compilation.md`, both segments of the trained model:

| segment | size | ops | subgraphs | on-chip | off-chip | unmapped |
|---|---|---|---|---|---|---|
| `dual_tpu_chunk8_seg0` | 2.71MiB | 54 | 1 | 2.59MiB | 14.00KiB | none |
| `dual_tpu_chunk8_seg1` | 6.41MiB | 52 | 1 | 6.27MiB | 10.00KiB | none |

One subgraph each and nothing unmapped. The host runs the log-mel filterbank,
CTC decoding and the n-gram language model, none of which are neural network
operations.

## Accuracy

Whole subsets, every utterance inside the manifest's 17-second cap. These are
the same 2,590 and 2,466 utterances the off-device figures in
`results/m2_wer_460h.md` were measured on, with the same fusion weights: beam
16, alpha 0.6, beta 3.0.

| set | decoder | float, batch, GPU | INT8 streaming, 2x Edge TPU | gap |
|---|---|---|---|---|
| dev-clean, 47,801 words | greedy | 20.26% | 20.49% | +0.23 |
| dev-clean | beam + 4-gram LM | 13.77% | 13.99% | +0.22 |
| test-clean, 44,240 words | greedy | 20.72% | 21.11% | +0.39 |
| test-clean | beam + 4-gram LM | 14.02% | **14.32%** | +0.30 |

Everything that separates the two columns costs between 0.22 and 0.39 points:
INT8 quantisation, streaming with 80ms of lookahead instead of the whole
utterance, ring buffers carried across calls, and the accelerator's fixed-point
kernels. Language model fusion is worth 6.8 points on hardware, close to the
6.7 it is worth in float, so the gain does not come from float headroom the
accelerator lacks.

The 100-utterance subsets used during bring-up ran several points pessimistic,
because a duration-sorted manifest puts the shortest utterances first and short
utterances carry the worst word error rate. On dev-clean the first 100 scored
20.54% where the full 2,590 score 13.99%.

## Latency

Timed around `StreamingPipeline.transcribe`, so the figure covers quantising the
input, both `invoke()` calls, marshalling state between the accelerators, and
dequantising 1024-wide logits. It excludes the filterbank and the decoder.

| | dev-clean | test-clean |
|---|---|---|
| Encoder per 80ms chunk | 4.63ms | 4.65ms |
| Real-time factor | 0.058 | 0.058 |

Roughly 17x faster than real time. Splitting the encoder is what buys that:
segment 0 alone runs in 2.25ms and segment 1 alone in 2.34ms, and the two on
their own accelerators take 4.77ms together (`results/m0b_latency.jsonl`, the
`464h_chunk8` rows). Pointed at one accelerator, the device swaps weights every
call: 39.47ms per 160ms chunk in `results/m0b_latency.md`.

## The 5V rail sags under sustained two-accelerator load

`vcgencmd get_throttled` read `0x0` before the run and `0x50000` after, which is
bit 16 (under-voltage has occurred) and bit 18 (throttling has occurred). The
kernel log holds 48 `Undervoltage detected` events between 21:13 and 21:42, all
of them inside the 35-minute run, and none earlier in the same five-day uptime.
The Pi measured 49.9C afterwards and 5.03V at idle, so this is supply sag under
load rather than heat.

It did not distort the numbers above. Word error rate is unaffected because
throttling changes speed and not arithmetic, and the encoder latency measured
here is the same 4.65ms measured on an idle machine during bring-up, so the
effect is below the resolution of the measurement. It is recorded because a
longer or heavier run on this power supply could be affected, and because
"nothing throttled" was claimed here before it was true.
