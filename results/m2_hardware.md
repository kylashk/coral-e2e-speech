# M2 on hardware: the trained model running on Coral Edge TPUs

Raspberry Pi 5 with two Coral USB Accelerators on a powered USB 3 hub,
libedgetpu1-std, tflite-runtime 2.14.0. Encoder split after block 4, one segment
per accelerator, 80ms chunks.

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

300 dev-clean utterances, the same set for every row.

| decoder | WER |
|---|---|
| greedy | 41.12% |
| beam 16 + 4-gram language model | **29.67%** |

Quantisation and hardware cost nothing measurable. On an identical 100-utterance
subset:

| where | WER | errors |
|---|---|---|
| float, batch, GPU | 31.25% | 140/448 |
| INT8 streaming, CPU reference | 32.59% | 146/448 |
| INT8 streaming, 2x Edge TPU | 30.80% | 138/448 |

The spread is eight words. The accelerator's fixed-point kernels differ slightly
from TFLite's reference implementation, which is why the hardware result is not
identical to the CPU one.

These subsets are the shortest utterances of a duration-sorted manifest and run
several points pessimistic. The comparable full-set figure is 25.30% on
test-clean, measured on the training host in float.

## Latency

| | |
|---|---|
| Encoder per 80ms chunk | 9.74ms |
| Real-time factor | 0.122 |
| Pi temperature after the run | 48.8C |
| Throttle flags | 0x0 |

M0b measured 4.54ms for this same two-segment configuration. That figure timed
`invoke()` with pre-filled buffers. This one times the whole host round trip:
quantising the input, dequantising 1024-wide logits, and marshalling state
between the two accelerators. The trained weights also spill 24KiB off-chip in
total where random weights spilled none, though that is three orders of
magnitude below the 982KiB spill that cost 2x in M0b.

Nothing throttled, so the numbers are not thermally corrupted.
