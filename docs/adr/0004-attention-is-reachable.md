# ADR 0004: Attention is reachable, so the convolution-only rule needs a new reason

Status: accepted
Date: 2026-08-30
Supersedes: ADR 0001

## Context

ADR 0001 ruled out attention on the grounds that the Edge TPU has no
`BatchMatMul`, and ruled out normalisation layers on similar grounds. It said
plainly that its operator list came from documentation rather than measurement,
and that M0 would check it. M0 has now run against compiler 16.0.384591198.

The claim was wrong. From `results/op_support.md`:

| probe | result |
|---|---|
| `attention_scores`, distinct Q and K projections | fully mapped, 1 subgraph |
| `attention_scores_large`, 128-step score matrix | fully mapped, 1 subgraph |
| `block_attention`, causal mask, softmax, context | fully mapped, 1 subgraph |
| `softmax_time_axis` | fully mapped |
| `layer_norm` | fully mapped |
| `rsqrt_bare` | fully mapped |

A causally masked single-head self-attention block compiles to one Edge TPU
subgraph with no CPU fallback. `BATCH_MATMUL` maps even with two distinct
activation tensors, which is the case ADR 0001 said was impossible.

Two of ADR 0001's supporting failures were also artefacts of the probe rather
than the hardware. `rsqrt` and `sqrt` wrapped their input in `tf.abs`, and `ABS`
was the rejected operation. With the absolute value removed, `RSQRT` maps
cleanly, which is what let `layer_norm` through.

## Decision

The encoder stays convolution-only for M2, but the justification changes from
impossibility to a streaming argument that is still unmeasured.

Attention over a window of T frames needs the K and V tensors for that whole
window present at every call. Static shapes mean the window is fixed, so a
streaming model has to carry a KV cache of shape (T, channels) across the USB
boundary on every chunk, in both directions. A dilated convolution stack carries
far less: one small state tensor per layer, sized by kernel and dilation rather
than by window length. Since per-call USB transfer is on the critical path for a
streaming model, the convolution stack is expected to win on latency.

Expected, not measured. This is a hypothesis and M0b tests it.

## What is genuinely settled

- `LEAKY_RELU`, `HARD_SWISH`, `ELU` and `PReLU` are all unmapped. ReLU6 remains
  the only cheap non-linearity. This matters most for M3: HiFi-GAN style
  vocoders use LeakyReLU throughout and would have to be retrained.
- `TRANSPOSE_CONV` maps, `RESIZE_BILINEAR` and `RESIZE_NEAREST_NEIGHBOR` do not.
  Vocoder upsampling goes through transposed convolution.
- `GATHER` is unsupported, so no embedding lookup runs on the accelerator. Any
  token embedding stays on the host.
- `SQRT` is unmapped but `RSQRT` maps. Normalisation should be written in terms
  of reciprocal square root.
- Every operation the convolution stack needs maps, including dilated depthwise
  convolution and the full `block_causal_separable` residual block.

## Consequences

- Attention becomes an experiment worth running rather than a closed door. If
  the KV transfer cost turns out to be tolerable, a small attention block on top
  of the convolution stack is available, and that is a much better story than
  the writeup would otherwise have had.
- Nothing here says attention is *fast*. The compiler reports mapping, not
  throughput. Both probes were small, and INT8 attention accuracy is untested.
- ADR 0001 is kept in the repository rather than deleted, because the mistake and
  its correction are the useful part of the record.
