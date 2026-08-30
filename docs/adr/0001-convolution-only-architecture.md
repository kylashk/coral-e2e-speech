# ADR 0001: Convolution-only architecture

Status: superseded by ADR 0004
Date: 2026-08-30

> The central claim below is false. Compiler 16.0 maps `BATCH_MATMUL`, and a
> full causally masked attention block compiles to a single Edge TPU subgraph.
> The conclusion happens to survive, but the reasoning does not. See ADR 0004.
> This document is kept because the "Unverified" section at the bottom is what
> caught the error, and that is worth preserving.

## Context

The Edge TPU runs a fixed set of INT8 TFLite operations. The compiler walks the
graph in order and, at the first operation it cannot map, moves that operation
and *everything after it* to the CPU. A single unsupported op near the input
therefore costs the entire model, not one layer.

Three consequences drive the architecture:

1. There is no `BatchMatMul`. Self-attention multiplies two activation tensors
   (`Q x K^T`), so it cannot be expressed. A matmul against a constant is fine,
   because that compiles to a convolution, but attention is not that.
2. There are no fused RNN operations (`UnidirectionalSequenceLSTM` and friends).
3. There are no TFLite variable operations, so a model cannot hold its own
   recurrent state between calls.

## Decision

The encoder is built only from causal, dilated, depthwise-separable 1D
convolutions, with folded batch normalisation and ReLU6 activations. No
attention, no recurrence, no layer normalisation.

Streaming state lives outside the graph. Each dilated layer exposes a
fixed-shape state tensor as a model input and a matching model output. The host
keeps the ring buffers and copies them between calls.

This is roughly QuartzNet made causal. That architecture was designed for GPU
throughput, but its ingredient list happens to be exactly the Edge TPU's
supported set.

## Consequences

- Receptive field is bought with depth and dilation rather than attention, so
  the parameter budget goes further on depth than on width.
- State transfer crosses USB on every call. State tensors must stay small, which
  bounds how wide the network can be independently of the SRAM budget.
- Per-call USB overhead is roughly 1ms regardless of model size, so the model is
  invoked on 40-80ms chunks rather than per 10ms frame.

## Unverified

The operator list above is from documentation, not measurement. Several
operations matter and are not yet confirmed on our compiler version, including
`LeakyReLU`, `PReLU`, `Sqrt`, `Log`, `TransposeConv`, and `Softmax` on
non-innermost axes. M0 measures all of them. Nothing here should be trusted
until `results/op_support.md` exists.
