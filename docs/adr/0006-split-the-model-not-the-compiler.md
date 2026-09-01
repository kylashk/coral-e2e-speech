# ADR 0006: Split across accelerators in the exporter, not with --num_segments

Status: accepted
Date: 2026-08-31

## Context

ADR 0004 and the budget estimates assumed two accelerators could be used with
the compiler's model pipelining, `edgetpu_compiler --num_segments=2`, roughly
doubling the resident weight budget.

The flag aborts on the streaming encoder:

    F0000 RAW: absl::container_internal::raw_hash_map<>::at
    Aborted

Captured in `results/num_segments_crash.txt`. It is not a refusal or a
diagnostic, it is a failed assertion inside the compiler.

The cause is the model shape, not the size. The same flag segments a
single-input, single-output probe without complaint. It aborts on the encoder,
which has 24 inputs and 24 outputs because every sub-block's ring buffer enters
and leaves the graph. That is exactly the shape streaming on this hardware
requires, since the Edge TPU has no variable operations.

## Decision

Split the model in the exporter. `tools/export_encoder.py --split-after N`
emits two independent models cut at a block boundary, each with its own subset
of state tensors. The compiler then sees two ordinary models.

## Evidence

From `results/encoder_compilation.md`:

| model | size | ops | subgraphs | on-chip | off-chip | unmapped |
|---|---|---|---|---|---|---|
| `single_tpu_chunk16` | 4.17MiB | 102 | 1 | 3.95MiB | 0.00B | none |
| `dual_tpu_chunk16` | 9.06MiB | 102 | 1 | 7.80MiB | 982.00KiB | none |
| `dual_tpu_chunk16_seg0` | 2.69MiB | 52 | 1 | 2.57MiB | 0.00B | none |
| `dual_tpu_chunk16_seg1` | 6.38MiB | 50 | 1 | 6.20MiB | 0.00B | none |

The 9M parameter config on one accelerator spills 982KiB off-chip, which would
re-stream over USB on every inference. Split, both halves are fully resident.

`tests/test_encoder.py::test_split_segments_reproduce_the_whole_encoder` checks
the two segments in sequence equal the unsplit model.

## Consequences

- The dual-accelerator weight budget survives, but by a different mechanism than
  planned, and the cut point is now a deliberate design choice rather than
  something the compiler picks. Cutting at a block boundary after a subsampling
  stage keeps the tensor crossing between accelerators small.
- Latency across the split is unmeasured. It is one extra USB round trip on top
  of the transfers each half already makes for its own state.
- Whether the second accelerator is worth using at all is still open. M0b has to
  compare one resident 4M model against two resident halves of a 9M model, and
  the smaller model may well win on latency.
