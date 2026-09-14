# ADR 0008: Co-compile models that share an accelerator

Status: accepted
Date: 2026-09-13
Supersedes: the second decision of ADR 0007

## Context

ADR 0007 decided "never place two models on one accelerator" after measuring the
two halves of the ASR encoder alternating on one device at 39.47ms, eight times
the two-device figure. Those halves total 8.77MB against 8MB of SRAM, so the
rule might have been about overflow rather than about sharing.

M3 makes the question matter. A vocoder, and possibly a SEANet-style enhancer
behind it, has to live somewhere, and the ASR encoder already occupies both
accelerators.

The compiler accepts several models in one invocation and plans a shared
parameter cache for them. ADR 0007 never tried that.

## What was measured

Two pairs, each on one accelerator, alternating one invocation of each per step.
Full data in `results/m3_coresidency.jsonl` and `results/m3_coresidency.md`.

| pair | compiled | one accelerator | sum of each alone | two accelerators |
|---|---|---|---|---|
| vocoder 1.04MiB + 3.76MiB, fits | separately | 27.14ms | 8.04ms | 8.04ms |
| vocoder 1.04MiB + 3.76MiB, fits | together | **7.95ms** | 7.98ms | |
| ASR halves 2.59MiB + 6.27MiB, overflows | separately | 39.39ms | 4.60ms | 4.74ms |
| ASR halves 2.59MiB + 6.27MiB, overflows | together | **9.03ms** | 9.15ms | |

## Decisions

**Two models may share an accelerator if they are compiled together.** A pair
that fits costs exactly the sum of its parts, 7.95ms against 7.98ms, which is the
same as giving each its own accelerator.

**Never share an accelerator between models compiled separately.** Each claims
the whole parameter cache and evicts the other on every call. That holds even
when the pair fits comfortably: 4.8MiB of weights still cost 27.14ms, 3.4 times
the co-compiled figure.

**When co-compiled models overflow, the compiler spills rather than evicts.** It
kept the larger half fully on-chip and moved 1.17MiB of the smaller one
off-chip. That half went from 2.25ms to 6.80ms alone, and the pair costs 9.03ms:
4.4 times better than eviction, but 1.9 times worse than two accelerators. Fitting
is still worth protecting.

## What I had wrong

I expected the 39.47ms in ADR 0007 to be an overflow effect, and said so. It is
not. Separately compiled models evict each other whether or not they fit. ADR
0007's rule was right for what it measured; it was missing the configuration in
which the rule does not apply.

## Consequences

- The M3 vocoder can sit on an accelerator the ASR encoder is already using,
  co-compiled with the encoder half, without shrinking the encoder.
- Only ASR segment 0 has room beside it. Segment 1 takes 6.27MiB, which leaves
  about 1MiB. Segment 0 takes 2.59MiB.
- A co-compilation changes the on-chip layout of every model in it, so the ASR
  segment deployed with a vocoder is a different binary from the one measured in
  `results/m2_hardware.md` and has to be benchmarked again.

## Unverified

- The co-compiled cache budget. The fitting pair implies about 7.25MiB (1.04 +
  3.76 + 2.45 remaining); the overflowing pair implies about 7.73MiB (1.43 + 6.27
  + 0.03 remaining). The compiler's reservation depends on the models, so a
  three-model set of ASR segment 0, vocoder and enhancer needs its own compile
  before any size is promised.
- Whether the order models are passed to the compiler decides which one spills.
  Here the second model kept its full cache. One ordering was tried.
- Everything here used random weights and random inputs, as ADR 0007 did.
