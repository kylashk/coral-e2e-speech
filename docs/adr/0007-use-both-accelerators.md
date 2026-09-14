# ADR 0007: Use both accelerators, and never share one between models

Status: accepted, second decision superseded by ADR 0008
Date: 2026-09-01

> "Never place two models on one accelerator" holds only for models compiled
> separately. Compiled together, a pair that fits costs the same on one
> accelerator as on two. See ADR 0008.

## Context

ADR 0006 made splitting across two accelerators possible. Whether it was worth
doing was left open, and I expected the smaller resident model might win on
latency. M0b measured it. Full table in `results/m0b_latency.md`.

## What the numbers say

| experiment | devices | p50 | note |
|---|---|---|---|
| `usb_floor_tiny_37KB` | 1 | 0.21ms | protocol floor |
| `single_tpu_4.4MB_resident` | 1 | 3.79ms | 4M params, fully resident |
| `dual_unsplit_9.4MB_spills` | 1 | 8.38ms | 9M params, 982KiB off-chip |
| `dual_split_both_on_usb0` | 1 | 39.47ms | both halves, one device |
| `dual_split_two_devices` | 2 | 4.92ms | 9M params, both halves resident |

## Decisions

**Use both accelerators.** The split model gives 2.3x the parameters for 1.30x
the latency. `seg0` alone is 2.34ms and `seg1` alone is 2.51ms, so the pipeline
costs about 0.07ms over the sum of its parts. Crossing between accelerators is
close to free because the tensor crossing the cut is small.

**Never place two models on one accelerator.** This is the sharp edge. The two
halves total 8.77MB against 8MB of on-chip SRAM, so alternating between them
evicts and reloads weights on every single invocation: 39.47ms, eight times the
two-device figure and ten times either half alone. Spilling 982KiB off-chip in
the unsplit model costs 8.38ms by comparison, so a partial spill is far cheaper
than a full swap. Model residency is the property to protect, not model size.

## Two things I had wrong

The USB round trip is **0.21ms, not the roughly 1ms** I assumed from ADR 0001
onward. Every argument I built about chunk size resting on protocol overhead was
based on a five times overestimate. At 0.21ms a 10ms hop would spend about 2% of
real time on protocol, so per-frame invocation is not obviously unaffordable
after all.

I also predicted an off-chip spill would degrade performance "by an order of
magnitude". A 982KiB spill costs about 2x. The order of magnitude appears
somewhere else entirely, in the two-models-per-device case above.

## Consequences

- The M2 encoder targets the split `dual_tpu` shape: 9M parameters, 2.57MiB and
  6.20MiB halves, both fully resident.
- At a real-time factor of 0.031 there is roughly 30x compute headroom. Latency
  is dominated by the chunk, not by compute, so the next latency win is a
  smaller chunk rather than a smaller model. Measured immediately after:

  | chunk | audio | p50 | real-time factor |
  |---|---|---|---|
  | 8 frames | 80ms | 4.54ms | 0.057 |
  | 16 frames | 160ms | 5.00ms | 0.031 |
  | 32 frames | 320ms | 5.91ms | 0.018 |

  Four times the audio costs 1.3x the time, so an invocation is almost entirely
  a fixed cost of reading 8.77MiB of weights, about 4.1ms, plus roughly 0.045ms
  per frame. Small chunks are therefore nearly free. The operating point is an
  80ms chunk for about 85ms of algorithmic latency, and 80ms is the floor only
  because 8x subsampling requires a multiple of 8 frames.
- Nothing here measures accuracy. These are latency figures for randomly
  initialised weights, and the shapes are what was measured, not the model.
