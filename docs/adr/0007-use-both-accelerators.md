# ADR 0007: Use both accelerators, and never share one between models

Status: accepted
Date: 2026-09-01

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
  is dominated by the 160ms chunk, not by the 4.92ms of compute, so the next
  latency win is a smaller chunk rather than a smaller model.
- Nothing here measures accuracy. These are latency figures for randomly
  initialised weights, and the shapes are what was measured, not the model.
