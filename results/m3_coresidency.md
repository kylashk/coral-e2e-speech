# M3: two models on one accelerator

Raspberry Pi 5, Coral USB Accelerators, compiler 16.0.384591198. Each row is 200
timed runs after 30 warmup runs, one invocation of each model per step, random
INT8 inputs. Raw data in `results/m3_coresidency.jsonl`. Co-compiled binaries come
from `tools/compile_coresidency.sh`. Decision in ADR 0008.

## A pair that fits in SRAM together

`block_vocoder_generator` (1.04MiB) and `block_vocoder_generator_wide` (3.76MiB),
standing in for a vocoder and an enhancer. Co-compiled, both stay fully on-chip
with 2.45MiB left over.

| configuration | p50 | p99 |
|---|---|---|
| generator alone, compiled alone | 2.69ms | 2.71ms |
| wide alone, compiled alone | 5.35ms | 5.46ms |
| both, compiled alone, one accelerator | 27.14ms | 27.58ms |
| generator alone, co-compiled | 2.66ms | 2.69ms |
| wide alone, co-compiled | 5.32ms | 5.40ms |
| both, co-compiled, one accelerator | **7.95ms** | 8.00ms |
| both, compiled alone, two accelerators | 8.04ms | 8.25ms |

Co-compiling costs nothing for either model on its own, and the pair on one
accelerator matches the pair on two. Compiled separately, the same pair takes 3.4
times as long even though it fits: each model evicts the other.

## A pair that does not fit

The two halves of the deployed ASR encoder, 2.59MiB and 6.27MiB. Co-compiled, the
compiler kept segment 1 fully on-chip and moved 1.17MiB of segment 0 off-chip.

| configuration | p50 | p99 |
|---|---|---|
| segment 0 alone, compiled alone | 2.25ms | 2.77ms |
| segment 1 alone, compiled alone | 2.35ms | 2.45ms |
| both, compiled alone, one accelerator | 39.39ms | 40.16ms |
| segment 0 alone, co-compiled, 1.17MiB off-chip | 6.80ms | 7.14ms |
| segment 1 alone, co-compiled | 2.35ms | 2.42ms |
| both, co-compiled, one accelerator | **9.03ms** | 9.60ms |
| both, compiled alone, two accelerators | 4.74ms | 4.89ms |

The separately compiled row reproduces ADR 0007's 39.47ms. Co-compilation turns
eviction into a spill: 4.4 times faster, but still 1.9 times slower than two
accelerators.

Temperature stayed between 45.8C and 48.5C. `get_throttled` read the sticky
`0x50000` recorded in `results/m2_hardware.md`, with the low bits clear.
