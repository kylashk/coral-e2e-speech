# Encoder budget estimates
On-chip SRAM 8MB per accelerator, assuming 85% usable for weights.

| config | params | INT8 weights | fits 1 TPU | fits 2 TPUs | stride | context | state/call |
|---|---|---|---|---|---|---|---|
| `single_tpu` | 3.95M | 3.76MiB | yes | yes | 8x | 3.49s | 28.8KiB |
| `dual_tpu` | 9.00M | 8.59MiB | no | yes | 8x | 3.49s | 45.8KiB |

## Where the parameters go

| config | depthwise | pointwise | residual | projection | output |
|---|---|---|---|---|---|
| `single_tpu` | 0.04M | 2.54M | 0.46M | 0.25M | 0.66M |
| `dual_tpu` | 0.06M | 6.64M | 1.23M | 0.41M | 0.66M |

## Streaming state against an attention alternative

State crosses USB twice per call, in and out. An attention block would ship a K and V cache over its whole window instead.

| config | conv state/call | attention KV at 1s window | ratio |
|---|---|---|---|
| `single_tpu` | 28.8KiB | 9.0KiB | 0.3x |
| `dual_tpu` | 45.8KiB | 15.0KiB | 0.3x |
