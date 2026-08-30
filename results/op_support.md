# Edge TPU operator support, measured

Compiler: Edge TPU Compiler version 16.0.384591198

Fully mapped: 33. Partially mapped, so the tail of the model falls to CPU: 3. Nothing mapped: 6. Compiler refused the model: 3.

## Fully mapped

| probe | detail |
|---|---|
| `add` | on-chip 0.00B, 1 subgraph(s) |
| `avg_pool` | on-chip 0.00B, 1 subgraph(s) |
| `batch_matmul` | on-chip 0.00B, 1 subgraph(s) |
| `block_causal_separable` | on-chip 3.50KiB, 1 subgraph(s) |
| `block_mel_magnitude` | on-chip 1.50KiB, 1 subgraph(s) |
| `block_stft` | on-chip 16.50KiB, 1 subgraph(s) |
| `concat` | on-chip 0.00B, 1 subgraph(s) |
| `conv2d` | on-chip 10.50KiB, 1 subgraph(s) |
| `conv2d_dilated` | on-chip 6.50KiB, 1 subgraph(s) |
| `conv2d_strided` | on-chip 10.50KiB, 1 subgraph(s) |
| `depthwise_conv2d` | on-chip 1.00KiB, 1 subgraph(s) |
| `depthwise_conv2d_dilated` | on-chip 1.00KiB, 1 subgraph(s) |
| `div` | on-chip 0.00B, 1 subgraph(s) |
| `fully_connected` | on-chip 128.00KiB, 1 subgraph(s) |
| `layer_norm` | on-chip 0.00B, 1 subgraph(s) |
| `logistic` | on-chip 0.00B, 1 subgraph(s) |
| `max_pool` | on-chip 0.00B, 1 subgraph(s) |
| `maximum` | on-chip 0.00B, 1 subgraph(s) |
| `mean_time` | on-chip 0.00B, 1 subgraph(s) |
| `mul` | on-chip 0.00B, 1 subgraph(s) |
| `pad_causal` | on-chip 0.00B, 1 subgraph(s) |
| `pointwise_conv2d` | on-chip 2.50KiB, 1 subgraph(s) |
| `relu` | on-chip 0.00B, 1 subgraph(s) |
| `relu6` | on-chip 0.00B, 1 subgraph(s) |
| `reshape` | on-chip 0.00B, 1 subgraph(s) |
| `softmax_last_axis` | on-chip 0.00B, 1 subgraph(s) |
| `space_to_depth` | on-chip 16.50KiB, 1 subgraph(s) |
| `split` | on-chip 0.00B, 1 subgraph(s) |
| `strided_slice` | on-chip 0.00B, 1 subgraph(s) |
| `sum_time` | on-chip 0.00B, 1 subgraph(s) |
| `tanh` | on-chip 0.00B, 1 subgraph(s) |
| `transpose` | on-chip 13.00KiB, 1 subgraph(s) |
| `transpose_conv` | on-chip 9.00KiB, 1 subgraph(s) |

## Partially mapped, so the tail of the model falls to CPU

| probe | detail |
|---|---|
| `prelu` | `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation; `DEQUANTIZE` Operation is working on an unsupported data type; `NEG` Operation is working on an unsupported data type |
| `rsqrt` | `ABS` Operation version not supported |
| `sqrt` | `DEQUANTIZE` Operation is working on an unsupported data type; `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation; `ABS` Operation version not supported; `SQRT` Operation is working on an unsupported data type |

## Nothing mapped

| probe | detail |
|---|---|
| `elu` | `ELU` Operation is working on an unsupported data type; `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation; `DEQUANTIZE` Operation is working on an unsupported data type |
| `gather` | `GATHER` Operation not supported |
| `hard_swish` | `HARD_SWISH` Operation not supported |
| `leaky_relu` | `LEAKY_RELU` Operation not supported |
| `resize_bilinear` | `RESIZE_BILINEAR` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `resize_nearest` | `RESIZE_NEAREST_NEIGHBOR` Operation is otherwise supported, but not mapped due to some unspecified limitation |

## Compiler refused the model

| probe | detail |
|---|---|
| `exp` | no operator table in compiler output |
| `gelu` | no operator table in compiler output |
| `log` | no operator table in compiler output |
