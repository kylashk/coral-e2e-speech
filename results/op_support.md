# Edge TPU operator support, measured

Compiler: Edge TPU Compiler version 16.0.384591198

Fully mapped: 70. Partially mapped, so the tail of the model falls to CPU: 4. Nothing mapped: 9. Compiler could not read the model, so the operation is untested: 4. Compiler refused the model: 6.

## Fully mapped

| probe | detail |
|---|---|
| `add` | on-chip 0.00B, 1 subgraph(s) |
| `antialiased_upsample` | on-chip 86.25KiB, 1 subgraph(s) |
| `attention_scores` | on-chip 5.00KiB, 1 subgraph(s) |
| `attention_scores_large` | on-chip 5.00KiB, 1 subgraph(s) |
| `avg_pool` | on-chip 0.00B, 1 subgraph(s) |
| `batch_matmul` | on-chip 0.00B, 1 subgraph(s) |
| `block_attention` | on-chip 7.50KiB, 1 subgraph(s) |
| `block_causal_separable` | on-chip 3.50KiB, 1 subgraph(s) |
| `block_mel_magnitude` | on-chip 1.50KiB, 1 subgraph(s) |
| `block_pqmf_synthesis` | on-chip 1.00KiB, 1 subgraph(s) |
| `block_residual_relu` | on-chip 390.00KiB, 1 subgraph(s) |
| `block_stft` | on-chip 16.50KiB, 1 subgraph(s) |
| `block_subsample` | on-chip 3.50KiB, 1 subgraph(s) |
| `block_vocoder_full` | on-chip 1.04MiB, 1 subgraph(s) |
| `block_vocoder_generator` | on-chip 1.04MiB, 1 subgraph(s) |
| `block_vocoder_generator_wide` | on-chip 3.76MiB, 1 subgraph(s) |
| `clip_by_value` | on-chip 0.00B, 1 subgraph(s) |
| `concat` | on-chip 0.00B, 1 subgraph(s) |
| `conv2d` | on-chip 10.50KiB, 1 subgraph(s) |
| `conv2d_dilated` | on-chip 6.50KiB, 1 subgraph(s) |
| `conv2d_strided` | on-chip 10.50KiB, 1 subgraph(s) |
| `depthwise_conv2d` | on-chip 1.00KiB, 1 subgraph(s) |
| `depthwise_conv2d_dilated` | on-chip 1.00KiB, 1 subgraph(s) |
| `depthwise_conv2d_strided` | on-chip 1.00KiB, 1 subgraph(s) |
| `depthwise_conv2d_strided_valid` | on-chip 1.00KiB, 1 subgraph(s) |
| `div` | on-chip 0.00B, 1 subgraph(s) |
| `fully_connected` | on-chip 128.00KiB, 1 subgraph(s) |
| `istft_head_128f` | on-chip 1.10MiB, 1 subgraph(s) |
| `istft_head_16f` | on-chip 1.10MiB, 1 subgraph(s) |
| `istft_head_64f` | on-chip 1.10MiB, 1 subgraph(s) |
| `istft_polar_to_rectangular` | on-chip 18.00KiB, 1 subgraph(s) |
| `istft_transform_only` | on-chip 1.04MiB, 1 subgraph(s) |
| `layer_norm` | on-chip 0.00B, 1 subgraph(s) |
| `logistic` | on-chip 0.00B, 1 subgraph(s) |
| `max_pool` | on-chip 0.00B, 1 subgraph(s) |
| `maximum` | on-chip 0.00B, 1 subgraph(s) |
| `mean_time` | on-chip 0.00B, 1 subgraph(s) |
| `minimum` | on-chip 0.00B, 1 subgraph(s) |
| `mul` | on-chip 0.00B, 1 subgraph(s) |
| `pad_causal` | on-chip 0.00B, 1 subgraph(s) |
| `pointwise_conv2d` | on-chip 2.50KiB, 1 subgraph(s) |
| `relu` | on-chip 0.00B, 1 subgraph(s) |
| `relu6` | on-chip 0.00B, 1 subgraph(s) |
| `reshape` | on-chip 0.00B, 1 subgraph(s) |
| `rsqrt_bare` | on-chip 0.00B, 1 subgraph(s) |
| `size_t1024_c64` | on-chip 4.50KiB, 1 subgraph(s) |
| `size_t16384_c4` | on-chip 256.00B, 1 subgraph(s) |
| `size_t16385_c4` | on-chip 256.00B, 1 subgraph(s) |
| `size_t2048_c32` | on-chip 2.50KiB, 1 subgraph(s) |
| `size_t256_c256` | on-chip 66.00KiB, 1 subgraph(s) |
| `size_t257_c256` | on-chip 66.00KiB, 1 subgraph(s) |
| `size_t300_c256` | on-chip 66.00KiB, 1 subgraph(s) |
| `size_t4096_c16` | on-chip 1.50KiB, 1 subgraph(s) |
| `size_t512_c128` | on-chip 17.00KiB, 1 subgraph(s) |
| `softmax_last_axis` | on-chip 0.00B, 1 subgraph(s) |
| `softmax_time_axis` | on-chip 38.00KiB, 1 subgraph(s) |
| `space_to_depth` | on-chip 16.50KiB, 1 subgraph(s) |
| `split` | on-chip 0.00B, 1 subgraph(s) |
| `strided_slice` | on-chip 0.00B, 1 subgraph(s) |
| `sum_time` | on-chip 0.00B, 1 subgraph(s) |
| `tanh` | on-chip 0.00B, 1 subgraph(s) |
| `transpose` | on-chip 13.00KiB, 1 subgraph(s) |
| `transpose_conv` | on-chip 9.00KiB, 1 subgraph(s) |
| `transpose_conv_wide` | on-chip 439.00KiB, 1 subgraph(s) |
| `tts_decoder_chunk_t256_c256` | on-chip 308.50KiB, 1 subgraph(s) |
| `tts_decoder_chunk_t320_c192` | on-chip 183.50KiB, 1 subgraph(s) |
| `tts_decoder_chunk_t512_c128` | on-chip 90.50KiB, 1 subgraph(s) |
| `tts_duration_head` | on-chip 389.00KiB, 1 subgraph(s) |
| `tts_masked_encoder` | on-chip 460.00KiB, 1 subgraph(s) |
| `tts_onehot_embedding` | on-chip 22.00KiB, 1 subgraph(s) |

## Partially mapped, so the tail of the model falls to CPU

| probe | detail |
|---|---|
| `prelu` | `DEQUANTIZE` Operation is working on an unsupported data type; `NEG` Operation is working on an unsupported data type; `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `rsqrt` | `ABS` Operation version not supported |
| `sqrt` | `ABS` Operation version not supported; `DEQUANTIZE` Operation is working on an unsupported data type; `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation; `SQRT` Operation is working on an unsupported data type |
| `sqrt_bare` | `DEQUANTIZE` Operation is working on an unsupported data type; `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation; `SQRT` Operation is working on an unsupported data type |

## Nothing mapped

| probe | detail |
|---|---|
| `elu` | `DEQUANTIZE` Operation is working on an unsupported data type; `ELU` Operation is working on an unsupported data type; `QUANTIZE` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `gather` | `GATHER` Operation not supported |
| `hard_swish` | `HARD_SWISH` Operation not supported |
| `leaky_relu` | `LEAKY_RELU` Operation not supported |
| `resize_bilinear` | `RESIZE_BILINEAR` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `resize_nearest` | `RESIZE_NEAREST_NEIGHBOR` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `size_t768_c256` | `CONV_2D` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `tts_decoder_full` | `ADD` Operation is otherwise supported, but not mapped due to some unspecified limitation; `CONV_2D` Operation is otherwise supported, but not mapped due to some unspecified limitation; `RELU` Operation is otherwise supported, but not mapped due to some unspecified limitation |
| `tts_decoder_separable` | `ADD` Operation is otherwise supported, but not mapped due to some unspecified limitation; `CONV_2D` Operation is otherwise supported, but not mapped due to some unspecified limitation; `DEPTHWISE_CONV_2D` Operation is otherwise supported, but not mapped due to some unspecified limitation; `RELU` Operation is otherwise supported, but not mapped due to some unspecified limitation |

## Compiler could not read the model, so the operation is untested

| probe | detail |
|---|---|
| `exp` | ERROR: Didn't find op for builtin opcode 'EXP' version '2'. An older version of this builtin might be supported. Are you using an old TFLite binary with a newer model? |
| `gelu` | ERROR: Op builtin_code out of range: 150. Are you using old TFLite binary with newer model? |
| `log` | ERROR: Didn't find op for builtin opcode 'LOG' version '2'. An older version of this builtin might be supported. Are you using an old TFLite binary with a newer model? |
| `log_bare` | ERROR: Didn't find op for builtin opcode 'LOG' version '2'. An older version of this builtin might be supported. Are you using an old TFLite binary with a newer model? |

## Compiler refused the model

| probe | detail |
|---|---|
| `size_t1024_c128` | Compilation failed: Compilation failed due to large activation tensors in model. |
| `size_t257_c255` | Compilation failed: Compilation failed due to large activation tensors in model. |
| `size_t384_c256` | Compilation failed: Compilation failed due to large activation tensors in model. |
| `size_t448_c256` | Compilation failed: Compilation failed due to large activation tensors in model. |
| `size_t512_c256` | Compilation failed: Compilation failed due to large activation tensors in model. |
| `size_t768_c128` | Compilation failed: Compilation failed due to large activation tensors in model. |
