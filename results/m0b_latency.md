# M0b: per-invocation latency

Raspberry Pi 5, two Coral USB Accelerators on a powered USB 3 hub, libedgetpu1-std, tflite-runtime 2.14.0.
Chunk size is the audio each invocation covers.

| experiment | devices | chunk | p50 | p99 | cold | real-time factor | temp | throttled |
|---|---|---|---|---|---|---|---|---|
| `usb_floor_tiny_37KB` | 1 | 160ms | 0.21ms | 0.23ms | 0.4ms | 0.001 | 48.5C | 0x0 |
| `single_tpu_4.4MB_resident` | 1 | 160ms | 3.79ms | 3.99ms | 19.8ms | 0.024 | 48.5C | 0x0 |
| `dual_unsplit_9.4MB_spills` | 1 | 160ms | 8.38ms | 9.09ms | 39.3ms | 0.052 | 49.0C | 0x0 |
| `dual_split_both_on_usb0` | 1 | 160ms | 39.47ms | 39.93ms | 39.7ms | 0.247 | 49.6C | 0x0 |
| `dual_split_two_devices` | 2 | 160ms | 4.92ms | 5.34ms | 40.3ms | 0.031 | 49.0C | 0x0 |
| `seg0_alone_2.7MB` | 1 | 160ms | 2.34ms | 2.43ms | 13.0ms | 0.015 | 49.6C | 0x0 |
| `seg1_alone_6.4MB` | 1 | 160ms | 2.51ms | 2.64ms | 27.3ms | 0.016 | 49.6C | 0x0 |
| `dual_split_2dev_chunk8` | 2 | 80ms | 4.54ms | 4.85ms | 39.7ms | 0.057 | 48.0C | 0x0 |
| `dual_split_2dev_chunk16` | 2 | 160ms | 5.00ms | 5.29ms | 40.3ms | 0.031 | 49.0C | 0x0 |
| `dual_split_2dev_chunk32` | 2 | 320ms | 5.91ms | 6.03ms | 41.0ms | 0.018 | 46.9C | 0x0 |
