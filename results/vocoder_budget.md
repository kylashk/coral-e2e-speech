# Vocoder budget estimates

On-chip SRAM 8MB per accelerator, assuming 85% usable for weights. Audio at 16kHz.

| config | subbands | params | INT8 weights | fits 1 TPU | state/call |
|---|---|---|---|---|---|
| `small` | 4 | 0.91M | 0.86MiB | yes | 8.1KiB |
| `wide` | 4 | 3.39M | 3.23MiB | yes | 15.7KiB |
| `single_band` | 1 | 1.13M | 1.07MiB | yes | 8.1KiB |

## Can it keep up

The last column projects the encoder's measured 5.8% of real time by the ratio of arithmetic. It assumes the accelerator is throughput bound, which the encoder is not, so treat it as a floor rather than a forecast.

| model | MACs per audio sample | MMAC/s | vs encoder | projected real time |
|---|---|---|---|---|
| ASR encoder `dual_tpu` | | 227 | 1.0x | 5.8% measured |
| `small` | 29,164 | 467 | 2.06x | 11.9% |
| `wide` | 114,585 | 1833 | 8.08x | 46.9% |
| `single_band` | 64,083 | 1025 | 4.52x | 26.2% |

## Where the parameters go

| config | prologue | upsample | residual | epilogue |
|---|---|---|---|---|
| `small` | 0.11M | 0.40M | 0.39M | 0.00M |
| `wide` | 0.23M | 1.61M | 1.55M | 0.00M |
| `single_band` | 0.11M | 0.62M | 0.39M | 0.00M |
