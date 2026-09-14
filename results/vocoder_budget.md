# Vocoder budget estimates

On-chip SRAM 8MB per accelerator, assuming 85% usable for weights. Audio at 16kHz.

| config | subbands | params | INT8 weights | fits 1 TPU | state/call |
|---|---|---|---|---|---|
| `small` | 4 | 1.03M | 0.99MiB | yes | 18.1KiB |
| `wide` | 4 | 3.90M | 3.72MiB | yes | 35.8KiB |
| `wide_mulaw` | 4 | 3.90M | 3.72MiB | yes | 35.8KiB |
| `single_band` | 1 | 1.26M | 1.20MiB | yes | 18.1KiB |

## Can it keep up

The last column projects the encoder's measured 5.8% of real time by the ratio of arithmetic. It assumes the accelerator is throughput bound, which the encoder is not, so treat it as a floor rather than a forecast.

| model | MACs per audio sample | MMAC/s | vs encoder | projected real time |
|---|---|---|---|---|
| ASR encoder `dual_tpu` | | 227 | 1.0x | 5.8% measured |
| `small` | 36,843 | 589 | 2.60x | 15.1% |
| `wide` | 145,304 | 2325 | 10.24x | 59.5% |
| `wide_mulaw` | 145,304 | 2325 | 10.24x | 59.5% |
| `single_band` | 81,285 | 1301 | 5.73x | 33.3% |

## Where the parameters go

| config | prologue | upsample | residual | epilogue |
|---|---|---|---|---|
| `small` | 0.11M | 0.40M | 0.52M | 0.00M |
| `wide` | 0.23M | 1.61M | 2.07M | 0.00M |
| `wide_mulaw` | 0.23M | 1.61M | 2.07M | 0.00M |
| `single_band` | 0.11M | 0.62M | 0.52M | 0.00M |
