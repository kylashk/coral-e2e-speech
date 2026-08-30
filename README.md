# coral-e2e-speech

Streaming speech recognition that runs entirely on Coral Edge TPU hardware, with
no CPU fallback inside the model graph.

## The claim

"100% on the Edge TPU" is not literally reachable if you count audio framing and
CTC decoding, so this project makes a narrower claim that is actually provable:

> All learned computation runs on the Edge TPU. The compiled model has zero
> operations mapped to CPU.

`edgetpu_compiler -s` prints the op mapping for every layer. That output is the
evidence, and it is checked in under `results/`.

## Hardware

- Host: Raspberry Pi 5, 8GB
- Accelerators: 2x Coral USB Accelerator, pipelined
- Compile host: any x86-64 Linux (the Edge TPU compiler has no arm64 build)

## Milestones

| ID | Goal | Hardware needed |
|----|------|-----------------|
| M0 | Op-support probe, latency and bandwidth benchmarks | compiler only for the probe |
| M1 | Streaming keyword spotting, external-state plumbing | yes |
| M2 | Streaming CTC ASR, open vocabulary | yes |
| M3 | Multiband convolutional vocoder | yes |

## Layout

    src/coral_speech/   library code
    tools/              runnable scripts, one job each
    docs/adr/           architecture decision records, numbered
    results/            measured output, committed as evidence

## Setup

    python3.10 -m venv .venv
    .venv/bin/pip install -r requirements.txt

The Edge TPU compiler runs in an x86-64 Linux container. See `docs/adr/0003-toolchain-split.md`.
