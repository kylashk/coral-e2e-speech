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

| ID | Goal | Hardware needed | State |
|----|------|-----------------|-------|
| M0a | Operator support matrix | none, the compiler is static analysis | done, see [results/op_support.md](results/op_support.md) |
| M0c | Encoder compiles with no CPU fallback | none | done, see [results/encoder_compilation.md](results/encoder_compilation.md) |
| M0b | Per-invoke latency and two-device bandwidth | yes | done, see [results/m0b_latency.md](results/m0b_latency.md) |
| M1 | Streaming keyword spotting, external-state plumbing | yes | dropped, M2 needed the same plumbing and proved it |
| M2 | Streaming CTC ASR, open vocabulary | GPU to train, Coral to run | done, [100h](results/m2_wer.md), [464h](results/m2_wer_460h.md), [hardware](results/m2_hardware.md), [real time](results/m2_realtime.md) |
| M3 | Multiband convolutional vocoder | GPU to train, Coral to run | in progress, [feasibility](results/m3_feasibility.md), [budget](results/vocoder_budget.md), [co-residency](results/m3_coresidency.md), [INT8](results/m3_int8.md), [on device](results/m3_on_device.md), [speech in and out](results/m3_duplex.md), [listening](results/m3_listening.md), [distillation](results/m3_inflect_distillation.md), [spectral INT8](results/m3_spectral_int8.md), [audio to audio](results/m3_a2a.md), [INT8 export fix and QAT](results/m3_spectral_qat.md) |
| M4 | Streaming text to mel, distilled from Inflect | GPU to train, Coral to run | on device, listening pending, see [results/m4_text_to_mel.md](results/m4_text_to_mel.md) |

## Running it

    make vocab      # corpus, coverage curve, BPE tokenizers
    make probes     # build 45 single-op INT8 models
    make compile    # needs Docker Desktop running
    make report     # writes results/op_support.md
    make encoders   # export, compile and report the streaming encoder
    make budget     # SRAM and streaming-state estimates

## Layout

    src/coral_speech/   library code
    tools/              runnable scripts, one job each
    docs/adr/           architecture decision records, numbered
    results/            measured output, committed as evidence

## Setup

    python3.10 -m venv .venv
    .venv/bin/pip install -r requirements.txt

The Edge TPU compiler runs in an x86-64 Linux container. See `docs/adr/0003-toolchain-split.md`.
