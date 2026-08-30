# ADR 0003: Split the toolchain across three machines

Status: accepted
Date: 2026-08-30

## Context

`edgetpu_compiler` is distributed only as an x86-64 Linux binary. There is no
arm64 build and no macOS build. The runtime, `libedgetpu`, does build for arm64
Linux, which is what the Raspberry Pi needs.

The workstation is Apple Silicon macOS. The target host is a Raspberry Pi 5,
which is arm64. Neither can run the compiler.

The Python side is also aged. `pycoral` was last released against TensorFlow 2.5
and Python 3.9, so it does not install cleanly on current interpreters. This
project pins Python 3.10 for the training and conversion work.

## Decision

Three roles, which may be three machines or two:

| Role | Machine | Does |
|---|---|---|
| Train and convert | workstation or cloud | trains, quantises, writes `.tflite` |
| Compile | x86-64 Linux container | runs `edgetpu_compiler` |
| Run | Raspberry Pi 5 | runs `libedgetpu` against the accelerators |

The compile role runs in Docker under emulation on Apple Silicon. The compiler
is a small binary doing static analysis, so emulation costs seconds and it never
touches hardware.

## Consequences

- Compilation needs no Coral hardware. The entire operator support matrix can be
  measured before an accelerator is plugged in, which is why M0 comes first.
- Docker Desktop has to be running for `make compile`. This is the one manual
  prerequisite in the pipeline.
- Models cross machines as files. `.tflite` artefacts are ignored by git except
  for test fixtures, and the compiler reports are committed instead, because the
  reports are the evidence and the binaries are reproducible from them.

## Hardware notes for the run role

The Coral USB Accelerator peaks near 900mA. A Raspberry Pi 5 caps total USB
current at 600mA unless it detects a 5A-capable supply, and allows about 1.6A
shared across ports even with the official 27W supply. Two accelerators at peak
will exceed that. Use a powered USB 3 hub.

Whether the Pi 5 sustains full bandwidth on both USB 3 ports at once is
unverified here and bounds the pipelining benefit. M0 measures it.
