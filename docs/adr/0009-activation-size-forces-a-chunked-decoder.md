# ADR 0009: The Edge TPU caps activation size, so the acoustic decoder is chunked

Status: accepted
Date: 2026-09-14

## Context

The text-to-mel model was sketched as a text encoder over a fixed maximum of 256
phonemes, host-side length regulation, and a decoder that turns a whole sentence
of frames into log-mel in one call, padded to 1024 frames (10.24 seconds).

The encoder, duration head and one-hot embedding all compiled to one subgraph.
The 1024-frame decoder mapped nothing: zero subgraphs, every operation "not mapped
due to some unspecified limitation", in both a separable and a full-convolution
version. No earlier model had an activation that large. The encoder's biggest
tensor is 256 by 256; the vocoder's is 640 by 64.

## What was measured

A 1x1 convolution and ReLU at one shape each, compiler 16.0.384591198, all in
`results/op_support.md`. Results were identical across three compilations each.

| frames x channels | elements | result |
|---|---|---|
| 16,385 x 4 | 65,540 | maps |
| 4,096 x 16 | 65,536 | maps |
| 2,048 x 32 | 65,536 | maps |
| 1,024 x 64 | 65,536 | maps |
| 256 x 256 | 65,536 | maps |
| 257 x 255 | 65,535 | **fails**: "large activation tensors" |
| 257 x 256 | 65,792 | maps |
| 300 x 256 | 76,800 | maps |
| 384 x 256 | 98,304 | fails: "large activation tensors" |
| 448 x 256 | 114,688 | fails |
| 512 x 256 | 131,072 | fails |
| 512 x 128 | 65,536 | maps |
| 768 x 128 | 98,304 | fails |
| 1,024 x 128 | 131,072 | fails |
| 768 x 256 | 196,608 | compiles, nothing mapped |

Decoder-shaped chunks, four dilated separable residual blocks and a projection to
64 mels, all map to one subgraph: 256 frames at 256 channels (308.5KiB), 320 at
192 (183.5KiB), 512 at 128 (90.5KiB).

## Decisions

**Keep every activation at or below about 65,536 elements, with power-of-two
channel counts.** The limit is not a plain element count: 257 by 255 fails where
257 by 256 and 300 by 256 map, deterministically. The largest shape seen to map
at 256 channels is 300 frames. Rather than depend on where the edge falls, designs
stay inside shapes that have been compiled.

**Decode in chunks, not sentences.** The decoder runs on windows of at most 256
frames at 256 channels, or the equivalent at other widths, with the host stitching
them together. Any streaming state concatenated in front of a window counts
towards its size, so the window includes its context.

**Keep the text encoder at 256 phonemes and 256 channels or smaller.** That is
65,536 elements, exactly the largest shape measured to map at that width.

## Consequences

- Sentences longer than one window take several decoder calls. At 2.56 seconds a
  window, a 10-second sentence is four.
- The decoder needs context across window boundaries, either causal state as the
  vocoder carries or overlapping windows with the overlap discarded. Which one is
  a quality question for training, not a compiler question.
- This limit applies to every future model here, including a wider vocoder.

## Unverified

- The exact rule. The failure at 257 by 255 means channel count or memory
  alignment enters it somehow; this ADR records the envelope, not the mechanism.
- Whether other operations, such as depthwise convolution or concatenation, count
  activations differently from the 1x1 convolution probed.
