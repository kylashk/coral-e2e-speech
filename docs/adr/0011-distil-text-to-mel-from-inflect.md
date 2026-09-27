# ADR 0011: Text-to-mel is distilled from Inflect, convolutional, and streams its decoder

Status: accepted
Date: 2026-09-27

## Context

Speech in and speech out works end to end on the Pi (`results/m3_a2a.md`), with
Inflect-Micro-v2 on the CPU standing in for the text-to-mel model that does not
exist yet. The stand-in owns 2,768 of the 2,807ms between the end of speech and
the first reply audio, because it synthesises a whole utterance before the
vocoder sees a frame. It is also the one stage off the accelerators.

The replacement has to live inside the constraints everything else here does:
INT8, static shapes, the compiler's op set (`results/op_support.md`), and SRAM.
ASR segment 0 and the vocoder share one Coral with 1.68MiB left; segment 1,
compiled alone, leaves 1.45MiB on the other. ADR 0009 sketched this model's shape,
compiled its encoder, duration head and one-hot embedding to one subgraph, and
measured which activation shapes map; this ADR fixes the rest.

## Decision

**Distil from Inflect rather than train on recordings.** Trained on real
recordings the vocoder plateaued; trained on Inflect's speech it kept learning
for 175,000 steps (`results/m3_inflect_distillation.md`). A teacher also
supplies what recordings do not: how long each token lasts. Inflect is
VITS-style, and its duration graph contains the per-token durations as the
output of its one `Ceil`; `tools/distil_inflect.py` exposes that tensor rather
than aligning audio after the fact. The teacher speaks at noise scale 0.33
instead of its default 0.667, because a student trained with an L1 loss
learns the mean of its targets, and tighter targets smear less.

**Non-autoregressive and convolutional, in FastSpeech's shape.**

| stage | where | what |
|---|---|---|
| grapheme to phoneme | host | Inflect's own frontend: espeak-ng rules to its 178 symbols |
| encoder | Edge TPU | one-hot tokens through a 1x1 convolution, a non-causal convolution stack over the sentence, and a log-duration head |
| length regulator | host | each encoding repeated for its predicted frames, with its position inside the token |
| decoder | Edge TPU | a causal dilated stack at 100Hz, state held by the host, 16 frames of 64-band log-mel per call |

**Only the decoder streams.** When the reply is spoken, its whole text is
known, so the encoder sees the full sentence in one call and prosody gets the
context it needs. The decoder emits a chunk at a time straight into the
vocoder, so the first audio waits for one encoder call and one chunk of each
model, not for the utterance.

**The embedding is a 1x1 convolution over one-hot tokens.** `GATHER` does not
map to the accelerator. A host lookup table would be simpler, but it is learned
computation, and the claim is that none of that runs on the CPU. Phonemisation
and length regulation stay on the host because neither is learned: one is
rules, the other is indexing, as the inverse STFT is.

**It is co-compiled beside ASR segment 1, at 1,174,721 parameters, and mostly
streams.** Compiled alone, the encoder caches 555KiB on-chip and the decoder
693KiB, one subgraph each, with no operation off the accelerator. Co-compiled
after segment 1 (ADR 0008), which keeps its 6.27MiB, they cache 87KiB and
stream 1.16MiB from host memory on every call: co-compiling three models
leaves far less than the 1.45MiB segment 1 leaves alone. Beside segment 0 and
the vocoder instead, they stream 1.02MiB and push both of those slightly
off-chip too. Streaming 1.17MiB cost segment 0 4.55ms a call
(`results/m3_coresidency.md`), which predicted about 2.5ms per 160ms decoder
chunk and 2ms per sentence for the encoder. Measured on the Pi, streaming takes
the decoder from 2.22 to 4.88ms a chunk and the encoder from 6.00 to 6.45ms a
sentence (`results/m4_text_to_mel.md`). That is the price of keeping every model
resident, so the system can listen while it speaks. Swapping segment 1 out
while speaking would cache the whole model, at a reload at every turn and no
barge-in.

**The encoder takes 320 phonemes at 192 channels, without Inflect's blanks.**
Inflect puts a blank between every pair of symbols, which doubles each sequence
and carries no identity: it helps VITS learn alignment, and durations come
here from the teacher instead. The student drops the blanks and adds each
one's duration to the phoneme after it. The corpus keeps Inflect's tokens as
spoken, so the merge happens in the data loader, where it can change. Over the
28,032 sentences of train-clean-100 that Inflect speaks in one piece, that
leaves a median of 206 phonemes, a 99th percentile of 287, and one sentence
over 320, at 330. 320 by 192 is a shape ADR 0009 compiled to one subgraph, and
192 channels suits the parameter budget better than the 256 that ADR allowed.
The host splits longer text at word boundaries, as Inflect does at 280
characters.

**It is judged by the teacher and by the ASR.** Mel distance to the teacher and
duration error measure the distillation. The ASR on the Corals transcribing
the result measures intelligibility with no listener in the loop. Listening
decides.

## Consequences

- The model speaks with one voice, Inflect's, and inherits its prosody.
- The host needs espeak-ng and the frontend in whatever process phonemises. On
  the Pi that is only the Inflect venv, which is numpy 2, so
  `tools/phoneme_server.py` runs the frontend there as its own process.
- Training needs a GPU: TensorFlow has no CPU gradient for dilated convolutions.
- Durations are converted from Inflect's 10.67ms frames to ours by assigning
  each of our frames to the token whose time span holds its centre, so they sum
  to exactly the frames our frontend computes.
- Corpus sentences are limited to what Inflect speaks in one piece, 280
  characters, so no silence is spliced in that its durations do not cover.
  Sentences whose phonemes include a symbol outside Inflect's set, such as a
  nasal tilde, are skipped; Inflect cannot tokenise them either. That was 1 in
  1,500 sampled.
- LibriSpeech transcripts carry no punctuation, which matches what the ASR
  produces in speech in and speech out, but not text written with commas and
  full stops.

## Alternatives considered

**Recordings with a forced aligner.** Monotonic alignment search or an
external aligner gives durations for real speech, but the vocoder's history
says real recordings are the harder target, and distillation gets durations
exactly.

**Autoregressive decoding, as Tacotron does.** Each frame would depend on the
previous one, so every 10ms of output is a USB round trip, and its attention is
the kind of op this toolchain maps worst.

**Porting Inflect's acoustic model.** Its encoder is a transformer and its
decoder a normalising flow sampled with noise. ADR 0010 already declined to
adopt it: it ships no integer-quantised export and does not stream.

**Characters instead of phonemes.** No espeak dependency, but English spelling
would spend a small model's capacity on pronunciation.
