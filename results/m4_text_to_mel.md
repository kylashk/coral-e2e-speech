# Text to mel on the Edge TPU

M4 is the streaming text-to-mel model of ADR 0011. It is distilled from
Inflect-Micro-v2, trained for 60,000 steps, and runs in INT8 on the second Coral
beside ASR segment 1, with every operation on the accelerator. On 200 held-out
sentences, the ASR on the Corals transcribes its speech at 10.2% word error
rate. The same ASR scores 9.9% on Inflect's own audio and 10.7% on Inflect's
log-mel through our vocoder. In speech in and speech out, the reply starts 42
to 49ms after the input ends. The Inflect stand-in took 2,807ms
(`results/m3_a2a.md`).

Raspberry Pi 5, two Coral USB Accelerators. Raw data is in
`m4_text_to_mel.jsonl` (training evals), `m4_round_trip.jsonl`,
`m4_round_trip_by_step.jsonl`, `m4_latency.jsonl` and `m4_a2a.jsonl`.

## What runs where

| stage | where | measured on the Pi |
|---|---|---|
| grapheme to phoneme | host, Inflect's frontend in its own process (`tools/phoneme_server.py`) | 0.6 to 2.9ms a sentence |
| encoder | `usb:1`, co-compiled with ASR segment 1 | 6.45ms a sentence |
| length regulation | host, numpy (`coral_speech/regulate.py`) | |
| decoder | `usb:1`, co-compiled with ASR segment 1 | 4.88ms per 160ms chunk |
| vocoder | `usb:0`, co-compiled with ASR segment 0 | `results/m3_spectral_int8.md` |
| `exp` and inverse STFT | host, numpy (`coral_speech/istft.py`) | |

The phonemiser matches the training corpus exactly: 40 of 40 held-out sentences
give the phonemes the distiller stored. Text over 280 characters is split
where Inflect splits it, and the pieces are spoken in turn.

## Training

9,798 sentences Inflect spoke at noise scale 0.33, after leaving out the one
over 320 phonemes, and 200 held out. 1,174,721 parameters, 60,000 steps
of 16 whole utterances, one L40S, 37 minutes. `tools/train_text_to_mel.py`.

| step | dev mel L1 | frames off per phoneme | total length off |
|---|---|---|---|
| 5,000 | 0.1563 | 0.42 | 3.7% |
| 10,000 | 0.1468 | 0.41 | 5.4% |
| 20,000 | 0.1500 | 0.43 | 1.4% |
| 30,000 | 0.1388 | 0.40 | 3.6% |
| 40,000 | 0.1378 | 0.39 | 3.6% |
| 60,000 | 0.1373 | 0.39 | 3.4% |

Mel L1 is on log-mel normalised by the corpus prior, with the teacher's
durations. Frames and length use the model's own durations. Dev mel stopped
moving after 40,000 steps. The training mel loss ended at 0.121, so the gap to
dev is 0.016.

## Compilation

`tools/export_text_to_mel.py`, calibrated on 32 training sentences regulated
with the teacher's durations, then `tools/compile_text_to_mel.sh`.

| | on-chip | off-chip | subgraphs | operations on CPU |
|---|---|---|---|---|
| encoder alone | 569.5KiB | 0 | 1 | 0 of 34 |
| decoder alone | 711.75KiB | 0 | 1 | 0 of 58 |
| co-compiled after segment 1 | 6.27MiB + 37KiB + 60.75KiB, 9.25KiB left | 10KiB + 532.5KiB + 651KiB | 1 each | 0 |

The three co-compiled models share one parameter cache and deploy together.

## Intelligibility

`tools/round_trip.py` speaks the 200 held-out sentences, 6,533 words, and the
deployed ASR transcribes them with beam search and the 4-gram language model.
One point of word error rate is 65 words.

| what the ASR hears | Mac CPU, INT8 reference | Pi, Edge TPU |
|---|---|---|
| Inflect's audio | 9.83% | 9.86% |
| Inflect's log-mel through our vocoder | 10.67% | 10.71% |
| M4 through our vocoder | 10.55% | 10.18% |

M4 through the vocoder scores the same as Inflect's own log-mel through the
vocoder. Both run the same INT8 models on both hosts. The two hosts differ by
0.37 points for M4, 24 words, and by under 0.05 for the other two.

| step | spoken WER, Mac CPU |
|---|---|
| 15,000 | 10.29% |
| 20,000 | 10.59% |
| 25,000 | 10.47% |
| 60,000 | 10.55% |

Word error rate stopped separating checkpoints by 15,000 steps, while mel L1
kept falling for another 25,000.

## Latency

Each model timed alone on `usb:1`, 300 runs, `tools/benchmark.py`.

| | compiled alone, fully cached | beside segment 1, mostly streamed |
|---|---|---|
| encoder, once a sentence | 6.00ms | 6.45ms |
| decoder, per 160ms chunk | 2.22ms | 4.88ms |

ADR 0011 predicted about 2.5ms for streaming the decoder's parameters and 2ms
for the encoder's, from segment 0's cost. Streaming costs the decoder 2.66ms and
the encoder 0.45ms. Segment 1 runs in 2.23ms beside them, and segment 1
followed by the decoder in 7.27ms, 0.16ms more than the two alone.

In the round trip on the Pi, the first audio of a sentence comes 22.6ms after
its phonemes are ready at the median, and 23.8ms at the 99th percentile. That
is one encoder call, two decoder chunks (the first chunk's 16 frames are all
lookahead), one vocoder chunk and the host inversion. The text-to-mel model,
vocoder and inversion together run at a real-time factor of 0.057.

## Speech in, text, speech out

`tools/a2a.py` on the Pi, five dev-clean utterances played at the speed they
were spoken. The reply is transcribed again and scored against what was heard.

| input | seconds | heard, WER | phonemes | end of input to reply audio | reply, WER against heard |
|---|---|---|---|---|---|
| 2035-147960-0005 | 6.6 | 5.0% | 102 | 45.2ms | 0% |
| 251-136532-0014 | 2.3 | 0% | 15 | 41.9ms | 50%, "CHARCOAL" heard as "CHARCO" |
| 3536-8226-0032 | 4.2 | 7.1% | 76 | 45.1ms | 0% |
| 3853-163249-0006 | 9.1 | 12.9% | 137 | 45.6ms | 10% |
| 3536-23268-0017 | 17.0 | 8.8% | 304 | 48.5ms | 7.0% |

Pooled, the ASR heard the inputs at 8.9% (11 of 124 words) and the replies at
6.5% against what was heard (8 of 123). No 80ms block missed its deadline and
`vcgencmd get_throttled` read 0x0 throughout.

## What falls flat

**The vocoder is the ceiling now.** M4 through the vocoder matches Inflect's
own log-mel through it, and both sit about 0.8 points above Inflect's audio.
A better text-to-mel model cannot show up in this metric until the vocoder
improves, and the vocoder is still a bit buzzy in float.

**Word error rate cannot rank these checkpoints.** It was flat from 15,000
steps while mel L1 improved by 5%. Whether that improvement is audible is a
listening question.

**The ASR mishears names in every condition**, Inflect's audio included:
"PLASMOID" as "PLAZA", "MANTELISH" as "MANTLE IS". That error is shared by all
three rows and is part of the 9.9% floor.

**One two-word reply lost its last syllable, and M4's mel lost it.** "YES
CHARCOAL" came back as "YES CHARCO". On the Mac, the same ASR hears Inflect
saying it correctly, and still hears it correctly after our vocoder, so neither
the ASR nor the vocoder drops it. M4's durations are not the cause either: they
match Inflect's to within one frame per phoneme, except the final /l/, which
gets 7 frames to Inflect's 9. What remains is the mel M4 draws for that
syllable.

Short text is not the cause, though the corpus gives reason to suspect it:
LibriSpeech sentences have a median of 204 phonemes, and only 51 of 9,798 have
fewer than 30, where this reply has 15. Speaking the first two and first four
words of each held-out sentence, Inflect at noise scale 0.33 against M4, both
through the same ASR on the Mac (`m4_short_phrases.jsonl`, a one-off
measurement whose scripts are not in `tools/`):

| words per phrase | Inflect's audio | Inflect's log-mel through our vocoder | M4 through our vocoder |
|---|---|---|---|
| 2, 400 words | 17.5% | 20.3% | 17.5% |
| 4, 800 words | 14.3% | 16.0% | 13.5% |

On short phrases M4 is as intelligible as Inflect's own audio.

**It speaks in Inflect's voice**, with Inflect's prosody, and only from
LibriSpeech-style text: uppercase, no punctuation.

## Reproducing

    .venv/bin/python tools/export_text_to_mel.py --checkpoint build/train_text_to_mel/ckpt/ckpt-24 --calibrate distil-train
    ./tools/compile_text_to_mel.sh
    .venv/bin/python tools/round_trip.py --asr-model build/encoders/dual_tpu_chunk8_seg0.tflite \
      --asr-model build/encoders/dual_tpu_chunk8_seg1.tflite \
      --vocoder-model build/vocoders/spectral_wide_chunk16_clip99.9.tflite \
      --encoder-model build/text_to_mel/text_to_mel_default_encoder.tflite \
      --decoder-model build/text_to_mel/text_to_mel_default_decoder_chunk16.tflite

On the Pi, add `--edgetpu` and pass the `_edgetpu.tflite` models: segment 0 and
the vocoder from `build/duplex_spectral`, and segment 1, the encoder and the
decoder from `build/text_to_mel/edgetpu`.
