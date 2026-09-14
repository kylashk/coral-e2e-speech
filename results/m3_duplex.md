# Speech in and speech out on two Corals

Raspberry Pi 5, two Coral USB Accelerators. One recording is played in 80ms
blocks at the speed it was spoken. Each block goes through one log-mel frontend,
and its frames feed both the ASR encoder and the vocoder. `tools/duplex.py`, raw
data in `results/m3_duplex.jsonl`, `m3_duplex_checks.jsonl` and
`m3_duplex_latency.jsonl`.

The output speech is the input resynthesised from its log-mel. There is no
text-to-mel model yet, so this shows recognition and synthesis sharing the
hardware in real time, the plumbing a text-to-speech model would plug into, and
not text-to-speech itself.

## Layout

| accelerator | models | on-chip | off-chip |
|---|---|---|---|
| `usb:0` | ASR segment 0 and the vocoder, co-compiled | 2.59MiB + 3.77MiB, 958KiB left | 14KiB + 7KiB |
| `usb:1` | ASR segment 1 | 6.27MiB | 10KiB |

The vocoder is the step 95,000 μ-law checkpoint clipped at the 99.9th
percentile (`results/m3_on_device.md`). Segment 0 and the vocoder are compiled
together by `tools/compile_duplex.sh`, because compiled separately they evict
each other on every call (ADR 0008).

## Co-compilation changes nothing either model computes

| | compiled separately | co-compiled |
|---|---|---|
| ASR, 100 dev-clean utterances, greedy words wrong | 114 of 448 | 114 of 448 |
| ASR, beam 16 and 4-gram LM, words wrong | 92 of 448 | 92 of 448 |
| ASR encoder per 80ms chunk | 4.65ms | 4.66ms |
| vocoder, 16 utterances, mel distance to recording | 1.118 | 1.118 |
| vocoder per 160ms chunk, whole host path | 10.80ms | 10.82ms |
| segment 0 and vocoder alternating on `usb:0` | **37.84ms** | **12.88ms** |

The last row is ADR 0008 on the real models: separately compiled, the pair pays
eviction on every call; compiled together, it costs what the two cost alone.

## Both at once, in real time

248.4 seconds of speech, 40 dev-clean utterances back to back in one stream with
no reset between them. ASR uses the live configuration: causal normalisation with
the corpus prior, beam 16 and the 4-gram language model.

| per 80ms block | |
|---|---|
| missed deadlines | **0 of 3,105** |
| p50 | 16.28ms |
| p99 | 22.00ms |
| max | 40.84ms |
| p50, blocks that also run the vocoder | 20.05ms |
| p50, blocks that only run ASR | 8.48ms |
| latest a block was handed over | 0.14ms |

The vocoder runs on every other block, because its chunk is 16 frames against the
encoder's 8. Even those blocks use a quarter of the budget. The maximum is the
first block, which loads the models onto the accelerators.

| output | |
|---|---|
| word error rate | 18.86% of 769 words |
| resynthesised speech, mel distance to the input | 1.105 |

The word error rate is not comparable with the 14.54% on full dev-clean in
`results/m2_realtime.md`. That figure resets state for every utterance; this is
one continuous stream of 40 utterances with the decoder's prefix growing
throughout, the case `m2_realtime.md` flags as its known limit.

The Pi measured 47.7C after the run. Its throttle register still shows only the
sticky flags from earlier runs, and the kernel has logged no under-voltage event
since 9 September.

## Not yet verified

- Listening to the resynthesised speech.
- A live microphone. The input here is a file played on the audio clock.
- Text to speech. That needs a text-to-mel model, which does not exist yet.
