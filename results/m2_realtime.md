# M2 in real time: keeping up with audio as it arrives

Raspberry Pi 5, two Coral USB Accelerators, the 464-hour checkpoint. Same models
and same split as `results/m2_hardware.md`.

## What this measures

`transcribe.py` fed chunks as fast as the accelerators accepted them and timed
only the encoder. That answers how fast the model can go. It does not answer
whether the whole system finishes a block of audio before the next one arrives,
and the filterbank and the decoder had never been timed at all.

`tools/listen.py` releases 80ms of audio every 80ms, so a consumer that cannot
keep up falls behind exactly as it would on live input. Every stage is inside
the budget: filterbank, both accelerators, and the incremental beam search with
language model fusion.

| run | blocks | missed deadline | median | p95 | max | budget |
|---|---|---|---|---|---|---|
| one utterance, 9.1s | 113 | **0** | 6.5ms | 6.9ms | 40.6ms | 80ms |
| forty utterances, 248.4s | 3,105 | **0** | 8.6ms | 10.3ms | 40.7ms | 80ms |

Blocks were handed over a median of 0.1ms after their release time and never
more than 1.0ms after it, so the pacer is not hiding a backlog. The Pi measured
48.3C at the end.

The maximum of about 40ms in both runs is the first block, which pays for the
delegate's first `invoke()`.

## Normalisation is what live audio actually costs

`normalise_features` subtracts a mean and divides by a standard deviation taken
over the whole utterance, so it cannot normalise the first frame until the last
one has arrived. Every accuracy figure recorded before this file depended on
that, which is a caveat those numbers did not carry.

`CausalNormaliser` keeps a running estimate instead. Greedy word error rate on
full dev-clean, on the accelerators, every row the same 2,590 utterances:

| normalisation | WER | cost |
|---|---|---|
| per utterance, cannot run live | 20.49% | |
| causal, halflife 150 frames, corpus prior | **21.36%** | +0.87 |
| causal, halflife 400 frames, corpus prior | 21.65% | +1.16 |
| causal, halflife 1000 frames, corpus prior | 22.45% | +1.96 |
| causal, halflife 400 frames, no prior | 28.78% | +8.29 |
| causal, halflife 150 frames, no prior | 29.03% | +8.54 |

Causal normalisation on its own costs about 8.5 points. Seeding the running
average with the corpus mean and variance recovers 7.7 of them.

So this was a cold start rather than a failure to adapt. Without a prior the
halflife barely matters, 29.03% against 28.78%, because the opening of every
utterance is mis-scaled whatever the time constant. With a prior the ordering
reverses and the shortest halflife wins, because adapting quickly is useful once
there is somewhere sensible to adapt from.

The same effect is audible on one utterance:

    REF               I DON'T WANT YOU TO I LOVE TO SEE YOU SO YOUNG AND HAPPY ONLY YOU
    HYP, no prior     BAD'T WANT YOU TO I LOVE TO SEE YOU SO YOUNG AND TY ONLY YOU
    HYP, with prior   I DON'T WANT YOU TO I LOVE TO SEE YOU SO YOUNG AND TY ONLY YOU

## Accuracy of the configuration that can actually run live

Halflife 150 with the corpus prior, everything else unchanged.

| set | decoder | per utterance | causal | cost |
|---|---|---|---|---|
| dev-clean | greedy | 20.49% | 21.36% | +0.87 |
| dev-clean | beam + 4-gram LM | 13.99% | 14.54% | +0.55 |
| test-clean | greedy | 21.11% | 21.66% | +0.55 |
| test-clean | beam + 4-gram LM | 14.32% | **14.67%** | +0.35 |

14.67% on test-clean, streaming, causal throughout, every learned operation on
the accelerators, comfortably inside real time.

## Known limit: the decoder gets slower the longer it runs

The beam holds one prefix per candidate as an immutable tuple and copies it on
every extension, so the cost of a frame grows with the number of tokens emitted
so far. Feeding 3,000 frames to the decoder alone on the Pi:

| frames decoded | cost per frame |
|---|---|
| 0 to 500 | 0.97ms |
| 1,000 to 1,500 | 2.92ms |
| 2,000 to 2,500 | 5.16ms |
| 2,500 to 3,000 | 6.26ms |

That is linear in prefix length, so quadratic over a stream that never ends.

It does not threaten the runs above. Real speech emits far fewer tokens per
frame than this benchmark's random logits, which is why 248 seconds of audio
moved the median from 6.5ms to 8.6ms rather than off the scale. But a microphone
left on does not stop, and the growth has no bound.

The fix is to finalise the transcript periodically and start a new prefix. The
language model only ever looks at the last three pieces, and text far enough
back can no longer change, so nothing is lost by cutting it. That needs a rule
for when a prefix is settled, which is a design question rather than a patch,
and it is not answered here.
