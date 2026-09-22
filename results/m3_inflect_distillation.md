# Training on synthetic speech: the best vocoder so far

The same spectral vocoder and adversarial recipe that stayed buzzy on LJSpeech,
trained instead on speech that Inflect-Micro-v2 synthesised. It is still a bit
buzzy, and it is the best result this project has produced. It is also the
first run whose mel distance was still falling at 140,000 steps.

## Setup

| | |
|---|---|
| Corpus | 2,703 LibriSpeech dev-clean sentences, synthesised in normal casing (`results/m3_inflect_corpus.md`), 4.3 hours |
| Split | 2,603 train (4.1 hours), 100 dev (0.2 hours). 2,113 train utterances are long enough for the 1.49s crop |
| Model | `spectral.WIDE`, 3.36M parameters, 121 frames of context |
| Losses | multi-resolution STFT, LSGAN adversarial at weight 1.0, feature matching at weight 2.0 |
| Schedule | 175,000 steps, batch 16, 128-frame segments, peak learning rate 3e-4 with cosine decay to 5% |
| Hardware | one A40, 7.7 steps/s, 6.3 hours |

`tools/train_spectral.py`, output in `build/train_spectral_inflect_cased`.

## Mel distance on the Inflect dev set

| step | mel | | step | mel |
|---|---|---|---|---|
| 10,000 | 0.6550 | | 100,000 | 0.5857 |
| 25,000 | 0.6353 | | 120,000 | 0.5746 |
| 50,000 | 0.6319 | | 145,000 | **0.5561** |
| 75,000 | 0.5952 | | 175,000 | 0.5606 |

All 34 evaluations are in `build/train_spectral_inflect_cased/log.jsonl`. Every
evaluation kept its checkpoint beside its samples, because mel distance does
not select the model.

## Listening

Judged by ear on the step-175,000 samples on 2026-09-22: still a bit buzzy, and
clearly the best of every vocoder trained here.

## What this does and does not show

Two things changed from the LJSpeech run at once: the corpus and the length of
training. The comparison cannot separate them, and mel distances on different
corpora are not comparable.

The shape of the curve can be compared. On LJSpeech the same recipe was flat
from 15,000 steps to 25,000 (0.7137 to 0.7045) and sounded the same at 50,000
as at 25,000. The waveform vocoder ran past 200,000 steps on LibriSpeech and
stayed buzzy. On Inflect the curve fell for the whole run. That is what the
hypothesis predicted: a target without microphone noise, breath or room gives
the model something it can keep learning.

The control that would settle it is this recipe on LJSpeech for 175,000 steps.
If that also keeps falling and cleans up, training length was the cause.

The result is shown on one synthetic voice. A vocoder trained on it is not
shown to render anyone else's mel.

## Operations

The first launch died without a traceback at step 8,400, and two supervised
restarts from step 7,500 died near the same step with exit code 120. The
console log contains NUL bytes. None of the usual causes applied: the cgroup
recorded no OOM kill (peak 12.9GB of a 50GB limit), the GPU had no
uncorrected ECC errors, the host had been up 51 days, and `/workspace` wrote
200MB at 215MB/s and read it back intact.

A third restart, launched with `setsid` so that it shared no process group with
any ssh session, ran for six hours to completion. The cause is not
established. Launching long runs under `setsid` and a restart loop is the
working practice until it is.
