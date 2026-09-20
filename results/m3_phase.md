# The vocoder's problem is phase, and the metrics could not see it

Two adversarial runs, 235,000 steps, two corpora, two discriminators, and no
audible change (`results/m3_listening.md`). This is how that was diagnosed and
what it cost to find out.

## The listening ladder

Every file below is the same 2.56 seconds, varying one thing at a time. Mel
distance is the metric the training loop selected on. The judgements are the
author's, by ear.

| what was done | mel distance | how it sounded |
|---|---|---|
| STFT round trip, nothing changed | 0.0032 | indistinguishable |
| PQMF analysis then synthesis, no model | 0.0009 | "quite good" |
| 64 mel bands, **recording's own phase** | 0.2373 | close to the reference, very slightly tinnier |
| exact magnitudes, **estimated phase** | 0.1077 | clearly tinnier |
| 64 mel bands and estimated phase | 0.2638 | tinnier again, still better than the vocoder |
| the trained vocoder at 25,000 adversarial steps | 1.218 | worst of the set |

## What that establishes

**The conditioning is adequate.** With correct phase, audio rebuilt from 64 mel
bands sounds close to the recording. Nothing needs to change in the frontend,
and the ASR encoder keeps the features it was measured on.

**The filterbank is transparent.** 0.0009 mel, confirmed by ear.

**Phase is the defect.** Exact magnitudes with estimated phase sound worse than
mel-limited magnitudes with exact phase, and the trained vocoder sounds worse
than Griffin-Lim, an iterative estimator with no learned parameters. A 3.90M
parameter network trained adversarially for 235,000 steps loses to an algorithm
that knows nothing.

**The metrics ranked these backwards, but not for the reason first written
here.** Mel distance scored the mel compression at 0.2373 and the phase loss at
0.1077, the opposite order from listening.

The first draft of this file claimed mel distance "cannot represent a phase
error at all". That is false, and the phase budget below disproves it: the
metric ranks five phase perturbations in exactly the order a listener does,
because inconsistent phase makes overlap-add cancel differently and that moves
the magnitudes it does measure.

The failure is narrower. Mel distance ranks errors of the same kind correctly
and mis-ranks across kinds: 0.1077 of phase error sounds clearly worse than
0.2373 of mel-band compression. So it can be trusted to compare two phase
predictions, and not to decide whether phase or conditioning deserves the next
week of work. That is the decision it got wrong, three times.

## Why a stack of transposed convolutions struggles here

The generator produces 640 audio samples per mel frame by upsampling 5x, 4x then
2x with bare transposed convolutions. Each one leaves imaging artifacts, and an
imaging artifact is phase noise by construction. The artifact belongs to the
architecture, so it survives a change of corpus, of loss, and of training
length, which is the pattern that took three experiments to recognise.

## An inverse-STFT head, and what INT8 costs it

The alternative is the one ISTFTNet, Vocos, Kokoro and Inflect all use: predict
a spectrum per frame and invert it, rather than generate samples. The inverse
transform is a constant linear map, so it compiles as a transposed convolution
with fixed weights, exactly as the PQMF filterbank does.

An 8-bit tensor has to carry the spectrum across the USB boundary, so the
representation is an architectural choice. Measured on the recording's own
spectrum, quantised and inverted with no model involved:

| scheme | mel distance | SNR to recording |
|---|---|---|
| float round trip, the floor | 0.0032 | 25.26dB |
| **log magnitude, cosine and sine** | **0.0161** | 25.12dB |
| linear magnitude, cosine and sine | 1.4161 | 24.82dB |
| real and imaginary parts | 1.7443 | 19.67dB |

Log magnitude costs 0.013 mel over float and is effectively transparent. Linear
magnitude is 88 times worse for the same eight bits, because speech magnitudes
span a range that linear levels cannot cover: a spectrogram of the two shows a
breath between words surviving in the logarithmic version and quantised to
nothing in the linear one. This is the lesson mu-law companding already taught
the current vocoder (`results/m3_int8.md`), arriving again at a different point
in the pipeline.

Note that SNR moves by 0.3dB across schemes that differ by two orders of
magnitude in mel distance. SNR is dominated by loud samples and says almost
nothing about the quiet detail that separates these.

## The head compiles

Compiler 16.0.384591198, reports in `results/op_support.md`.

| probe | result |
|---|---|
| `istft_transform_only`, kernel 512 stride 160 | 1 subgraph, 1.04MiB |
| `istft_polar_to_rectangular`, MUL and TANH | 1 subgraph, 18.00KiB |
| `istft_head_16f` / `_64f` / `_128f` | 1 subgraph each, 1.10MiB |
| `antialiased_upsample`, the smaller alternative | 1 subgraph, 86.25KiB |

The whole head at 128 frames maps as one subgraph: `TRANSPOSE_CONV`, three
`CONV_2D`, `CONCATENATION`, two `MUL` and two `TANH`, nothing on the CPU. At 128
frames by 514 channels the intermediate is 65,792 elements, just inside the
limit ADR 0009 measured.

## How accurate the predicted phase has to be

Magnitudes exact, phase perturbed by a known amount, inverted with overlap-add.
`independent` draws an error for every bin of every frame, which is what an
unconstrained per-frame head produces. `per frame` shares one offset across all
257 bins, a small time shift of that window. `consistency` is how far the
result is from being a real spectrogram: the relative distance between the
perturbed spectrum and the transform of its own inverse.

| error (radians) | independent | per frame | consistency, independent |
|---|---|---|---|
| 0.05 | 0.023 | 0.018 | 0.046 |
| 0.10 | 0.041 | 0.032 | 0.083 |
| 0.20 | 0.084 | 0.066 | 0.161 |
| 0.40 | 0.194 | 0.134 | 0.318 |
| 0.80 | 0.501 | 0.249 | 0.561 |
| 1.60 | | 0.471 | |
| random | 1.210 | 0.478 | 0.824 |

Judged by ear: 0.10 is clean in both kinds and the two are hard to tell apart.
0.40 independent starts to degrade. 0.80 per frame is slightly worse than that.
1.60 per frame is wobbly. Random phase is bad.

**Those judgements follow mel distance, in order, across all five.** A shared
offset is cheaper per radian, because overlap-add partly absorbs a time shift,
but it is not perceptually free: 0.249 sounds worse than 0.194 regardless of
which kind produced it. An earlier draft of this file proposed designing a loss
that ignores per-frame phase offsets on the strength of the per-radian numbers.
The listening test does not support it.

**The bar for the head: about 0.1 radians of independent phase error**, which
costs 0.041 mel. Twice that is audible. For scale, the mel conditioning costs
0.237 and the current waveform vocoder scores 1.218, which is what fully random
phase scores.

## Not yet verified

- That a trained network can predict this spectrum well. Everything above uses
  the recording's own, and only bounds what the architecture permits.
- Phase consistency in a trained model. A network predicting cosine and sine
  separately does not produce a unit vector, and neighbouring frames need not
  agree where their windows overlap.
- Whether `exp` on the host, which magnitude expansion needs, keeps the Pi
  inside its real-time budget.
