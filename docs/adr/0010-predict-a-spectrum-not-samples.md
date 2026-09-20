# ADR 0010: The vocoder predicts a spectrum, not samples

Status: accepted
Date: 2026-09-20

## Context

The multiband generator produces 640 audio samples for every mel frame, by
upsampling 5x, 4x then 2x with transposed convolutions and recombining four
subbands with a fixed PQMF filterbank. It trains on multi-resolution STFT
losses, and since `results/m3_listening.md` it also trains against two
discriminators.

It sounds buzzy and tinny, in float and in INT8, on LibriSpeech and on
LJSpeech, before and after 235,000 steps of adversarial training.

`results/m3_phase.md` isolates why. With the recording's own phase, audio
rebuilt from the same 64 mel bands sounds close to the recording; with exact
magnitudes and estimated phase it sounds tinny. The conditioning is adequate
and phase is the defect. The trained generator is worse at phase than
Griffin-Lim, which has no learned parameters.

Both the training loss and the selection metric compare magnitude spectra, so
neither can represent a phase error. Three experiments changed the corpus, the
loss weighting and the training length, and none of them changed what the
metrics could not see.

## Decision

**Predict a spectrum per frame and invert it, rather than generate samples.**
The network outputs log magnitude and a phase angle as cosine and sine for each
of 257 frequency bins per 10ms frame. The host expands the magnitude, and a
fixed inverse STFT with overlap-add turns the spectrum into audio.

Phase becomes an explicit output that a loss can address directly, instead of a
property that has to emerge from stacked upsamplers whose imaging artifacts are
themselves phase noise.

**Carry the magnitude as log magnitude through INT8.** Measured on the
recording's own spectrum, log magnitude with 8-bit cosine and sine costs 0.0161
mel against a float floor of 0.0032. Linear magnitude costs 1.4161 and real and
imaginary parts cost 1.7443. The eight bits have to be spent logarithmically or
quiet detail is quantised away entirely, the same conclusion mu-law companding
reached for the current output stage.

**Keep the inverse transform in the graph where it fits, and on the host where
it does not.** The transform is a constant linear map and compiles as a
transposed convolution with kernel 512 and stride 160, measured at 1.04MiB on
chip. Magnitude expansion needs `exp`, which the compiler does not map, so a
logarithmic model expands on the host before inverting, exactly as the mu-law
vocoder synthesises on the host today (ADR 0008 and `results/m3_int8.md`).

**Decode in windows of at most 128 frames.** At 128 frames the concatenated
spectrum is 128 by 514, which is 65,792 elements, inside the envelope ADR 0009
measured. All three of 16, 64 and 128 frames compile to one subgraph.

## Consequences

- The multiband PQMF path is retired for this model. It was transparent, 0.0009
  mel, and is not the reason the vocoder sounds bad, but predicting subband
  samples is what the ISTFT head replaces. `coral_speech/pqmf.py` and
  `synthesis.py` stay: the deployed mu-law vocoder still uses them.
- The network runs at frame rate, 100Hz, rather than sample rate. Cost per
  second of audio falls sharply, and the released latency budget can buy width.
- Training needs a loss that can see phase. Multi-resolution STFT loss alone
  provably cannot, and keeping it as the only objective would repeat the last
  three experiments.
- A separate cosine and sine output does not lie on the unit circle, and
  nothing yet makes neighbouring frames agree where their windows overlap.
  Both are open.
- Mel distance is retained only as a regression guard. It cannot rank the thing
  this decision is about.

## Alternatives considered

**Anti-aliased upsampling.** A fixed low-pass filter after each transposed
convolution, as BigVGAN uses. It compiles, one subgraph at 86.25KiB. It treats
the imaging artifacts of sample-rate generation rather than removing
sample-rate generation, and it leaves phase implicit. Kept as a fallback if the
ISTFT head disappoints.

**More mel bands.** Rejected by measurement: with correct phase, 64 bands
already sound close to the recording, so the bands are not the binding
constraint.

**Adopting an off-the-shelf model such as Inflect or Kokoro.** Both publish
useful architectures, and Inflect is Apache-2.0 at 3.97M parameters. Neither
ships an integer-quantised or TFLite export, and neither streams, so adopting
one would abandon the claim this project exists to test. Their shared use of an
inverse-STFT head is evidence for this decision, not a substitute for it.
