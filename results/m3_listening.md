# Listening to the vocoder

Every M3 result until now ended with "not yet verified: listening". This is that
check. It was done by ear by the author, on three sets of audio: the training
samples the pod wrote every 5,000 steps, the float against INT8 comparison at
`ckpt-221`, and the deployed step-95,000 model rendered on the Pi's own Coral.

## The verdict

**Buzzy, robotic and tinny, in float as much as in INT8.**

That separates the two problems. INT8 adds roughness, mostly in quiet passages,
which is what `results/m3_int8.md` measures. It is not what makes the audio
sound synthetic. The float model has the same character, so the fault is in the
generator or its training, not in quantisation.

## What was heard

| audio | file |
|---|---|
| training progression, steps 5k, 50k, 200k | `checkpoints/vocoder/mulaw/samples/step_*/0_generated.wav` |
| recording, float, INT8 at `ckpt-221` | `build/vocoder_gap_final/wide_mulaw_chunk16_pqmf-host_clip99.9/` |
| deployed step-95k model on the Coral | `build/listen16/0_edgetpu.wav` |

The Coral render is the first audio taken off the accelerator itself rather than
from TensorFlow. It scored 1.1183 mel over 16 utterances against the 1.118 in
`results/m3_on_device.md`, so the deployment path reproduces.

## Why no number caught this

`tools/train_vocoder.py` trained on multi-resolution STFT losses alone. Those
losses compare magnitude spectra. They say how much energy belongs at each
frequency and nothing about the phase relationships between harmonics, and
wrong phase between harmonics is what buzz is.

The evaluation metric has the same blind spot. Mel distance is computed from
magnitudes too, so a model can improve on it, as this one did from 0.994 to
0.607, while still sounding synthetic. Two measurements sharing a blind spot
agree with each other and neither one sees it.

This was predicted. The first commit of the training script says a discriminator
is the next step "only if the result is audibly buzzy". That condition is now
met.

## What changes

Adversarial training, in `src/coral_speech/discriminator.py`: HiFi-GAN's
multi-period discriminator at periods 2, 3, 5, 7 and 11, which folds the
waveform by period so a convolution compares one pitch cycle with the next, plus
a 3-scale waveform discriminator. 11.96M parameters against the generator's
3.90M. None of it is compiled, so it is free of every Edge TPU constraint and
the "zero operations on CPU" claim is untouched.

Checkpoint selection changes with it. Adversarial training usually makes mel
distance worse while the audio improves, so under `--adversarial` the run keeps
every evaluation's checkpoint in `picks/` and the choice is made by listening.
Selecting on mel distance would reliably pick the wrong one.

## Not yet verified

- Whether the discriminator fixes it. Nothing here has been trained yet.
- What adversarial training does to INT8. Sharper audio means wider activations,
  so the clipping percentiles, the quantisation gap and the Coral render all
  have to be measured again afterwards.
