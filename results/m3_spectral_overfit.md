# The spectral vocoder can learn phase

The waveform vocoder's phase carries about as much information as random phase,
after 235,000 adversarial steps across two corpora (`results/m3_phase.md`).
Before spending another run, the inverse-STFT head from ADR 0010 was asked to
memorise a single utterance. A model that cannot fit one will not generalise to
thousands, and the answer costs minutes.

`tools/overfit_spectral.py`, one A40, 3.36M parameters, 248 frames of
`LJ050-0079.wav`, raw data in `results/m3_overfit_spectral.jsonl`.

## It clears the bar

| step | phase error (radians) | mel distance |
|---|---|---|
| 1 | 1.567 | 8.872 |
| 2,000 | 0.507 | 0.246 |
| 6,000 | 0.201 | 0.125 |
| 10,000 | 0.117 | 0.057 |
| 14,000 | 0.085 | 0.046 |
| 20,000 | **0.060** | **0.034** |

Phase error is the angle between predicted and target bins, weighted by the
target's magnitude, because the angle of a silent bin is arbitrary.

Step 1 sits at 1.567 radians, which is the value for uncorrelated phase and
where the waveform vocoder stayed. By step 20,000 it is 0.060, below the 0.1
radians that `results/m3_phase.md` measured as clean, and still falling. The
mel distance of 0.034 is below the 0.041 that 0.1 radians of phase error costs,
and far below the 0.237 the mel conditioning itself costs.

This does not say the architecture generalises. It says phase is learnable
here, which is exactly what the waveform generator failed to demonstrate in
235,000 steps on real data.

## Two bugs found by running it

**The inverse transform was built inside the graph.** `inverse_kernel` called
`.numpy()` on the synthesis window, which works in eager mode and raises under
`tf.function`. Every unit test passed, because tests run eagerly. It was caught
by running the tool on a CPU first, which needs a configuration with no dilated
convolutions since TensorFlow has no CPU gradient for those.

**The magnitude head fed `exp` unbounded and reached NaN inside 250 steps.**
The first GPU run produced NaN at every reported step. The log magnitude is now
clamped to [-11.5, 6.0], which is the range an INT8 export has to cover anyway,
using `MINIMUM` and `MAXIMUM`, both of which map to the accelerator. The
untrained head starts at -5.0 rather than on the floor, where the clamp would
stop its gradient. A test now drives the head with weights 500 times too large
and asserts the output stays finite and in range.

## Not yet verified

- Generalisation. One utterance, memorised.
- INT8. Measured only in float here; the quantisation ceiling for this
  representation is 0.0161 mel (`results/m3_phase.md`), but the network's own
  arithmetic in INT8 is unmeasured.
- Whether it compiles as a whole model rather than as the probes that stood in
  for it.
- Listening. The generated audio is in `build/overfit_spectral/`.
