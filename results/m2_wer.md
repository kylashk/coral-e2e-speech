# M2: word error rate

Model: `dual_tpu`, 8.81M parameters, causal, trained on LibriSpeech
train-clean-100 for 80,000 steps at batch 32 (AdamW, peak 8e-4, cosine decay).
Checkpoint `ckpt-41`. Decoding runs on the host; the accelerator emits logits.

## Results

| set | utterances | words | greedy | beam 16 + 4-gram LM |
|---|---|---|---|---|
| dev-clean | 2,590 | 47,801 | 35.10% | 24.58% |
| test-clean | 2,466 | 44,240 | 35.57% | **25.30%** |

test-clean was never used for tuning. Fusion weights (alpha 0.6, beta 3.0) were
chosen on a dev-clean slice, and the two sets agree within 0.7 points.

## Where the gain comes from

Measured on a 256-utterance dev slice:

| decoder | WER |
|---|---|
| greedy | 39.41% |
| beam 16, no language model | 39.27% |
| beam 16 + language model | 27.74% |

Beam search alone is worth 0.14 points. The acoustic model's alignments are
already sharply peaked, so summing them changes almost nothing, and effectively
the entire gain is language-model fusion. The language model is 44MB of
host-side n-grams and does not touch the accelerator.

## Training behaviour

WER was flat from step 45,000 to 80,000, oscillating between 38.8% and 40.5%,
while training loss kept falling from 31 to 24. That divergence is overfitting:
an 8.8M model on 100 hours. The last 35,000 steps bought nothing and cost about
three hours. There is no early stopping on dev WER, which is the fix.

## A measurement trap

Numbers quoted during training came from the first 256 utterances of a
duration-sorted manifest, which is the 256 *shortest* utterances. Short
utterances give CTC less context and weigh each error more heavily against a
short reference, so that slice ran roughly 4 points pessimistic against the full
set. Compare slices only against the same slice.

## What would move it further

Ordered by expected gain. The overfitting signature points at data first.

1. train-clean-360, roughly four times the training audio.
2. Early stopping on dev WER, which also cuts cost.
3. A larger language model. This one is trained on 10M words of a corpus with
   803M available.
