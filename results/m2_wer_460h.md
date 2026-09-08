# M2 with 464 hours: word error rate

Model: `dual_tpu`, 8.81M parameters, causal. Trained on LibriSpeech
train-clean-100 plus train-clean-360, 132,320 utterances over 464 hours, for
100,000 steps at batch 32 (AdamW, peak 8e-4, cosine decay, SpecAugment).
Best checkpoint by dev WER, step 95,000.

## Results

| set | greedy | beam 16 + 4-gram LM |
|---|---|---|
| dev-clean (2,590 utt, 47.8k words) | 20.26% | 13.77% |
| test-clean (2,466 utt, 44.2k words) | 20.72% | **14.02%** |

Against the 100-hour model on the same sets:

| set | 100h | 464h | relative |
|---|---|---|---|
| test-clean greedy | 35.57% | 20.72% | -41.7% |
| test-clean beam + LM | 25.30% | **14.02%** | **-44.6%** |

Everything except the training data is identical: same architecture, same
tokenizer, same language model, same fusion weights.

## Why more data was the right lever

The 100-hour run held 39-40% WER from step 45,000 to 80,000 while training loss
kept falling, which is overfitting rather than a capacity or schedule problem.
This run never triggered early stopping at patience 5. Fifteen of its twenty
evaluations set a new best, and it was still improving at step 95,000.

| step | WER | | step | WER |
|---|---|---|---|---|
| 5,000 | 67.09% | | 55,000 | 26.90% |
| 10,000 | 50.31% | | 60,000 | 25.30% |
| 20,000 | 37.32% | | 75,000 | 25.09% |
| 30,000 | 32.01% | | 80,000 | 23.48% |
| 40,000 | 28.79% | | 90,000 | 22.85% |
| 45,000 | 27.39% | | 95,000 | **22.78%** |

Improvement decelerated from about 2.0 points per 5,000 steps between steps
20,000 and 45,000 to about 0.46 between 45,000 and 95,000, and evaluation noise
on 256 utterances is roughly plus or minus 1.5 points, which is why several
intermediate evaluations went backwards without meaning anything. Training was
stopped at 100,000 steps by choice, not by the patience criterion.

## Cost

About 14 hours on an A40 at 0.49 USD per hour, roughly 7 USD, at 2.02 steps/s.
The 100-hour run took 7.8 hours on a 4090 at 3.2 steps/s.
