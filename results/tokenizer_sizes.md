# BPE vocabulary size against cost

Corpus: 1,631,311 words. Output layer sized at d=640.

| vocab | pieces/word | output layer | out-of-vocabulary rate |
|---|---|---|---|
| 128 | 2.83 | 0.08M params | none |
| 256 | 2.36 | 0.16M params | none |
| 512 | 2.00 | 0.33M params | none |
| 1024 | 1.74 | 0.66M params | none |
| 2048 | 1.53 | 1.31M params | none |
