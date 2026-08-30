# ADR 0002: BPE-1024 output vocabulary

Status: accepted
Date: 2026-08-30

## Context

On-chip SRAM is 8MB per accelerator. Every parameter spent on the output layer
is a parameter not spent on encoder depth, and encoder depth is what moves word
error rate. The obvious idea is to pick the whole-word vocabulary that covers
the most English for the fewest parameters.

Measured on 1.63M words of Gutenberg prose, which is the domain LibriSpeech is
read from (`results/vocab_coverage.md` and `results/tokenizer_sizes.md`):

| vocabulary | output layer @ d=640 | utterance fully in vocab | OOV |
|---|---|---|---|
| 1,000 whole words | 0.64M params | 5.9% | yes |
| 10,000 whole words | 6.40M params | 66.0% | yes |
| 20,000 whole words | 12.80M params | 88.9% | yes |
| **1,024 BPE pieces** | **0.66M params** | **100%** | **none** |

## Decision

The output vocabulary is 1024 BPE wordpieces, trained on normalised transcripts.

## Rationale

The whole-word frontier is not a tradeoff, it is dominated. BPE-1024 costs the
same as a 1,000-word vocabulary and has no out-of-vocabulary failure mode at
all, because it can spell words it has never seen. Matching BPE's coverage with
whole words costs about twenty times the parameters and still has a ceiling.

Token coverage is the misleading metric. A 10,000-word vocabulary covers 96.6%
of tokens, which sounds close to solved, but the 3.4% it misses is concentrated
in content words. Function words are the head of the Zipf distribution and are
the part a vocabulary gets for free.

## Consequences

- The question "which English words should the model know" never has to be
  answered. This removes a whole class of dataset curation work.
- CTC needs more output frames than target tokens. At 1.74 pieces per word and
  2.8 words per second of read speech, targets arrive at about 4.9 tokens per
  second. An encoder at 8x subsampling emits 12.5 frames per second, leaving
  roughly 2.5x headroom. 8x subsampling is therefore safe, and it halves the
  compute in every layer above the subsampler.
- Decoding produces wordpieces, so a host-side n-gram language model for shallow
  fusion has to be built over the same pieces or applied after detokenisation.
