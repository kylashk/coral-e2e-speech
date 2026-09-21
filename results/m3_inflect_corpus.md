# The first Inflect corpus was spelled out, letter by letter

The distillation test asks whether the target audio is what limits the vocoder,
by training on speech a 9.36M-parameter TTS generated instead of on real
recordings. The first corpus did not ask that question, because the speech in
it was not words.

## What happened

`tools/synthesise_inflect.py` took its sentences from a manifest and passed
them to `tts.synthesize()` unchanged. Every LibriSpeech transcript is
uppercase, and espeak-ng reads an all-caps token as an initialism, so Inflect
spelled each word out one letter at a time.

The manifest hid it. The script stored `normalise(text)` in the row while
sending the raw text to the model, so the transcripts looked correct next to
audio that was not.

## Evidence

Durations gave it away. The same sentences, as real recordings and as synthesis:

| Sentence | LibriSpeech | Inflect | Ratio |
| --- | --- | --- | --- |
| MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES ... | 5.855s | 15.968s | 2.73x |
| NOR IS MISTER QUILTER'S MANNER LESS INTERESTING ... | 4.815s | 10.965s | 2.28x |

Synthesising one sentence both ways, same seed, confirms the cause:

```
upper    9.32s   MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES
normal   2.82s   Mister quilter is the apostle of the middle classes
```

Across the corpus the mean utterance ran 18.8s, against 5.9s for the same
sentences as recordings.

## What it invalidates

A run reached step 25,000 on this corpus before the defect was found. Its
numbers are not comparable to anything:

```
eval  step  5000  mel 0.6735
eval  step 10000  mel 0.6417
eval  step 15000  mel 0.6610
eval  step 20000  mel 0.6725
eval  step 25000  mel 0.6253
```

Read against LJSpeech's 0.7045 at 25,000 steps, this looks like the
distillation hypothesis working. It is not evidence for it. Letter spelling has
a different phonetic and prosodic distribution from connected speech: longer
sustained vowels, more pauses, flatter prosody. Mel distance on that target
measures a different and easier task, so the gap says nothing about whether
clean synthetic audio is easier to vocode than a real recording.

The samples sounded wrong to the ear before the numbers were checked. The
1.28-second evaluation crop covered about one spelled letter, which is also why
the audio seemed to cut off.

## The fix

`speakable()` lowercases an all-caps transcript and capitalises the first
letter, and leaves normally cased text alone. Two tests cover both branches.

The regeneration also gated training on mean utterance duration below 8
seconds, so a corpus that was still spelled out could not reach the trainer.
That gate lived in the run script rather than in the repository, which is worth
promoting into `synthesise_inflect.py` as an assert on the finished manifest.

## What was deleted

The 2,703 spelled-out wavs, 1.6GB, at `data/inflect/wavs` on the pod. They are
reproducible from the script and the manifest, and nothing else referenced
them. The manifests and memmaps were overwritten by the regenerated corpus.
