# Speech in, text, speech out, on the Pi

A recording is transcribed on both Corals and said back. Raspberry Pi 5, two
Coral USB Accelerators. `tools/a2a.py`, raw data in `results/m3_a2a.jsonl`.

The input is played in 80ms blocks at the speed it was spoken, as in
`results/m3_duplex.md`. When it ends, the transcript goes to Inflect-Micro-v2
on the Pi's CPU, which stands in for the text-to-mel model that does not exist
yet (M4). Its audio becomes log-mel, and the INT8 spectral vocoder on the
first Coral turns that back into speech (`results/m3_spectral_int8.md`). The
reply repeats the transcript, so recognition errors are audible.

## Layout

| where | what |
|---|---|
| `usb:0` | ASR segment 0 and the spectral vocoder, co-compiled |
| `usb:1` | ASR segment 1 |
| CPU, 2 threads | Inflect ONNX, its own process and venv (`tools/inflect_server.py` at faa6a5f; removed once M4 replaced it) |
| CPU | log-mel frontend, beam search, and the vocoder's `exp` and inverse transform |

Inflect runs in its own process because its ONNX export needs numpy 2 and the
project's Pi environment is on numpy 1.26 with tflite-runtime. It is capped at
two threads because the Pi browned out, and lost power, running it on four.

## One utterance

dev-clean `2035-147960-0005`, 6.6 seconds.

```
heard: I WHIRLED ROUND AND THERE ON ONE OF THOSE DRY GRAVEL BEDS WAS THE BIGGEST SNAKE I HAD NEVER SEEN
ref:   I WHIRLED ROUND AND THERE ON ONE OF THOSE DRY GRAVEL BEDS WAS THE BIGGEST SNAKE I HAD EVER SEEN
```

| stage | measured |
|---|---|
| ASR per 80ms block | 6.47ms p50, 14.54ms p99, none of 82 late |
| word error rate | 0.05, one word, which inverts the sentence |
| Inflect, text to 16kHz audio | 2,768ms for 5.12s of speech |
| end of input to first reply audio | 2,807ms |
| vocoder real-time factor | 0.028, including host inversion |
| reply against Inflect's own audio | 0.639 mel |

`vcgencmd get_throttled` read 0x0 before and after.

## What falls flat

**Latency is the stand-in.** 2,768 of the 2,807ms before the first reply audio
is Inflect synthesising the whole utterance before the vocoder sees a frame.
The accelerator stages add about 40ms. A text-to-mel model that emits frames as
it goes is where first-audio latency is won, not a faster vocoder.

**The reply is 0.639 mel from Inflect's own audio.** The float vocoder scores
0.551 on the same kind of audio, so about 0.1 of that is INT8, and
quantisation-aware training is the next step for it. The rest is the vocoder
itself, which is still a bit buzzy in float.

**One wrong word is enough to say the opposite.** Five percent word error rate
is ordinary for this model; said back, "never" for "ever" is not.

**The Pi's supply sags under sustained load.** It is not new:
`results/m2_hardware.md` counted 48 under-voltage events in a sustained
two-accelerator run. Today the kernel logged two more, and the Pi lost power
once, with the accelerators on their own powered hub and the official 27W
supply negotiating 5A (5.03V at idle). This run
stayed clean with the stages taking turns. A chain that runs all of them at
once needs the supply or cable fixed first.

## What held

Every learned stage except the labelled stand-in runs on the accelerators,
with no operation on the CPU. Recognition keeps up with a twelvefold margin
and the vocoder runs 36 times faster than real time.
