"""Speaks held-out sentences with the text-to-mel model and transcribes them back.

The deployed ASR's word error rate on synthesised speech is the intelligibility
score. Every condition gets the same second of trailing silence and the same
streaming ASR and beam search. The ASR commits its last word late, and 200ms
of silence cost every condition about 1.5 points of WER on 20 sentences, so
the silence keeps that out of the comparison:

  teacher   Inflect's own audio, the ceiling distillation aims at
  vocoded   Inflect's log-mel through our vocoder, what the vocoder alone costs
  spoken    phonemes through the text-to-mel model, with its own durations,
            then through our vocoder: the system

Sentences come from the distilled corpus's held-out split, which carries each
one's phonemes, so no phonemiser is needed here. Without --edgetpu the TFLite
reference interpreter runs the same INT8 arithmetic on the host CPU, as in
transcribe.py. With it, segment 0 and the vocoder use usb:0, segment 1 and the
text-to-mel models usb:1, the co-compiled layout of ADR 0011, and the timings
are the Pi's.
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import sentencepiece as spm
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import corpus_root, load_manifest
from coral_speech.decode import word_error_rate
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES, corpus_prior, log_mel
from coral_speech.lm import NgramLM
from coral_speech.regulate import drop_blanks
from coral_speech.runtime import StreamingPipeline, StreamingSession
from coral_speech.speak import Speaker
from coral_speech.stream import LiveSpectralVocoder, LiveTranscriber
from transcribe import make_interpreter

TRAILING_SILENCE = SAMPLE_RATE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-model", action="append", required=True, help="segment 0, then segment 1")
    parser.add_argument("--vocoder-model", required=True)
    parser.add_argument("--encoder-model", required=True, help="text-to-mel encoder")
    parser.add_argument("--decoder-model", required=True, help="text-to-mel decoder")
    parser.add_argument("--lookahead", type=int, default=16, help="the decoder's trained output delay")
    parser.add_argument("--edgetpu", action="store_true")
    parser.add_argument("--subset", default="distil-dev")
    parser.add_argument("--limit", type=int, default=0, help="0 speaks the whole subset")
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--lm", default="assets/lm/pieces4.pkl")
    parser.add_argument("--asr-chunk", type=int, default=8)
    parser.add_argument("--vocoder-chunk", type=int, default=16)
    parser.add_argument("--blank", type=int, default=1023)
    parser.add_argument("--samples", type=int, default=4, help="sentences whose audio is written out")
    parser.add_argument("--out", default="build/round_trip")
    parser.add_argument("--results", default="results/m4_round_trip.jsonl")
    args = parser.parse_args()

    device = lambda name: name if args.edgetpu else None
    asr = StreamingPipeline([StreamingSession(make_interpreter(m, device(f"usb:{i}")))
                             for i, m in enumerate(args.asr_model)])
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    lm = NgramLM.load(args.lm)
    prior = corpus_prior()
    mean, std = prior[0], np.sqrt(prior[1])
    vocoder_session = StreamingSession(make_interpreter(args.vocoder_model, device("usb:0")))
    speaker = Speaker(make_interpreter(args.encoder_model, device("usb:1")),
                      StreamingSession(make_interpreter(args.decoder_model, device("usb:1"))), args.lookahead)
    # The vocoder runs whole chunks only, so each sentence ends on a chunk of silence.
    silence = log_mel(np.zeros(WINDOW_SAMPLES + (args.vocoder_chunk - 1) * HOP_SAMPLES, np.float32))

    def transcribe(audio: np.ndarray) -> str:
        asr.reset()
        transcriber = LiveTranscriber(asr, tokenizer, args.asr_chunk, args.blank, lm=lm,
                                      beam_width=16, alpha=0.6, beta=3.0, prior=prior)
        audio = np.concatenate([audio, np.zeros(TRAILING_SILENCE, np.float32)])
        block = args.asr_chunk * HOP_SAMPLES
        for start in range(0, audio.size, block):
            transcriber.push(audio[start : start + block])
        return transcriber.transcript()

    def vocode(mel_chunks):
        """Audio, the seconds until its first sample, and the seconds until its last."""
        began = time.perf_counter()
        vocoder_session.reset()
        vocoder = LiveSpectralVocoder(vocoder_session, args.vocoder_chunk, prior)
        pieces, stamps, frames = [], [], 0
        for mels in mel_chunks:
            frames += mels.shape[0]
            pieces.append(vocoder.push(mels))
            stamps.append(time.perf_counter())
        pieces.append(vocoder.push(silence))
        stamps.append(time.perf_counter())
        first = next(stamp for piece, stamp in zip(pieces, stamps) if piece.size)
        audio = np.concatenate([*pieces, vocoder.flush()])[: frames * HOP_SAMPLES]
        return audio, first - began, time.perf_counter() - began

    rows = load_manifest(args.subset, max_duration=1e9)[: args.limit or None]
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    references, heard = [], {"teacher": [], "vocoded": [], "spoken": []}
    first_audio_ms, real_time_factor = [], []
    for index, row in enumerate(rows):
        phonemes, _ = drop_blanks(np.array(row["tokens"]), np.array(row["durations"]))
        teacher, rate = soundfile.read(corpus_root(args.subset) / row["audio"], dtype="float32")
        assert rate == SAMPLE_RATE
        vocoded, _, _ = vocode([log_mel(teacher)])
        # A generator, so the encoder and each decoder chunk run inside the timing.
        spoken, first, last = vocode(mels * std + mean for mels in speaker.speak(phonemes))
        first_audio_ms.append(first * 1000)
        real_time_factor.append(last / (spoken.size / SAMPLE_RATE))

        references.append(row["text"])
        for name, audio in (("teacher", teacher), ("vocoded", vocoded), ("spoken", spoken)):
            heard[name].append(transcribe(audio))
            if index < args.samples:
                soundfile.write(out / f"{index}_{name}.wav", audio, SAMPLE_RATE)
        if (index + 1) % 50 == 0:
            print(f"  {index + 1}/{len(rows)}  spoken WER so far "
                  f"{word_error_rate(references, heard['spoken'])['wer']:.4f}", flush=True)

    summary = {
        "subset": args.subset,
        "sentences": len(references),
        "edgetpu": args.edgetpu,
        "encoder": pathlib.Path(args.encoder_model).name,
        "decoder": pathlib.Path(args.decoder_model).name,
        "vocoder": pathlib.Path(args.vocoder_model).name,
        **{f"wer_{name}": round(word_error_rate(references, hyps)["wer"], 4) for name, hyps in heard.items()},
        "first_audio_p50_ms": round(float(np.median(first_audio_ms)), 1),
        "first_audio_p99_ms": round(float(np.percentile(first_audio_ms, 99)), 1),
        "real_time_factor_p50": round(float(np.median(real_time_factor)), 3),
    }
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")
    for i in range(min(args.samples, len(references))):
        print(f"\nREF:     {references[i]}")
        for name, hyps in heard.items():
            print(f"{name + ':':<8} {hyps[i]}")


if __name__ == "__main__":
    main()
