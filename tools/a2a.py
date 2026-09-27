"""Speech in, text, speech out: hear a recording, transcribe it, and say it back.

The input is played in 80ms blocks at the speed it was spoken, and the ASR
encoder transcribes it on both Corals, as in duplex.py. When the input ends,
Inflect's frontend turns the transcript into phonemes (`tools/phoneme_server.py`),
the text-to-mel model on the second Coral speaks them a decoder chunk at a time
(ADR 0011), and the spectral vocoder on the first turns each chunk into audio.
The reply starts as soon as its first vocoder chunk is ready, not when the
sentence is done.

The reply repeats the transcript, so recognition errors are audible in the
output. The reply is then transcribed again, and its word error rate against
what was heard scores whether it said what it meant to.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import sentencepiece as spm
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import ROOT, load_manifest
from coral_speech.decode import word_error_rate
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES, corpus_prior, log_mel
from coral_speech.lm import NgramLM
from coral_speech.runtime import StreamingPipeline, StreamingSession
from coral_speech.speak import Speaker
from coral_speech.stream import FrameAssembler, LiveSpectralVocoder, LiveTranscriber, paced_blocks
from coral_speech.text import speakable
from transcribe import make_interpreter


def start_phonemiser(args):
    """Starts Inflect's frontend in its own venv and waits until it is warm."""
    server = subprocess.Popen(
        [args.g2p_python, args.g2p_server, "--model-dir", args.inflect_dir],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    ready = json.loads(server.stdout.readline())
    assert ready.get("ready"), f"the phonemiser did not start: {ready}"
    return server, ready["load_seconds"]


def phonemise(server, name: str, text: str) -> dict:
    server.stdin.write(json.dumps({"id": name, "text": text}) + "\n")
    server.stdin.flush()
    return json.loads(server.stdout.readline())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-model", action="append", required=True,
                        help="segment 0 (co-compiled with the vocoder), then segment 1 (with text-to-mel)")
    parser.add_argument("--asr-device", action="append", help="defaults to usb:0 then usb:1")
    parser.add_argument("--vocoder-model", required=True, help="spectral vocoder, co-compiled with segment 0")
    parser.add_argument("--vocoder-device", default="usb:0")
    parser.add_argument("--encoder-model", required=True, help="text-to-mel encoder, co-compiled with segment 1")
    parser.add_argument("--decoder-model", required=True, help="text-to-mel decoder, co-compiled with segment 1")
    parser.add_argument("--text-to-mel-device", default="usb:1")
    parser.add_argument("--lookahead", type=int, default=16, help="the decoder's trained output delay")
    parser.add_argument("--wav", help="16kHz mono file; otherwise --index picks from --subset")
    parser.add_argument("--reference-text", default="", help="transcript of --wav, for word error rate")
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--index", type=int, default=1500)
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--lm", default="assets/lm/pieces4.pkl")
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--asr-chunk", type=int, default=8)
    parser.add_argument("--vocoder-chunk", type=int, default=16)
    parser.add_argument("--blank", type=int, default=1023)
    parser.add_argument("--g2p-python", default=os.path.expanduser("~/inflect-onnx-venv/bin/python"))
    parser.add_argument("--g2p-server", default="tools/phoneme_server.py")
    parser.add_argument("--inflect-dir", default=os.path.expanduser("~/Inflect-Micro-v2-ONNX"))
    parser.add_argument("--out", default="build/a2a_out")
    parser.add_argument("--results", default="results/m4_a2a.jsonl")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Started before anything is timed, so its load is reported on its own.
    server, load_seconds = start_phonemiser(args)

    devices = args.asr_device or [f"usb:{i}" for i in range(len(args.asr_model))]
    assert len(devices) == len(args.asr_model), "give one --asr-device per --asr-model"
    prior = corpus_prior()
    mean, std = prior[0], np.sqrt(prior[1])
    pipeline = StreamingPipeline([StreamingSession(make_interpreter(m, d)) for m, d in zip(args.asr_model, devices)])
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    lm = NgramLM.load(args.lm) if args.beam else None
    listener = lambda: LiveTranscriber(pipeline, tokenizer, args.asr_chunk, args.blank, lm=lm,
                                       beam_width=args.beam, alpha=args.alpha, beta=args.beta, prior=prior)
    speaker = Speaker(
        make_interpreter(args.encoder_model, args.text_to_mel_device),
        StreamingSession(make_interpreter(args.decoder_model, args.text_to_mel_device)),
        args.lookahead,
    )
    vocoder = LiveSpectralVocoder(
        StreamingSession(make_interpreter(args.vocoder_model, args.vocoder_device)), args.vocoder_chunk, prior,
    )
    # The vocoder runs whole chunks only, so the reply ends on a chunk of silence.
    silence = log_mel(np.zeros(WINDOW_SAMPLES + (args.vocoder_chunk - 1) * HOP_SAMPLES, np.float32))

    if args.wav:
        audio, rate = soundfile.read(args.wav, dtype="float32")
        name, reference = pathlib.Path(args.wav).stem, args.reference_text
    else:
        row = sorted(load_manifest(args.subset), key=lambda r: r["duration"])[args.index]
        audio, rate = soundfile.read(ROOT / row["audio"], dtype="float32")
        name, reference = pathlib.Path(row["audio"]).stem, row["text"]
    assert rate == SAMPLE_RATE

    block_samples = args.asr_chunk * HOP_SAMPLES
    budget_ms = block_samples / SAMPLE_RATE * 1000
    print(f"{audio.size / SAMPLE_RATE:.1f}s in {budget_ms:.0f}ms blocks, ASR on {', '.join(devices)}, "
          f"text-to-mel on {args.text_to_mel_device}, vocoder on {args.vocoder_device}, "
          f"phonemiser warm in {load_seconds:.1f}s", flush=True)

    transcriber, assembler, spent = listener(), FrameAssembler(args.asr_chunk), []
    for block, late in paced_blocks(audio, block_samples):
        began = time.perf_counter()
        released = began - late
        for mels in assembler.push(block):
            transcriber.push_frames(mels)
        spent.append((time.perf_counter() - began) * 1000)
    heard = transcriber.transcript()
    heard_at = time.perf_counter()
    assert heard, "heard nothing, so there is nothing to say back"
    print(f"heard: {heard}", flush=True)

    g2p = phonemise(server, name, speakable(heard))
    phonemised_at = time.perf_counter()
    pieces, frames, first_audio_at = [], 0, None
    for phonemes in g2p["pieces"]:
        for mels in speaker.speak(np.array(phonemes)):
            frames += mels.shape[0]
            pieces.append(vocoder.push(mels * std + mean))
            if pieces[-1].size and first_audio_at is None:
                first_audio_at = time.perf_counter()
    pieces.append(vocoder.push(silence))
    first_audio_at = first_audio_at or time.perf_counter()
    pieces.append(vocoder.flush())
    spoken_at = time.perf_counter()
    reply = np.concatenate(pieces)[: frames * HOP_SAMPLES]
    server.stdin.close()
    server.wait()

    # The ASR commits its last word late; a second of silence lets it (round_trip.py).
    pipeline.reset()
    echo = listener()
    padded = np.concatenate([reply, np.zeros(SAMPLE_RATE, np.float32)])
    for start in range(0, padded.size, block_samples):
        echo.push(padded[start : start + block_samples])
    reply_heard = echo.transcript()

    soundfile.write(out / f"{name}_input.wav", audio, SAMPLE_RATE)
    soundfile.write(out / f"{name}_reply.wav", reply, SAMPLE_RATE)

    spent = np.array(spent)
    summary = {
        "input": name,
        "seconds": round(audio.size / SAMPLE_RATE, 1),
        "encoder": pathlib.Path(args.encoder_model).name,
        "decoder": pathlib.Path(args.decoder_model).name,
        "vocoder": pathlib.Path(args.vocoder_model).name,
        "heard": heard,
        "blocks": int(spent.size),
        "missed_deadline": int((spent > budget_ms).sum()),
        "asr_block_p50_ms": round(float(np.median(spent)), 2),
        "asr_block_p99_ms": round(float(np.percentile(spent, 99)), 2),
        "phonemiser_load_s": load_seconds,
        "phonemes": [len(p) for p in g2p["pieces"]],
        "phonemes_dropped": g2p["dropped"],
        "phonemise_ms": round((phonemised_at - heard_at) * 1000, 1),
        "first_reply_audio_after_input_ends_ms": round((first_audio_at - released) * 1000, 1),
        "reply_seconds": round(reply.size / SAMPLE_RATE, 2),
        "speech_real_time_factor": round((spoken_at - phonemised_at) / (reply.size / SAMPLE_RATE), 3),
        "reply_heard": reply_heard,
        "reply_wer_against_heard": round(word_error_rate([heard], [reply_heard])["wer"], 4),
    }
    if reference:
        summary["reference"] = reference
        summary["wer"] = round(word_error_rate([reference], [heard])["wer"], 4)
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
