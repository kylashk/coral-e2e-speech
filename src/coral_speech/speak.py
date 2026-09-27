"""Phonemes to log-mel on the accelerators, a decoder chunk at a time (ADR 0011).

The encoder runs once per sentence. The host turns its duration head into whole
frames and repeats each encoding for them (`coral_speech.regulate`). The
decoder then streams those frames in chunks, carrying its state, and every
output frame is `lookahead` frames late: the host feeds that many zero frames
after the sentence and drops that many outputs from the start, exactly as
training did. The result is log-mel normalised by the corpus prior, which is
what the vocoder reads.

numpy only, because the Pi runs tflite-runtime without TensorFlow.
"""

import numpy as np

from coral_speech.regulate import durations_from, regulate
from coral_speech.runtime import StreamingSession


class Speaker:
    """An encoder interpreter and a decoder session, with the decoder's delay."""

    def __init__(self, encoder, decoder: StreamingSession, lookahead: int):
        self.encoder = encoder
        self.encoder.allocate_tensors()
        self.decoder = decoder
        self.lookahead = lookahead
        self.tokens = self.encoder.get_input_details()[0]
        # Two outputs of different widths: the encodings, and one log duration each.
        outputs = self.encoder.get_output_details()
        self.durations_out = next(d for d in outputs if d["shape"][-1] == 1)
        self.encodings_out = next(d for d in outputs if d["shape"][-1] != 1)
        self.chunk = decoder.inputs[0]["shape"][2]

    def encode(self, phonemes: np.ndarray):
        """(frames per phoneme, encodings) for one sentence."""
        _, _, max_phonemes, symbols = self.tokens["shape"]
        assert phonemes.size <= max_phonemes, f"{phonemes.size} phonemes; the encoder takes {max_phonemes}"
        one_hot = np.zeros(self.tokens["shape"], np.float32)
        one_hot[0, 0, np.arange(phonemes.size), phonemes] = 1.0
        self.encoder.set_tensor(self.tokens["index"], StreamingSession._quantise(one_hot, self.tokens))
        self.encoder.invoke()
        read = lambda d: StreamingSession._dequantise(self.encoder.get_tensor(d["index"]), d)
        log_durations = read(self.durations_out)[0, 0, : phonemes.size, 0]
        return durations_from(log_durations), read(self.encodings_out)[0, 0, : phonemes.size]

    def speak(self, phonemes: np.ndarray):
        """Yields (frames, n_mels) chunks of normalised log-mel as the decoder makes them."""
        durations, encodings = self.encode(phonemes)
        frames = regulate(encodings, durations)
        total = frames.shape[0]
        # Zero frames after the sentence: the lookahead, then up to a whole chunk.
        padded = np.zeros((-(-(total + self.lookahead) // self.chunk) * self.chunk, frames.shape[1]), np.float32)
        padded[:total] = frames

        self.decoder.reset()
        to_skip, to_emit = self.lookahead, total
        for start in range(0, padded.shape[0], self.chunk):
            mels = self.decoder.push(padded[None, None, start : start + self.chunk])[0, 0]
            skipped = min(to_skip, mels.shape[0])
            mels = mels[skipped : skipped + to_emit]
            to_skip, to_emit = to_skip - skipped, to_emit - mels.shape[0]
            if mels.shape[0]:
                yield mels
