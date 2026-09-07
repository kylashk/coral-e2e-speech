"""Streaming inference over a compiled INT8 model.

This is the code the Pi runs. It owns the ring buffers, because the Edge TPU has
no variable operations and cannot hold state between calls.

The trap this class exists to prevent: a ring buffer starts at a real value of
zero, and in an INT8 tensor real zero is the quantisation zero point, not the
zero byte. Filling initial state with zeros injects an offset of
-zero_point * scale into every state at the start of every utterance. It does
not crash and the model still emits plausible logits, it just transcribes
badly. Measured on an overfitted model it took word error rate from 0% to 69%.
"""

import numpy as np


class StreamingSession:
    """Feeds chunks through one compiled model, carrying state across calls."""

    def __init__(self, interpreter):
        self.interpreter = interpreter
        self.interpreter.allocate_tensors()
        self.inputs = self.interpreter.get_input_details()
        self.outputs = self.interpreter.get_output_details()

        assert len(self.inputs) == len(self.outputs), (
            f"{len(self.inputs)} inputs against {len(self.outputs)} outputs; "
            "a streaming model returns one state per state input plus its logits"
        )
        for detail_in, detail_out in zip(self.inputs[1:], self.outputs[1:]):
            assert tuple(detail_in["shape"]) == tuple(detail_out["shape"]), (
                "state inputs and outputs are not in matching order, so feeding "
                "outputs back would corrupt the ring buffers"
            )
        self.reset()

    def reset(self) -> None:
        """Sets every ring buffer to a real value of zero."""
        self.states = [
            np.full(d["shape"], int(d["quantization"][1]), dtype=d["dtype"])
            for d in self.inputs[1:]
        ]

    @staticmethod
    def _quantise(array, detail):
        scale, zero = detail["quantization"]
        if not scale:
            return array.astype(detail["dtype"])
        return np.clip(np.round(array / scale) + zero, -128, 127).astype(detail["dtype"])

    @staticmethod
    def _dequantise(array, detail):
        scale, zero = detail["quantization"]
        return (array.astype(np.float32) - zero) * scale if scale else array.astype(np.float32)

    def push(self, chunk: np.ndarray) -> np.ndarray:
        """Runs one chunk and returns dequantised logits."""
        self.interpreter.set_tensor(self.inputs[0]["index"], self._quantise(chunk, self.inputs[0]))
        for detail, state in zip(self.inputs[1:], self.states):
            self.interpreter.set_tensor(detail["index"], state)
        self.interpreter.invoke()
        logits = self._dequantise(
            self.interpreter.get_tensor(self.outputs[0]["index"]), self.outputs[0]
        )
        self.states = [self.interpreter.get_tensor(d["index"]) for d in self.outputs[1:]]
        return logits

    def transcribe(self, features: np.ndarray, chunk_frames: int) -> np.ndarray:
        """Streams a whole utterance, returning (time, vocab) logits."""
        self.reset()
        pieces = [
            self.push(features[:, :, start : start + chunk_frames])
            for start in range(0, features.shape[2], chunk_frames)
        ]
        return np.concatenate(pieces, axis=2)[:, 0]


class StreamingPipeline:
    """Chains segment models, carrying each one's ring buffers across chunks.

    The encoder is split across two accelerators, so a chunk passes through
    segment 0 on one device and segment 1 on the other. Each segment owns its
    own state; only the activation between them crosses the boundary, and it is
    small because the cut sits after a subsampling stage.
    """

    def __init__(self, sessions: list["StreamingSession"]):
        assert sessions, "a pipeline needs at least one segment"
        self.sessions = sessions

    def reset(self) -> None:
        for session in self.sessions:
            session.reset()

    def push(self, chunk: np.ndarray) -> np.ndarray:
        for session in self.sessions:
            chunk = session.push(chunk)
        return chunk

    def transcribe(self, features: np.ndarray, chunk_frames: int) -> np.ndarray:
        self.reset()
        pieces = [
            self.push(features[:, :, start : start + chunk_frames])
            for start in range(0, features.shape[2], chunk_frames)
        ]
        return np.concatenate(pieces, axis=2)[:, 0]
