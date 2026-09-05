"""Causal separable convolution encoder, in paired batch and streaming form.

Both forms share one weight dictionary and one sub-block implementation, so the
streaming model is the batch model with its left context supplied explicitly
rather than assumed to be zeros. Any divergence between them is a bug in the
ring buffer, not a modelling choice, which is what makes the equivalence test in
tests/test_encoder.py meaningful.

Shapes are (batch, 1, time, channels) throughout, because 1D convolution has to
be expressed as 2D convolution with a height of 1.
"""

import dataclasses

import numpy as np
import tensorflow as tf


@dataclasses.dataclass(frozen=True)
class Block:
    """A run of `repeats` separable sub-blocks wrapped in one residual."""

    channels: int
    kernel: int
    dilation: int = 1
    stride: int = 1
    repeats: int = 1

    def context(self) -> int:
        """Left context one sub-block needs, in frames at its own input rate."""
        return (self.kernel - 1) * self.dilation


@dataclasses.dataclass(frozen=True)
class EncoderConfig:
    blocks: tuple[Block, ...]
    n_mels: int = 64
    proj_dim: int = 640
    vocab: int = 1024

    def total_stride(self) -> int:
        stride = 1
        for block in self.blocks:
            stride *= block.stride**block.repeats
        return stride

    def receptive_field(self) -> int:
        """Input frames influencing one output frame."""
        field, stride = 1, 1
        for block in self.blocks:
            for _ in range(block.repeats):
                field += block.context() * stride
                stride *= block.stride
        return field


def parameter_count(config: EncoderConfig) -> dict[str, int]:
    counts = {"depthwise": 0, "pointwise": 0, "residual": 0, "bias": 0}
    channels_in = config.n_mels
    for block in config.blocks:
        block_in = channels_in
        for _ in range(block.repeats):
            counts["depthwise"] += block.kernel * channels_in
            counts["pointwise"] += channels_in * block.channels
            counts["bias"] += block.channels
            channels_in = block.channels
        if block.stride == 1:
            counts["residual"] += block_in * block.channels + block.channels

    counts["projection"] = channels_in * config.proj_dim + config.proj_dim
    counts["output"] = config.proj_dim * config.vocab + config.vocab
    counts["total"] = sum(counts.values())
    return counts


def init_weights(config: EncoderConfig, seed: int = 0) -> dict:
    """Draws float weights shared by both the batch and streaming forms."""
    rng = np.random.default_rng(seed)

    def draw(*shape):
        scale = np.sqrt(2.0 / np.prod(shape[:-1]))
        return rng.standard_normal(shape).astype(np.float32) * scale

    weights, channels_in = {"blocks": []}, config.n_mels
    for block in config.blocks:
        block_in, subs = channels_in, []
        for _ in range(block.repeats):
            subs.append(
                {
                    "depthwise": draw(1, block.kernel, channels_in, 1),
                    "pointwise": draw(1, 1, channels_in, block.channels),
                    "bias": np.zeros(block.channels, dtype=np.float32),
                }
            )
            channels_in = block.channels
        entry = {"subs": subs}
        if block.stride == 1:
            entry["residual"] = draw(1, 1, block_in, block.channels)
            entry["residual_bias"] = np.zeros(block.channels, dtype=np.float32)
        weights["blocks"].append(entry)

    weights["projection"] = draw(1, 1, channels_in, config.proj_dim)
    weights["projection_bias"] = np.zeros(config.proj_dim, dtype=np.float32)
    weights["output"] = draw(1, 1, config.proj_dim, config.vocab)
    weights["output_bias"] = np.zeros(config.vocab, dtype=np.float32)
    return weights


def to_variables(weights: dict) -> dict:
    """Wraps drawn weights in tf.Variables so they can be trained."""
    if isinstance(weights, dict):
        return {k: to_variables(v) for k, v in weights.items()}
    if isinstance(weights, list):
        return [to_variables(v) for v in weights]
    return tf.Variable(weights)


def trainable(weights) -> list:
    """Flattens the weight tree into the list an optimiser expects."""
    if isinstance(weights, dict):
        return [v for value in weights.values() for v in trainable(value)]
    if isinstance(weights, list):
        return [v for value in weights for v in trainable(value)]
    return [weights]


def state_shapes(config: EncoderConfig, segment: tuple[int, int] | None = None):
    """Ring buffer shape for every sub-block in the segment, in call order."""
    start, end = segment or (0, len(config.blocks))
    shapes, channels_in = [], config.n_mels
    for index, block in enumerate(config.blocks):
        for _ in range(block.repeats):
            if start <= index < end:
                shapes.append((1, 1, block.context(), channels_in))
            channels_in = block.channels
    return shapes


def segment_input_channels(config: EncoderConfig, start: int) -> int:
    """Channel width entering a segment that begins at the given block."""
    return config.n_mels if start == 0 else config.blocks[start - 1].channels


def _sub_block(x, weights, left, block: Block):
    """One causal separable sub-block. Returns its output and its next state."""
    buffered = tf.concat([left, x], axis=2)
    context = block.context()
    # Negative indexing keeps the static shape that export needs while still
    # working when training traces with an unknown time dimension.
    new_left = buffered[:, :, -context:, :] if context else left

    # depthwise_conv2d rejects unequal row and column strides. Height is always 1
    # and the kernel is height 1, so striding both dimensions changes nothing.
    y = tf.nn.depthwise_conv2d(
        buffered,
        weights["depthwise"],
        strides=[1, block.stride, block.stride, 1],
        padding="VALID",
        dilations=[block.dilation, block.dilation],
    )
    y = tf.nn.conv2d(y, weights["pointwise"], strides=1, padding="SAME")
    return y + weights["bias"], new_left


def forward(
    config: EncoderConfig,
    weights: dict,
    x,
    states: list | None = None,
    segment: tuple[int, int] | None = None,
):
    """Runs the encoder. Pass states to stream, omit them to run a whole utterance.

    `segment` restricts the pass to a half-open range of blocks, which is how the
    model is split across two accelerators. The compiler's own --num_segments
    flag aborts on this model's 24 inputs, so the split is made here instead,
    where the graph is generated and the cut point is chosen deliberately.

    Returns (logits, new_states). In batch mode the states are zeros on entry and
    the returned states are ignored.
    """
    start, end = segment or (0, len(config.blocks))
    if states is None:
        # tf.shape rather than x.shape so a training graph can take a dynamic
        # batch without retracing. Export always passes states explicitly, so
        # this branch never runs where static shapes are required.
        batch = tf.shape(x)[0]
        states = [
            tf.zeros(tf.stack([batch, 1, shape[2], shape[3]]), dtype=x.dtype)
            for shape in state_shapes(config, (start, end))
        ]

    new_states, index = [], 0
    for block, block_weights in zip(config.blocks[start:end], weights["blocks"][start:end]):
        residual = x
        for repeat, sub_weights in enumerate(block_weights["subs"]):
            x, new_left = _sub_block(x, sub_weights, states[index], block)
            new_states.append(new_left)
            index += 1
            last = repeat == block.repeats - 1
            if not last:
                x = tf.nn.relu6(x)
        if "residual" in block_weights:
            projected = tf.nn.conv2d(residual, block_weights["residual"], strides=1, padding="SAME")
            x = x + projected + block_weights["residual_bias"]
        x = tf.nn.relu6(x)

    if end != len(config.blocks):
        return x, new_states

    x = tf.nn.conv2d(x, weights["projection"], strides=1, padding="SAME")
    x = tf.nn.relu6(x + weights["projection_bias"])
    x = tf.nn.conv2d(x, weights["output"], strides=1, padding="SAME")
    return x + weights["output_bias"], new_states
