"""Discriminators for adversarial training. None of this reaches the accelerator.

The generator trained on multi-resolution STFT losses alone sounds buzzy, which
is what a magnitude-only loss predicts: it constrains how much energy sits at
each frequency and says nothing about the phase relationships between harmonics.
`results/m3_listening.md` records the judgement.

Two views of the waveform, following HiFi-GAN. The multi-period discriminator
folds the signal by a prime period and convolves along the folded axis, so it
sees whether successive pitch cycles agree, which is exactly what buzz gets
wrong. The multi-scale discriminator reads the flat waveform at three rates and
catches what no single period exposes. Both are thrown away after training, so
they use LeakyReLU and anything else the compiler cannot map.

Widths are narrower than HiFi-GAN's, whose discriminators outweigh this 3.90M
generator by more than ten to one at 22kHz. That is a deviation from the
published recipe, not a validated choice.
"""

import dataclasses

import numpy as np
import tensorflow as tf

LEAK = 0.1


@dataclasses.dataclass(frozen=True)
class DiscriminatorConfig:
    """A bank of period views and a bank of rate views, each ending in one score."""

    periods: tuple[int, ...] = (2, 3, 5, 7, 11)
    period_channels: tuple[int, ...] = (32, 128, 256, 512)
    period_kernel: int = 5
    period_stride: int = 3
    scales: int = 3
    scale_channels: tuple[int, ...] = (64, 128, 256, 512)
    scale_kernel: int = 15
    scale_stride: int = 4


def _stack_shapes(kernel: int, channels: tuple[int, ...]) -> list[tuple[int, int, int]]:
    """(kernel, in, out) for every convolution in one sub-discriminator, scorer last."""
    widths = (1,) + channels
    shapes = [(kernel, widths[i], widths[i + 1]) for i in range(len(channels))]
    return shapes + [(3, channels[-1], 1)]


def parameter_count(config: DiscriminatorConfig) -> dict[str, int]:
    counts = {"periods": 0, "scales": 0}
    for shapes, key, count in (
        (_stack_shapes(config.period_kernel, config.period_channels), "periods", len(config.periods)),
        (_stack_shapes(config.scale_kernel, config.scale_channels), "scales", config.scales),
    ):
        counts[key] = count * sum(kernel * inputs * outputs + outputs for kernel, inputs, outputs in shapes)
    counts["total"] = sum(counts.values())
    return counts


def init_weights(config: DiscriminatorConfig, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)

    def stack(shapes, period_axis: bool):
        drawn = []
        for kernel, inputs, outputs in shapes:
            shape = (kernel, 1, inputs, outputs) if period_axis else (1, kernel, inputs, outputs)
            scale = np.sqrt(2.0 / (kernel * inputs))
            drawn.append({
                "kernel": (rng.standard_normal(shape) * scale).astype(np.float32),
                "bias": np.zeros(outputs, dtype=np.float32),
            })
        return drawn

    return {
        "periods": [
            stack(_stack_shapes(config.period_kernel, config.period_channels), True)
            for _ in config.periods
        ],
        "scales": [
            stack(_stack_shapes(config.scale_kernel, config.scale_channels), False)
            for _ in range(config.scales)
        ],
    }


def period_view(audio: tf.Tensor, period: int) -> tf.Tensor:
    """(batch, samples) folded to (batch, samples / period, period, 1), zero padded to fit.

    Samples one period apart share a column, so a convolution down the first
    axis compares one pitch cycle with the next.
    """
    samples = tf.shape(audio)[1]
    padding = (-samples) % period
    padded = tf.pad(audio, [[0, 0], [0, padding]])
    return tf.reshape(padded, [tf.shape(audio)[0], (samples + padding) // period, period, 1])


def _run(stack: list, x: tf.Tensor, strides: list[int]) -> tuple[tf.Tensor, list[tf.Tensor]]:
    """Every convolution but the last is an activation the generator is matched against."""
    features = []
    for layer in stack[:-1]:
        x = tf.nn.leaky_relu(tf.nn.conv2d(x, layer["kernel"], strides, "SAME") + layer["bias"], LEAK)
        features.append(x)
    scorer = stack[-1]
    score = tf.nn.conv2d(x, scorer["kernel"], [1, 1, 1, 1], "SAME") + scorer["bias"]
    return tf.reshape(score, [tf.shape(score)[0], -1]), features


def forward(config: DiscriminatorConfig, weights: dict, audio: tf.Tensor):
    """(batch, samples) to a score per sub-discriminator and the features behind each.

    Returns (logits, features): one (batch, positions) score map and one list of
    activations for each period and each scale, in that order. The scores are
    raw, because the least-squares losses in vocoder_training.py want them raw.
    """
    logits, features = [], []
    for period, stack in zip(config.periods, weights["periods"]):
        score, activations = _run(stack, period_view(audio, period), [1, config.period_stride, 1, 1])
        logits.append(score)
        features.append(activations)

    flat = audio[:, None, :, None]
    for index, stack in enumerate(weights["scales"]):
        if index:
            flat = tf.nn.avg_pool2d(flat, [1, 4], [1, 2], "SAME")
        score, activations = _run(stack, flat, [1, 1, config.scale_stride, 1])
        logits.append(score)
        features.append(activations)
    return logits, features


WIDE = DiscriminatorConfig()
