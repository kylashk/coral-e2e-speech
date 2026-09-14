"""Single-operation models used to measure what the Edge TPU compiler accepts.

Each probe is the smallest graph that forces one operation to appear in the
flatbuffer. Compiling them one at a time turns the compiler's own report into a
support matrix, which is more trustworthy than documentation and specific to the
compiler version actually installed.

Audio shapes throughout: 1D convolution has to be expressed as 2D convolution
with a height of 1, so tensors are (batch, 1, time, channels).
"""

import numpy as np
import tensorflow as tf

SHAPE = (1, 1, 64, 32)

_REGISTRY: dict[str, tuple] = {}


def probe(name: str, shape: tuple = SHAPE):
    """Registers a function of one tensor as a named probe."""

    def register(fn):
        _REGISTRY[name] = (fn, shape)
        return fn

    return register


def all_probes() -> dict[str, tuple]:
    return dict(_REGISTRY)


def _const(*shape, seed: int = 0) -> tf.Tensor:
    rng = np.random.default_rng(seed)
    return tf.constant(rng.standard_normal(shape).astype(np.float32) * 0.1)


# Operations the convolution-only architecture is built from. These must pass.

@probe("conv2d")
def _(x):
    return tf.nn.conv2d(x, _const(1, 5, 32, 32), strides=1, padding="SAME")


@probe("conv2d_strided")
def _(x):
    return tf.nn.conv2d(x, _const(1, 5, 32, 32), strides=[1, 1, 2, 1], padding="SAME")


@probe("depthwise_conv2d")
def _(x):
    return tf.nn.depthwise_conv2d(x, _const(1, 5, 32, 1), strides=[1, 1, 1, 1], padding="SAME")


@probe("depthwise_conv2d_dilated")
def _(x):
    return tf.nn.depthwise_conv2d(
        x, _const(1, 5, 32, 1), strides=[1, 1, 1, 1], padding="SAME", dilations=[4, 4]
    )


@probe("conv2d_dilated")
def _(x):
    return tf.nn.conv2d(x, _const(1, 3, 32, 32), strides=1, padding="SAME", dilations=[1, 1, 4, 1])


@probe("pointwise_conv2d")
def _(x):
    return tf.nn.conv2d(x, _const(1, 1, 32, 64), strides=1, padding="SAME")


@probe("fully_connected")
def _(x):
    return tf.matmul(tf.reshape(x, (1, 64 * 32)), _const(64 * 32, 64))


@probe("add")
def _(x):
    return x + _const(*SHAPE)


@probe("mul")
def _(x):
    return x * _const(*SHAPE)


@probe("concat")
def _(x):
    return tf.concat([x, x], axis=-1)


@probe("relu")
def _(x):
    return tf.nn.relu(x)


@probe("relu6")
def _(x):
    return tf.nn.relu6(x)


@probe("pad_causal")
def _(x):
    return tf.pad(x, [[0, 0], [0, 0], [4, 0], [0, 0]])


@probe("strided_slice")
def _(x):
    return x[:, :, 8:, :]


@probe("reshape")
def _(x):
    return tf.reshape(x, (1, 1, 32, 64))


@probe("transpose")
def _(x):
    return tf.transpose(x, [0, 1, 3, 2])


@probe("mean_time")
def _(x):
    return tf.reduce_mean(x, axis=2, keepdims=True)


@probe("max_pool")
def _(x):
    return tf.nn.max_pool2d(x, ksize=[1, 2], strides=[1, 2], padding="SAME")


@probe("avg_pool")
def _(x):
    return tf.nn.avg_pool2d(x, ksize=[1, 2], strides=[1, 2], padding="SAME")


@probe("softmax_last_axis")
def _(x):
    return tf.nn.softmax(x, axis=-1)


@probe("logistic")
def _(x):
    return tf.sigmoid(x)


@probe("tanh")
def _(x):
    return tf.tanh(x)


# Operations that decide whether alternative architectures are reachable.

@probe("batch_matmul")
def _(x):
    y = tf.reshape(x, (1, 64, 32))
    return tf.matmul(y, y, transpose_b=True)


@probe("leaky_relu")
def _(x):
    return tf.nn.leaky_relu(x, alpha=0.1)


@probe("prelu")
def _(x):
    alpha = tf.constant(np.full((1, 1, 1, SHAPE[-1]), 0.1, dtype=np.float32))
    return tf.nn.relu(x) - alpha * tf.nn.relu(-x)


@probe("elu")
def _(x):
    return tf.nn.elu(x)


@probe("hard_swish")
def _(x):
    return x * tf.nn.relu6(x + 3.0) / 6.0


@probe("gelu")
def _(x):
    return tf.nn.gelu(x, approximate=True)


@probe("layer_norm")
def _(x):
    mean = tf.reduce_mean(x, axis=-1, keepdims=True)
    variance = tf.reduce_mean(tf.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * tf.math.rsqrt(variance + 1e-5) * _const(1, 1, 1, SHAPE[-1])


@probe("sqrt")
def _(x):
    return tf.sqrt(tf.abs(x) + 1e-3)


@probe("rsqrt")
def _(x):
    return tf.math.rsqrt(tf.abs(x) + 1e-3)


@probe("log")
def _(x):
    return tf.math.log(tf.abs(x) + 1e-3)


@probe("exp")
def _(x):
    return tf.exp(x)


@probe("div")
def _(x):
    return x / (tf.abs(_const(*SHAPE)) + 1.0)


@probe("maximum")
def _(x):
    return tf.maximum(x, _const(*SHAPE))


@probe("minimum")
def _(x):
    return tf.minimum(x, _const(*SHAPE))


@probe("clip_by_value")
def _(x):
    """Range clipping for INT8, as the M3 vocoder applies it to its residual stream."""
    return tf.clip_by_value(x, -0.5, 0.5)


@probe("sum_time")
def _(x):
    return tf.reduce_sum(x, axis=2, keepdims=True)


@probe("gather")
def _(x):
    return tf.gather(x, [0, 2, 4, 6], axis=3)


@probe("split")
def _(x):
    a, b = tf.split(x, 2, axis=-1)
    return a + b


@probe("transpose_conv")
def _(x):
    return tf.nn.conv2d_transpose(
        x, _const(1, 4, 32, 32), output_shape=(1, 1, 128, 32), strides=[1, 1, 2, 1]
    )


@probe("space_to_depth")
def _(x):
    return tf.nn.space_to_depth(tf.reshape(x, (1, 8, 8, 32)), 2)


@probe("resize_bilinear")
def _(x):
    return tf.image.resize(x, (1, 128), method="bilinear")


@probe("resize_nearest")
def _(x):
    return tf.image.resize(x, (1, 128), method="nearest")


# Composite blocks. Individual ops passing does not prove a block maps cleanly,
# because the compiler can still refuse on tensor sizes or op parameters.

@probe("block_causal_separable")
def _(x):
    y = tf.pad(x, [[0, 0], [0, 0], [8, 0], [0, 0]])
    y = tf.nn.depthwise_conv2d(
        y, _const(1, 5, 32, 1), strides=[1, 1, 1, 1], padding="VALID", dilations=[2, 2]
    )
    y = tf.nn.conv2d(y, _const(1, 1, 32, 32), strides=1, padding="SAME")
    return tf.nn.relu6(y + x)


@probe("block_stft")
def _(x):
    """STFT as a strided convolution with fixed sine and cosine kernels."""
    n = 64
    t = np.arange(n)[:, None] * np.arange(n // 2)[None, :] * 2 * np.pi / n
    kernel = np.concatenate([np.cos(t), np.sin(t)], axis=1).astype(np.float32)
    y = tf.reshape(x, (1, 1, 64 * 32, 1))
    return tf.nn.conv2d(
        y, tf.constant(kernel.reshape(1, n, 1, n)), strides=[1, 1, 16, 1], padding="VALID"
    )


@probe("block_mel_magnitude")
def _(x):
    """Power spectrum and mel projection, the part of a frontend before the log."""
    real, imag = tf.split(x, 2, axis=-1)
    power = real * real + imag * imag
    return tf.nn.conv2d(power, _const(1, 1, 16, 40), strides=1, padding="SAME")


# Follow-up probes added after compiler 16.0 mapped BATCH_MATMUL, which ADR 0001
# had assumed impossible. The original probe multiplied one tensor by itself, so
# it did not prove that attention over two distinct activations works.

def _project(x, seed: int, time: int = 64, channels: int = 32):
    y = tf.nn.conv2d(x, _const(1, 1, channels, channels, seed=seed), strides=1, padding="SAME")
    return tf.reshape(y, (1, time, channels))


@probe("attention_scores")
def _(x):
    return tf.matmul(_project(x, 1), _project(x, 2), transpose_b=True)


@probe("attention_scores_large")
def _(x):
    q = tf.reshape(_project(x, 1), (1, 128, 16))
    k = tf.reshape(_project(x, 2), (1, 128, 16))
    return tf.matmul(q, k, transpose_b=True)


@probe("softmax_time_axis")
def _(x):
    return tf.nn.softmax(x, axis=2)


@probe("block_attention")
def _(x):
    """Single-head self-attention with a causal mask, the whole disputed block."""
    scores = tf.matmul(_project(x, 1), _project(x, 2), transpose_b=True)
    mask = np.triu(np.full((1, 64, 64), -128.0, dtype=np.float32), k=1)
    weights = tf.nn.softmax(scores + tf.constant(mask), axis=-1)
    return tf.matmul(weights, _project(x, 3))


# The transcendental probes added tf.abs for numerical safety, and ABS turned out
# to be the operation that failed. These drop it by shifting the input positive.

@probe("sqrt_bare")
def _(x):
    return tf.sqrt(x + 2.0)


@probe("rsqrt_bare")
def _(x):
    return tf.math.rsqrt(x + 2.0)


@probe("log_bare")
def _(x):
    return tf.math.log(x + 2.0)


# Subsampling probes. The encoder halves the frame rate three times, so strided
# depthwise convolution sits on the critical path and was missing above.

# depthwise_conv2d rejects unequal row and column strides, so the encoder strides
# both dimensions. Height is 1, so this is the same operation. The probes match.

@probe("depthwise_conv2d_strided")
def _(x):
    return tf.nn.depthwise_conv2d(x, _const(1, 5, 32, 1), strides=[1, 2, 2, 1], padding="SAME")


@probe("depthwise_conv2d_strided_valid")
def _(x):
    y = tf.pad(x, [[0, 0], [0, 0], [4, 0], [0, 0]])
    return tf.nn.depthwise_conv2d(y, _const(1, 5, 32, 1), strides=[1, 2, 2, 1], padding="VALID")


@probe("block_subsample")
def _(x):
    """Causal separable subsampling block, the encoder's prologue."""
    y = tf.pad(x, [[0, 0], [0, 0], [4, 0], [0, 0]])
    y = tf.nn.depthwise_conv2d(y, _const(1, 5, 32, 1), strides=[1, 2, 2, 1], padding="VALID")
    y = tf.nn.conv2d(y, _const(1, 1, 32, 64), strides=1, padding="SAME")
    return tf.nn.relu6(y)


# M3 vocoder probes. The transpose_conv probe above is 32 channels producing 128
# samples, which proves the operation exists and nothing about a generator. A
# vocoder upsamples 160x from mel frames to samples, so its tensors grow along
# the time axis at every stage and that is exactly what the compiler may refuse.
#
# Geometry: 16 mel frames at a 10ms hop, four subbands at 4kHz, so each subband
# is upsampled 40x as 5 then 4 then 2, and PQMF synthesis recombines them into
# 2560 samples of 16kHz audio. LEAKY_RELU is unsupported, so every activation
# here is ReLU and no published generator can be converted rather than trained.

MEL_CHUNK = (1, 1, 16, 64)


def _residual_relu(y, channels: int, seed: int):
    """SEANet residual units: dilated kernel-7 then pointwise, ReLU for ELU."""
    for index, dilation in enumerate((1, 3, 9)):
        h = tf.nn.conv2d(
            tf.nn.relu(y), _const(1, 7, channels, channels, seed=seed + index),
            strides=1, padding="SAME", dilations=[1, 1, dilation, 1],
        )
        h = tf.nn.conv2d(
            tf.nn.relu(h), _const(1, 1, channels, channels, seed=seed + 50 + index),
            strides=1, padding="SAME",
        )
        y = y + h
    return y


def _generator(x, base: int):
    """Mel frames to four subband signals, at `base` channels in the first stage."""
    y = tf.nn.conv2d(x, _const(1, 7, 64, base, seed=1), strides=1, padding="SAME")
    for step, (stride, width) in enumerate(((5, base // 2), (4, base // 4), (2, base // 8))):
        time = MEL_CHUNK[2] * (5, 20, 40)[step]
        y = tf.nn.conv2d_transpose(
            tf.nn.relu(y), _const(1, stride * 2, width, y.shape[-1], seed=10 + step),
            output_shape=(1, 1, time, width), strides=[1, 1, stride, 1],
        )
        y = _residual_relu(y, width, seed=100 * (step + 1))
    return tf.tanh(
        tf.nn.conv2d(tf.nn.relu(y), _const(1, 7, base // 8, 4, seed=9), strides=1, padding="SAME")
    )


def _pqmf(subbands):
    """Fixed synthesis filterbank: four 4kHz subbands into one 16kHz signal."""
    time = subbands.shape[2] * 4
    return tf.nn.conv2d_transpose(
        subbands, _const(1, 64, 1, 4, seed=7),
        output_shape=(1, 1, time, 1), strides=[1, 1, 4, 1],
    )


@probe("transpose_conv_wide", MEL_CHUNK)
def _(x):
    """One realistic upsampling stage, 256 channels rather than 32."""
    y = tf.nn.conv2d(x, _const(1, 7, 64, 256), strides=1, padding="SAME")
    return tf.nn.conv2d_transpose(
        y, _const(1, 10, 128, 256), output_shape=(1, 1, 80, 128), strides=[1, 1, 5, 1]
    )


@probe("block_residual_relu", (1, 1, 80, 128))
def _(x):
    return _residual_relu(x, 128, seed=0)


@probe("block_pqmf_synthesis", (1, 1, 640, 4))
def _(x):
    return _pqmf(x)


@probe("block_vocoder_generator", MEL_CHUNK)
def _(x):
    return _generator(x, 256)


@probe("block_vocoder_generator_wide", MEL_CHUNK)
def _(x):
    """Four times the parameters, to find where the accelerator stops accepting it."""
    return _generator(x, 512)


@probe("block_vocoder_full", MEL_CHUNK)
def _(x):
    """Mel frames to 2560 samples of audio, the whole thing in one graph."""
    return _pqmf(_generator(x, 256))
