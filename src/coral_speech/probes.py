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

from coral_speech.frontend import HOP_SAMPLES, N_FFT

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


# Text-to-mel probes. The acoustic model reads phonemes, which the accelerator
# cannot look up (GATHER is unmapped), so the host sends one-hot vectors and a
# 1x1 convolution is the embedding. Durations expand tokens into frames on the
# host for the same reason. Lengths are padded to fixed maxima with a mask,
# because every shape has to be static.

MAX_TOKENS = 256
MAX_FRAMES = 1024
SYMBOLS = 80


def _separable_block(y, channels: int, dilation: int, seed: int):
    """Non-causal dilated separable residual block, SpeedySpeech-shaped."""
    h = tf.nn.depthwise_conv2d(
        tf.nn.relu(y), _const(1, 5, channels, 1, seed=seed),
        strides=[1, 1, 1, 1], padding="SAME", dilations=[dilation, dilation],
    )
    h = tf.nn.conv2d(tf.nn.relu(h), _const(1, 1, channels, channels, seed=seed + 1), strides=1, padding="SAME")
    return y + h


def _token_mask(length: int, used: int):
    mask = np.zeros((1, 1, length, 1), dtype=np.float32)
    mask[:, :, :used] = 1.0
    return tf.constant(mask)


@probe("tts_onehot_embedding", (1, 1, MAX_TOKENS, SYMBOLS))
def _(x):
    return tf.nn.conv2d(x, _const(1, 1, SYMBOLS, 256), strides=1, padding="SAME")


@probe("tts_masked_encoder", (1, 1, MAX_TOKENS, SYMBOLS))
def _(x):
    """Embedding, dilated separable blocks, and the padding masked out after each."""
    mask = _token_mask(MAX_TOKENS, 180)
    y = tf.nn.conv2d(x, _const(1, 1, SYMBOLS, 256), strides=1, padding="SAME") * mask
    for index, dilation in enumerate((1, 2, 4, 1, 2, 4)):
        y = _separable_block(y, 256, dilation, seed=10 * index) * mask
    return y


@probe("tts_duration_head", (1, 1, MAX_TOKENS, 256))
def _(x):
    y = tf.nn.relu(tf.nn.conv2d(x, _const(1, 3, 256, 256), strides=1, padding="SAME"))
    y = tf.nn.relu(tf.nn.conv2d(y, _const(1, 3, 256, 256, seed=1), strides=1, padding="SAME"))
    return tf.nn.conv2d(y, _const(1, 1, 256, 1, seed=2), strides=1, padding="SAME")


@probe("tts_decoder_separable", (1, 1, MAX_FRAMES, 256))
def _(x):
    """A whole sentence of frames in one call: 1024 frames is 10.24 seconds."""
    y = x
    for index, dilation in enumerate((1, 2, 4, 8, 1, 2, 4, 8)):
        y = _separable_block(y, 256, dilation, seed=100 + 10 * index)
    return tf.nn.conv2d(tf.nn.relu(y), _const(1, 1, 256, 64, seed=3), strides=1, padding="SAME")


@probe("tts_decoder_full", (1, 1, MAX_FRAMES, 256))
def _(x):
    """Full kernel-5 convolutions instead of separable ones, to find where size bites."""
    y = x
    for index, dilation in enumerate((1, 2, 4, 8)):
        h = tf.nn.conv2d(
            tf.nn.relu(y), _const(1, 5, 256, 256, seed=200 + index),
            strides=1, padding="SAME", dilations=[1, 1, dilation, 1],
        )
        y = y + h
    return tf.nn.conv2d(tf.nn.relu(y), _const(1, 1, 256, 64, seed=4), strides=1, padding="SAME")


# Tensor size sweep. The 256-token encoder mapped and the 1024-frame decoder
# mapped nothing, with every op "not mapped due to some unspecified limitation".
# These separate a limit on the time axis from a limit on element count: some
# pairs share an element count at different widths, others a width at different
# element counts.

def _pointwise_probe(frames: int, channels: int):
    def fn(x):
        return tf.nn.relu(tf.nn.conv2d(x, _const(1, 1, channels, channels), strides=1, padding="SAME"))

    probe(f"size_t{frames}_c{channels}", (1, 1, frames, channels))(fn)


for _frames, _channels in ((256, 256), (512, 256), (768, 256), (1024, 64), (1024, 128), (2048, 32), (4096, 16)):
    _pointwise_probe(_frames, _channels)

# 65,536 elements mapped at every width and 131,072 failed with "large
# activation tensors". 65,536 is 2**16, so these sit just either side of it.
for _frames, _channels in ((16384, 4), (16385, 4), (257, 255), (257, 256), (300, 256)):
    _pointwise_probe(_frames, _channels)

# That was not a plain element count: 257x255 fails every time while 257x256 and
# 300x256 map every time. Rather than reverse-engineer the rule, these bracket the
# shapes a chunked decoder would actually use.
for _frames, _channels in ((384, 256), (448, 256), (512, 128), (768, 128)):
    _pointwise_probe(_frames, _channels)


def _decoder_chunk_probe(frames: int, channels: int):
    def fn(x):
        y = x
        for index, dilation in enumerate((1, 2, 4, 8)):
            y = _separable_block(y, channels, dilation, seed=300 + 10 * index)
        return tf.nn.conv2d(tf.nn.relu(y), _const(1, 1, channels, 64, seed=5), strides=1, padding="SAME")

    probe(f"tts_decoder_chunk_t{frames}_c{channels}", (1, 1, frames, channels))(fn)


for _frames, _channels in ((256, 256), (320, 192), (512, 128)):
    _decoder_chunk_probe(_frames, _channels)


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


# The vocoder's real problem is phase, not magnitude: with the recording's own
# phase, audio rebuilt from these 64 mel bands sounds close to the recording,
# while exact magnitudes with estimated phase sound buzzy (results/m3_phase.md).
# A generator that stacks transposed convolutions has to make phase emerge from
# upsampling. These probes ask whether the alternatives compile: predicting a
# spectrum per frame and inverting it, as ISTFTNet and Vocos do, or filtering
# the imaging artifacts out of the existing upsamplers.

BINS = N_FFT // 2 + 1  # 257 at a 512-point transform


def _istft_head(frames: int, hop: int = HOP_SAMPLES, window: int = N_FFT):
    """Magnitude and phase per frame to audio, with a fixed inverse transform.

    The inverse STFT is a constant linear map followed by overlap-add, which is
    a transposed convolution with constant weights and stride `hop`, exactly the
    shape the PQMF filterbank already compiles to. The network's job becomes
    predicting a spectrum rather than generating samples.
    """

    def build(x):
        magnitude = tf.nn.relu(tf.nn.conv2d(x, _const(1, 1, 64, BINS), strides=1, padding="SAME"))
        cosine = tf.tanh(tf.nn.conv2d(x, _const(1, 1, 64, BINS, seed=1), strides=1, padding="SAME"))
        sine = tf.tanh(tf.nn.conv2d(x, _const(1, 1, 64, BINS, seed=2), strides=1, padding="SAME"))
        real, imaginary = magnitude * cosine, magnitude * sine
        spectrum = tf.concat([real, imaginary], axis=3)
        return tf.nn.conv2d_transpose(
            spectrum, _const(1, window, 1, 2 * BINS, seed=3),
            output_shape=(1, 1, frames * hop, 1), strides=[1, 1, hop, 1],
        )

    return build


for _frames in (16, 64, 128):
    probe(f"istft_head_{_frames}f", (1, 1, _frames, 64))(_istft_head(_frames))


@probe("istft_transform_only", (1, 1, 16, 2 * BINS))
def _(x):
    """The inverse transform alone: does a kernel-512 stride-160 transposed convolution map?"""
    return tf.nn.conv2d_transpose(
        x, _const(1, N_FFT, 1, 2 * BINS), output_shape=(1, 1, 16 * HOP_SAMPLES, 1),
        strides=[1, 1, HOP_SAMPLES, 1],
    )


@probe("istft_polar_to_rectangular", (1, 1, 64, 64))
def _(x):
    """Magnitude times cosine and sine: the elementwise product the head needs."""
    magnitude = tf.nn.relu(tf.nn.conv2d(x, _const(1, 1, 64, 128), strides=1, padding="SAME"))
    angle = tf.tanh(tf.nn.conv2d(x, _const(1, 1, 64, 128, seed=1), strides=1, padding="SAME"))
    return magnitude * angle


@probe("antialiased_upsample", (1, 1, 64, 128))
def _(x):
    """A transposed convolution followed by a fixed low-pass, as BigVGAN uses.

    Bare transposed convolutions leave imaging artifacts, which are phase noise
    by construction. The filter is constant, so it costs no parameters.
    """
    y = tf.nn.conv2d_transpose(
        x, _const(1, 10, 64, 128), output_shape=(1, 1, 320, 64), strides=[1, 1, 5, 1]
    )
    return tf.nn.depthwise_conv2d(y, _const(1, 13, 64, 1, seed=5), strides=[1, 1, 1, 1], padding="SAME")
