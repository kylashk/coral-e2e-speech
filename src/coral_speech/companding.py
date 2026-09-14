"""μ-law companding for the vocoder's 8-bit output.

The Edge TPU's output tensor has 256 levels at one scale. Spent linearly across
tanh's [-1, 1], a quiet passage gets a handful of them, and quantising only the
float model's output measured as damaging as the whole INT8 model. μ-law spends
them roughly logarithmically, as 8-bit telephony does (G.711 uses μ = 255).

The network's tanh output is read as companded subbands. Expansion needs log and
abs, which the compiler does not map, so it runs on the host in float before PQMF
synthesis. During training it runs inside the loss, so the model learns to emit
companded values.
"""

import numpy as np
import tensorflow as tf


def compress(signal: np.ndarray, mu: int) -> np.ndarray:
    return np.sign(signal) * np.log1p(mu * np.abs(signal)) / np.log1p(mu)


def expand(companded: np.ndarray, mu: int) -> np.ndarray:
    return np.sign(companded) * np.expm1(np.abs(companded) * np.log1p(mu)) / mu


def expand_tf(companded: tf.Tensor, mu: int) -> tf.Tensor:
    return tf.sign(companded) * tf.math.expm1(tf.abs(companded) * float(np.log1p(mu))) / mu
