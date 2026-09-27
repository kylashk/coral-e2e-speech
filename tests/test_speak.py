"""The Pi's text-to-mel runtime must speak exactly as the trainer's float model does.

The runtime encodes once, regulates on the host, and streams the decoder a
chunk at a time with `lookahead` frames of delay. Each of those is a place for
the Pi to drift from what training evaluated: an off-by-one in the delay, a
dropped final chunk, or outputs read in the wrong order. Converting without
quantisation separates that from quantisation itself.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.runtime import StreamingSession
from coral_speech.speak import Speaker
from coral_speech.text_to_mel import TextToMelConfig, init_weights
from export_encoder import convert, random_representative
from export_text_to_mel import build_decoder, build_encoder
from train_text_to_mel import speak

CONFIG = TextToMelConfig(symbols=10, max_phonemes=12, channels=16, encoder_blocks=2,
                         decoder_dilations=(1, 2), lookahead=6, n_mels=8)
CHUNK = 4


def float_interpreter(concrete):
    model = tf.lite.TFLiteConverter.from_concrete_functions([concrete]).convert()
    return tf.lite.Interpreter(model_content=model)


def weights_that_last():
    """Random weights, with the duration head biased to about three frames a phoneme."""
    weights = init_weights(CONFIG, seed=4)
    weights["duration_bias"] = np.array([np.log1p(3.0)], np.float32)
    return weights


def test_the_runtime_speaks_what_the_float_model_does():
    weights = weights_that_last()
    phonemes = np.array([1, 5, 2, 7, 3])
    expected = speak(CONFIG, weights, phonemes)

    encoder, _ = build_encoder(CONFIG, weights)
    decoder, _ = build_decoder(CONFIG, weights, CHUNK)
    speaker = Speaker(float_interpreter(encoder), StreamingSession(float_interpreter(decoder)), CONFIG.lookahead)
    chunks = list(speaker.speak(phonemes))

    assert all(chunk.shape[0] <= CHUNK for chunk in chunks)
    np.testing.assert_allclose(np.concatenate(chunks), expected, atol=1e-4)


def test_speaking_twice_starts_from_silence_each_time():
    weights = weights_that_last()
    encoder, _ = build_encoder(CONFIG, weights)
    decoder, _ = build_decoder(CONFIG, weights, CHUNK)
    speaker = Speaker(float_interpreter(encoder), StreamingSession(float_interpreter(decoder)), CONFIG.lookahead)
    first = np.concatenate(list(speaker.speak(np.array([4, 4, 9]))))
    np.concatenate(list(speaker.speak(np.array([1, 2, 3, 4, 5]))))
    again = np.concatenate(list(speaker.speak(np.array([4, 4, 9]))))
    np.testing.assert_allclose(again, first, atol=1e-6)


def test_int8_decoder_states_come_back_at_the_scale_they_went_in():
    """The runtime feeds state outputs back as raw INT8, so each pair must share quantisation."""
    concrete, signature = build_decoder(CONFIG, weights_that_last(), CHUNK)
    model = convert(concrete, signature, random_representative(signature))
    session = StreamingSession(tf.lite.Interpreter(model_content=model))
    for state_in, state_out in zip(session.inputs[1:], session.outputs[1:]):
        assert state_in["quantization"] == state_out["quantization"]


def test_the_int8_models_use_only_ops_the_accelerator_maps():
    """No GATHER: the embedding is a convolution over one-hot input (ADR 0011)."""
    weights = weights_that_last()
    for concrete, signature in (build_encoder(CONFIG, weights), build_decoder(CONFIG, weights, CHUNK)):
        model = convert(concrete, signature, random_representative(signature))
        ops = {d["op_name"] for d in tf.lite.Interpreter(model_content=model)._get_ops_details()}
        assert ops <= {"CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "RELU", "CONCATENATION",
                       "STRIDED_SLICE", "QUANTIZE"}, ops
