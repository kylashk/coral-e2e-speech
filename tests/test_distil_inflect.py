"""Durations distilled from Inflect, moved onto our frames.

The student learns how long each token lasts from these numbers, so they have
to sum to exactly the frames our frontend computes from the same audio, and a
token Inflect gives no time must get none. The graph surgery that exposes the
durations needs onnx and onnxruntime, which only the teacher venv has.
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.data import corpus_root
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES, log_mel
from distil_inflect import TEACHER_HOP_SECONDS, expose_durations, to_our_frames


def our_frames_for(teacher_frames: int) -> int:
    """Frames our frontend computes from the 16kHz audio of this many teacher frames."""
    samples = int(np.ceil(teacher_frames * TEACHER_HOP_SECONDS * SAMPLE_RATE))
    return log_mel(np.zeros(samples, np.float32)).shape[0]


def test_durations_sum_to_our_frame_count():
    teacher = np.random.default_rng(0).integers(0, 12, 101)
    frames = our_frames_for(int(teacher.sum()))
    ours = to_our_frames(teacher, frames)
    assert ours.size == teacher.size
    assert ours.sum() == frames
    assert (ours >= 0).all()


def test_a_token_inflect_gives_no_time_gets_none():
    teacher = np.array([0, 5, 0, 7, 0, 4, 0])
    ours = to_our_frames(teacher, our_frames_for(int(teacher.sum())))
    assert (ours[teacher == 0] == 0).all()


def test_each_frame_belongs_to_the_token_holding_its_centre():
    teacher = np.array([3, 6, 2, 9, 4])
    frames = our_frames_for(int(teacher.sum()))
    boundaries = np.cumsum(to_our_frames(teacher, frames))
    ends = np.cumsum(teacher) * TEACHER_HOP_SECONDS
    centres = (np.arange(frames) * HOP_SAMPLES + WINDOW_SAMPLES / 2) / SAMPLE_RATE
    for boundary, end in zip(boundaries[:-1], ends[:-1]):
        assert (centres[:boundary] < end).all()
        assert (centres[boundary:] >= end).all()


def test_durations_that_disagree_with_the_audio_fail_loudly():
    with pytest.raises(AssertionError, match="frames"):
        to_our_frames(np.array([10, 10]), 100)


def test_the_distilled_corpus_has_its_own_root():
    assert corpus_root("distil-train") == pathlib.Path("data/distil")


def test_the_durations_inside_the_graph_become_an_output():
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Ceil", ["w"], ["w_ceil"]),
         helper.make_node("CumSum", ["w_ceil", "axis"], ["path"])],
        "durations",
        [helper.make_tensor_value_info("w", TensorProto.FLOAT, [3])],
        [helper.make_tensor_value_info("path", TensorProto.FLOAT, [3])],
        initializer=[helper.make_tensor("axis", TensorProto.INT64, [], [0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    exposed, name = expose_durations(model.SerializeToString())

    session = ort.InferenceSession(exposed, providers=["CPUExecutionProvider"])
    durations = session.run([name], {"w": np.array([0.2, 2.5, 0.0], np.float32)})[0]
    np.testing.assert_array_equal(durations, [1.0, 3.0, 0.0])
    assert onnx.load_from_string(exposed).graph.output[0].name == "path", "original outputs must keep their order"
