"""Vocoder budget arithmetic.

These numbers decide whether a training run is worth paying for, so an error
here is expensive in a way an error in a plotting script is not.
"""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.vocoder import (
    ALL,
    HOP_SAMPLES,
    SMALL,
    VocoderConfig,
    history_frames,
    macs_per_sample,
    parameter_count,
    state_bytes,
    state_frames,
)

TINY = VocoderConfig(
    base_channels=8, upsample=(2,), dilations=(1,), kernel=3, edge_kernel=3,
    subbands=2, n_mels=4, pqmf_taps=8,
)


def test_parameter_count_matches_the_arithmetic_done_by_hand():
    counts = parameter_count(TINY)
    assert counts["prologue"] == 3 * 4 * 8 + 8
    assert counts["upsample"] == 2 * 2 * 4 * 8 + 4
    # One SEANet residual unit: a dilated kernel-3 conv, then a pointwise conv.
    assert counts["residual"] == (3 * 4 * 4 + 4) + (4 * 4 + 4)
    assert counts["epilogue"] == 3 * 4 * 2 + 2
    assert counts["total"] == 334


def test_every_named_config_produces_the_right_number_of_samples():
    for name, config in ALL.items():
        config.check()
        assert config.total_upsample() * config.subbands == HOP_SAMPLES, name


def test_check_rejects_an_upsample_stack_that_does_not_reach_the_hop():
    with pytest.raises(AssertionError, match="upsample"):
        VocoderConfig(upsample=(5, 4), subbands=4).check()


def test_widening_the_generator_costs_roughly_four_times_the_parameters():
    """Convolution parameters are quadratic in width, so this catches a linear slip."""
    narrow = parameter_count(VocoderConfig(base_channels=256))["total"]
    wide = parameter_count(VocoderConfig(base_channels=512))["total"]
    assert 3.5 < wide / narrow < 4.0


def test_subbands_cut_the_arithmetic():
    """The whole reason for the filterbank: fewer multiplies per output sample."""
    four = macs_per_sample(ALL["small"])
    one = macs_per_sample(ALL["single_band"])
    assert four < one, f"four subbands cost {four}, one costs {one}"


def test_state_covers_every_layer_that_needs_history():
    """Transposed and dilated convolutions carry history; pointwise ones do not.

    The filterbank's state is budgeted in state_bytes but is not part of the
    generator's state list, because training runs the filterbank separately.
    """
    config = SMALL
    per_stage = 1 + len(config.dilations)
    assert len(state_frames(config)) == 1 + len(config.upsample) * per_stage + 1


def test_filterbank_history_counts_every_frame_that_still_reaches_the_output():
    # A 63-tap synthesis filter at stride 4 is written by 16 frames, one of them current.
    generator = sum(frames * channels for frames, channels in state_frames(SMALL))
    assert state_bytes(SMALL) - generator == 15 * 4


def test_dilation_is_what_makes_the_state_large():
    tight = VocoderConfig(dilations=(1, 1, 1))
    spread = VocoderConfig(dilations=(1, 3, 9))
    assert state_bytes(spread) > 2 * state_bytes(tight)


def test_history_frames_matches_the_receptive_field_worked_by_hand():
    # Prologue 2 frames, one transposed input frame, a dilated conv's 2 frames at
    # twice the rate, and the epilogue's 2 frames at twice the rate.
    assert history_frames(TINY) == 2 + 1 + 1 + 1


def test_macs_are_counted_per_audio_sample_not_per_mel_frame():
    """A per-frame count would be 160 times larger and would look infeasible."""
    assert 10_000 < macs_per_sample(SMALL) < 100_000
