"""Candidate encoder configurations, named so results can refer to them.

Kernels are 5 throughout. Larger kernels buy receptive field cheaply in
parameters but expensively in streaming state, because every sub-block holds
(kernel - 1) * dilation frames of history and that state crosses USB twice per
call. An earlier draft used kernels of 13 to 23 and reached 15.8 seconds of left
context for 192KiB of state per call, which is four times the traffic for
context an ASR encoder has no use for.
"""

from coral_speech.encoder import Block, EncoderConfig

# Sized for one accelerator, leaving headroom under the 8MB on-chip limit.
SINGLE_TPU = EncoderConfig(
    blocks=(
        Block(256, 5, stride=2),
        Block(256, 5, repeats=5),
        Block(320, 5, repeats=5),
        Block(320, 5, stride=2),
        Block(384, 5, repeats=5),
        Block(384, 5, stride=2),
        Block(384, 5, repeats=5),
    )
)

# Sized for two accelerators pipelined with --num_segments=2, which roughly
# doubles the resident weight budget at the cost of one extra USB hop.
DUAL_TPU = EncoderConfig(
    blocks=(
        Block(256, 5, stride=2),
        Block(384, 5, repeats=5),
        Block(512, 5, repeats=5),
        Block(512, 5, stride=2),
        Block(640, 5, repeats=5),
        Block(640, 5, stride=2),
        Block(640, 5, repeats=5),
    )
)

ALL = {"single_tpu": SINGLE_TPU, "dual_tpu": DUAL_TPU}
