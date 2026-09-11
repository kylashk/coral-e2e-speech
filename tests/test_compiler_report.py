"""Parser tests against captured Edge TPU compiler output shapes."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.compiler_report import parse

FULL = """Edge TPU Compiler version 16.0.384591198

Model compiled successfully in 14 ms.

Input model: build/probes/conv2d.tflite
Output size: 40.50KiB
On-chip memory used for caching model parameters: 32.00KiB
Off-chip memory used for streaming uncached model parameters: 0.00B
Number of Edge TPU subgraphs: 1
Total number of operations: 1

Operator                       Count      Status

CONV_2D                        1          Mapped to Edge TPU
"""

PARTIAL = """Edge TPU Compiler version 16.0.384591198

Model compiled successfully in 21 ms.

Number of Edge TPU subgraphs: 1
Off-chip memory used for streaming uncached model parameters: 0.00B

Operator                       Count      Status

CONV_2D                        2          Mapped to Edge TPU
RSQRT                          1          Operation not supported
MEAN                           1          Operation is otherwise supported, but not mapped due to some unspecified limitation
"""

FAILED = """Edge TPU Compiler version 16.0.384591198

Invalid model: build/probes/gather.tflite
Compilation failed: Model not quantized.
"""


def test_full_mapping():
    report = parse("conv2d", FULL)
    assert report.verdict == "full"
    assert report.unmapped == []
    assert report.subgraphs == 1
    assert report.on_chip == "32.00KiB"


def test_partial_mapping_lists_every_unmapped_operator():
    report = parse("layer_norm", PARTIAL)
    assert report.verdict == "partial"
    assert [row[0] for row in report.unmapped] == ["MEAN", "RSQRT"]


def test_unmapped_order_does_not_follow_the_compiler_s_own_order():
    """The compiler reorders its table between runs, which moved results/op_support.md."""
    lines = PARTIAL.splitlines()
    rsqrt = next(i for i, line in enumerate(lines) if line.startswith("RSQRT"))
    mean = next(i for i, line in enumerate(lines) if line.startswith("MEAN"))
    lines[rsqrt], lines[mean] = lines[mean], lines[rsqrt]

    assert parse("a", PARTIAL).unmapped == parse("b", "\n".join(lines)).unmapped


def test_nothing_mapped_is_distinct_from_partial():
    report = parse("batch_matmul", PARTIAL.replace("Mapped to Edge TPU", "Operation not supported"))
    assert report.verdict == "none"


def test_compilation_failure_is_an_error_not_a_verdict():
    report = parse("gather", FAILED)
    assert report.verdict == "error"
    assert "Model not quantized" in report.error


def test_missing_table_is_an_error():
    assert parse("x", "Edge TPU Compiler version 16.0\n").verdict == "error"


UNPARSEABLE = """Edge TPU Compiler version 16.0.384591198
ERROR: Didn't find op for builtin opcode 'EXP' version '2'. An older version of this builtin might be supported. Are you using an old TFLite binary with a newer model?

ERROR: Registration failed.

Invalid model: build/probes/exp.tflite
Model could not be parsed
"""


def test_version_skew_is_not_an_unsupported_operation():
    report = parse("exp", UNPARSEABLE)
    assert report.verdict == "unparseable"
    assert "version '2'" in report.error
