"""Renders the encoder compilation evidence.

This is the project's central claim in measurable form: a real streaming encoder
compiling to a single Edge TPU subgraph with no operation left on the CPU and no
weights streaming from off-chip memory.
"""

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.compiler_report import parse

ENCODERS = pathlib.Path("build/encoders")
REPORTS = pathlib.Path("build/encoder_reports")
OUT = pathlib.Path("results/encoder_compilation.md")
_INPUT_SIZE = re.compile(r"Input size:\s*(\S+)")


def check_fresh() -> None:
    """Refuses to report on a model older than the export it came from.

    A failed compile leaves the previous run's outputs in place. That happened
    once already: a freshly trained model was exported, the compile silently
    failed, and the stale binaries were deployed and measured as if they were
    the new ones. The word error rate came back identical to the previous model,
    which was the only clue.
    """
    stale = []
    for source in sorted(ENCODERS.glob("*.tflite")):
        compiled = REPORTS / f"{source.stem}_edgetpu.tflite"
        if not compiled.exists():
            stale.append(f"{source.stem}: never compiled")
        elif compiled.stat().st_mtime < source.stat().st_mtime:
            stale.append(f"{source.stem}: compiled output older than the export")
    if stale:
        sys.exit("stale compilation:\n  " + "\n  ".join(stale) +
                 "\nRun tools/compile_encoders.sh and check that it succeeded.")


def main() -> None:
    check_fresh()
    version = (REPORTS / "_version.txt")
    rows = []
    for path in sorted(REPORTS.glob("*.stdout")):
        text = path.read_text()
        report = parse(path.stem, text)
        size = _INPUT_SIZE.search(text)
        rows.append((report, size.group(1) if size else "?"))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        f.write("# Encoder compilation\n\n")
        if version.exists():
            f.write(f"Compiler: {version.read_text().strip()}\n\n")
        f.write("| model | size | ops | subgraphs | on-chip | off-chip | unmapped |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for report, size in rows:
            if report.verdict == "error":
                f.write(f"| `{report.name}` | {size} | | | | | {report.error} |\n")
                continue
            total = sum(count for _, count, _ in report.operators)
            unmapped = ", ".join(op for op, _, _ in report.unmapped) or "none"
            f.write(
                f"| `{report.name}` | {size} | {total} | {report.subgraphs} "
                f"| {report.on_chip} | {report.off_chip} | {unmapped} |\n"
            )
    print(OUT.read_text())


if __name__ == "__main__":
    main()
