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

REPORTS = pathlib.Path("build/encoder_reports")
OUT = pathlib.Path("results/encoder_compilation.md")
_INPUT_SIZE = re.compile(r"Input size:\s*(\S+)")


def main() -> None:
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
