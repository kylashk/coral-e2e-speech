"""Turns the compiler reports into the operator support matrix.

This is the artefact every later design decision leans on, so it records the
compiler version alongside the results. Support differs between compiler
releases and a matrix without a version stamp is not evidence.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.compiler_report import parse

REPORTS = pathlib.Path("build/probe_reports")
OUT = pathlib.Path("results/op_support.md")
VERDICT_ORDER = {"full": 0, "partial": 1, "none": 2, "unparseable": 3, "error": 4}
HEADINGS = {
    "full": "Fully mapped",
    "partial": "Partially mapped, so the tail of the model falls to CPU",
    "none": "Nothing mapped",
    "unparseable": "Compiler could not read the model, so the operation is untested",
    "error": "Compiler refused the model",
}


PROBES = pathlib.Path("build/probes")


def check_fresh() -> None:
    """Refuses to render a matrix that does not cover the probes on disk.

    A failed compile leaves the previous run's reports in place, and rendering
    them silently would present stale evidence as current.
    """
    built = {p.stem for p in PROBES.glob("*.tflite")}
    reported = {p.stem for p in REPORTS.glob("*.stdout")}
    missing = built - reported
    if missing:
        sys.exit(
            f"{len(missing)} probe(s) have no compiler report: {', '.join(sorted(missing))}\n"
            "Run tools/compile_probes.sh, and check it succeeded."
        )


def main() -> None:
    if not REPORTS.is_dir():
        sys.exit(f"{REPORTS} is missing. Run tools/compile_probes.sh first.")
    check_fresh()

    version_file = REPORTS / "_version.txt"
    version = version_file.read_text().strip() if version_file.exists() else "unknown"

    reports = [parse(p.stem, p.read_text()) for p in sorted(REPORTS.glob("*.stdout"))]
    reports.sort(key=lambda r: (VERDICT_ORDER[r.verdict], r.name))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        f.write("# Edge TPU operator support, measured\n\n")
        f.write(f"Compiler: {version}\n\n")
        counts = {v: sum(r.verdict == v for r in reports) for v in VERDICT_ORDER}
        f.write(" ".join(f"{HEADINGS[v]}: {n}." for v, n in counts.items() if n) + "\n")
        for verdict in VERDICT_ORDER:
            group = [r for r in reports if r.verdict == verdict]
            if not group:
                continue
            f.write(f"\n## {HEADINGS[verdict]}\n\n| probe | detail |\n|---|---|\n")
            for r in group:
                if r.verdict == "full":
                    detail = f"on-chip {r.on_chip}, {r.subgraphs} subgraph(s)"
                elif r.verdict in ("error", "unparseable"):
                    detail = r.error
                else:
                    detail = "; ".join(f"`{op}` {status}" for op, _, status in r.unmapped)
                f.write(f"| `{r.name}` | {detail} |\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
