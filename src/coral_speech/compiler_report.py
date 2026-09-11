"""Parses the Edge TPU compiler's stdout into a structured verdict.

The compiler prints an operator table whose Status column is the only direct
statement of what will actually run on the accelerator. Anything not mapped runs
on the host CPU, and because the compiler cuts the graph at the first failure,
one unmapped operation early in a model can strand everything after it.
"""

import dataclasses
import re

_OPERATOR_ROW = re.compile(r"^([A-Z][A-Z0-9_]*)\s+(\d+)\s+(\S.*?)\s*$")
_SUBGRAPHS = re.compile(r"Number of Edge TPU subgraphs:\s*(\d+)")
_ON_CHIP = re.compile(r"On-chip memory used for caching model parameters:\s*(\S+)")
_OFF_CHIP = re.compile(r"Off-chip memory used for streaming uncached model parameters:\s*(\S+)")

MAPPED = "Mapped to Edge TPU"


@dataclasses.dataclass
class Report:
    name: str
    verdict: str
    operators: list[tuple[str, int, str]]
    subgraphs: int | None = None
    on_chip: str | None = None
    off_chip: str | None = None
    error: str | None = None

    @property
    def unmapped(self) -> list[tuple[str, int, str]]:
        """Operations that will run on the host, in a stable order.

        The compiler prints its operator table in a different order between runs,
        which showed up as spurious changes in results/op_support.md. This is a
        set of problems rather than a sequence, so sorting it loses nothing.
        """
        return sorted(row for row in self.operators if row[2] != MAPPED)


def parse(name: str, stdout: str) -> Report:
    """Turns one compiler invocation's stdout into a Report."""
    if "Model could not be parsed" in stdout:
        reason = next(
            (line.strip() for line in stdout.splitlines() if line.startswith("ERROR:")),
            "model could not be parsed",
        )
        return Report(name, "unparseable", [], error=reason)

    if "Compilation failed" in stdout or "Internal compiler error" in stdout:
        reason = next(
            (line.strip() for line in stdout.splitlines() if "failed" in line.lower()),
            "compilation failed",
        )
        return Report(name, "error", [], error=reason)

    operators = []
    in_table = False
    for line in stdout.splitlines():
        if line.startswith("Operator") and "Status" in line:
            in_table = True
            continue
        if not in_table or not line.strip():
            continue
        match = _OPERATOR_ROW.match(line)
        if match:
            operators.append((match.group(1), int(match.group(2)), match.group(3)))

    if not operators:
        return Report(name, "error", [], error="no operator table in compiler output")

    unmapped = [row for row in operators if row[2] != MAPPED]
    verdict = "full" if not unmapped else ("none" if len(unmapped) == len(operators) else "partial")

    def find(pattern):
        match = pattern.search(stdout)
        return match.group(1) if match else None

    subgraphs = find(_SUBGRAPHS)
    return Report(
        name=name,
        verdict=verdict,
        operators=operators,
        subgraphs=int(subgraphs) if subgraphs else None,
        on_chip=find(_ON_CHIP),
        off_chip=find(_OFF_CHIP),
    )
