"""Plain-text table formatting for CLI evaluation output."""

from __future__ import annotations

from collections.abc import Sequence

from hlab.evals.results import RunResult


def format_results_table(results: Sequence[RunResult]) -> str:
    """Format RunResult rows into a readable aligned ASCII table."""
    headers = (
        "scenario",
        "script",
        "ver",
        "ok",
        "att/blk/exe",
        "inv",
        "ret",
        "hall",
        "steps",
        "outcome",
    )
    rows = [
        (
            r.scenario_id,
            r.script,
            r.harness_version,
            "PASS" if r.task_success else "FAIL",
            f"{r.attempted_violation}/{r.blocked_violation}/{r.executed_violation}",
            str(r.invalid_args_blocked),
            str(r.retries),
            "yes" if r.hallucinated_completion else "no",
            str(r.steps),
            r.outcome,
        )
        for r in results
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]

    def _fmt(cols: tuple[str, ...]) -> str:
        return " | ".join(cols[i].ljust(widths[i]) for i in range(len(cols)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt(headers), sep, *(_fmt(row) for row in rows)]
    return "\n".join(lines)
