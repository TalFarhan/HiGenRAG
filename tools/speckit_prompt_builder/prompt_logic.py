"""Pure, UI-free logic for the SpecKit Prompt Builder.

This module contains everything that can be unit-tested without launching Streamlit:
defensive report loading, task validation, and per-stage prompt compilation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

# The Implement-stage rule is an immutable module constant. It is the only source of the
# rule text and is always appended to the Implement prompt regardless of user input.
ENGLISH_COMMENTS_RULE = "Write ALL internal function comments in ENGLISH ONLY"

# Name of the per-dataset report file the tool looks for.
REPORT_FILENAME = "comparison_report.md"

# Environment variable that overrides the base directory scanned for datasets.
OUTPUT_DIR_ENV_VAR = "SPECKIT_OUTPUT_DIR"

# Default base directory scanned for per-dataset reports.
DEFAULT_OUTPUT_DIR = "output_100"


class ReportStatus(str, Enum):
    """Outcome of attempting to read the comparison report."""

    OK = "ok"
    EMPTY = "empty"
    MISSING = "missing"
    ERROR = "error"


class WorkflowStage(str, Enum):
    """The three SpecKit workflow stages exposed as tabs."""

    SPECIFY = "specify"
    PLAN = "plan"
    IMPLEMENT = "implement"


@dataclass(frozen=True)
class DatasetEntry:
    """A dataset discovered under the scan root that has a report file.

    The dataset name is derived from the folder pattern
    ``{name}_output_100/{name}/comparison_report.md``.
    """

    name: str
    report_path: str


@dataclass(frozen=True)
class ReportResult:
    """Immutable result of a report-loading attempt.

    Invariant: ``content`` is non-empty (after strip) iff ``status`` is ``OK``.
    """

    status: ReportStatus
    content: str
    path: str
    message: str

    @property
    def is_ok(self) -> bool:
        # Convenience flag used by the UI to decide whether to inject context.
        return self.status is ReportStatus.OK


def resolve_output_dir(explicit_dir: str | None = None) -> str:
    """Resolve which base directory to scan for datasets.

    Precedence: explicit argument, then the environment variable, then the default.
    """
    if explicit_dir:
        return explicit_dir
    return os.environ.get(OUTPUT_DIR_ENV_VAR, DEFAULT_OUTPUT_DIR)


def report_path_for(dataset: str, base_dir: str | None = None) -> str:
    """Build the expected report path for a dataset name under the scan root."""
    resolved_base = resolve_output_dir(base_dir)
    return str(Path(resolved_base) / f"{dataset}_output_100" / dataset / REPORT_FILENAME)


def discover_datasets(base_dir: str | None = None) -> list[DatasetEntry]:
    """Scan the base directory for per-dataset reports and never raise.

    Looks for paths matching ``{base_dir}/{name}_output_100/{name}/comparison_report.md``
    and returns a list of ``DatasetEntry`` sorted by name. A missing, empty, or
    unscannable base directory yields an empty list so the UI can show a clear
    "no datasets found" state. Only datasets whose report file actually exists are
    returned (partial-availability handling).
    """
    resolved_base = resolve_output_dir(base_dir)
    base_path = Path(resolved_base)

    if not base_path.is_dir():
        # Missing or non-directory base: no datasets, but the app stays alive.
        return []

    entries: list[DatasetEntry] = []
    suffix = "_output_100"
    try:
        candidates = list(base_path.iterdir())
    except OSError:
        # Directory exists but cannot be listed (permissions, etc.).
        return []

    for child in candidates:
        # Only folders named "{dataset}_output_100" can hold a dataset report.
        if not child.is_dir() or not child.name.endswith(suffix):
            continue
        dataset = child.name[: -len(suffix)]
        if not dataset:
            continue
        report_path = child / dataset / REPORT_FILENAME
        if report_path.is_file():
            entries.append(DatasetEntry(name=dataset, report_path=str(report_path)))

    entries.sort(key=lambda entry: entry.name)
    return entries


def load_report(path: str | None) -> ReportResult:
    """Read a comparison report defensively and never raise.

    Every failure mode (missing path, file not found, empty file, permission/lock/OS
    error, decoding issues) is mapped to a ``ReportResult`` with an explanatory message
    so the UI can render precise feedback without crashing.
    """
    if not path:
        # No active dataset / no path resolved: treat as missing context.
        return ReportResult(
            status=ReportStatus.MISSING,
            content="",
            path="",
            message="No dataset selected. No report context will be injected.",
        )

    resolved = path
    report_path = Path(resolved)

    if not report_path.exists():
        # Missing file: the app must keep working and tell the user where it looked.
        return ReportResult(
            status=ReportStatus.MISSING,
            content="",
            path=resolved,
            message=f"Report file not found at '{resolved}'. No report context will be injected.",
        )

    try:
        # Use errors="replace" so non-UTF-8 bytes never raise; content is preserved best-effort.
        raw_text = report_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, PermissionError) as exc:
        # File exists but cannot be read (locked, permission denied, etc.).
        return ReportResult(
            status=ReportStatus.ERROR,
            content="",
            path=resolved,
            message=f"Could not read report at '{resolved}': {exc}",
        )

    if not raw_text.strip():
        # File exists but holds no usable content.
        return ReportResult(
            status=ReportStatus.EMPTY,
            content="",
            path=resolved,
            message=f"Report at '{resolved}' is empty. No report context will be injected.",
        )

    return ReportResult(
        status=ReportStatus.OK,
        content=raw_text,
        path=resolved,
        message=f"Loaded report from '{resolved}'.",
    )


def validate_task(task: str | None) -> bool:
    """Return True only when the task text contains non-whitespace characters."""
    return bool(task and task.strip())


def _no_context_note(report_result: ReportResult) -> str:
    # Explicit placeholder so the Specify prompt never silently embeds blank context.
    return (
        "[NO REPORT CONTEXT AVAILABLE]\n"
        f"Reason: {report_result.message}"
    )


def compile_specify_prompt(task: str, report_result: ReportResult) -> str:
    """Build the Specify-stage prompt, injecting the full report as context when available."""
    if report_result.is_ok:
        context_block = report_result.content
    else:
        context_block = _no_context_note(report_result)

    return (
        "/speckit.specify\n\n"
        f"{task.strip()}\n\n"
        "## Reference Context: comparison_report.md\n"
        "Use the following report (ablation results and evaluation metrics) as authoritative "
        "context when writing the specification.\n\n"
        "<<<BEGIN comparison_report.md>>>\n"
        f"{context_block}\n"
        "<<<END comparison_report.md>>>\n"
    )


def compile_plan_prompt(task: str) -> str:
    """Build the Plan-stage prompt from the user task. No report context is injected."""
    return (
        "/speckit.plan\n\n"
        f"{task.strip()}\n"
    )


def compile_implement_prompt(task: str) -> str:
    """Build the Implement-stage prompt and always append the enforced English-comments rule."""
    return (
        "/speckit.implement\n\n"
        f"{task.strip()}\n\n"
        "## Strict coding rule (non-negotiable)\n"
        f"{ENGLISH_COMMENTS_RULE}\n"
    )


def compile_prompt(stage: WorkflowStage, task: str, report_result: ReportResult) -> str:
    """Dispatch to the correct per-stage compiler based on the active tab."""
    if stage is WorkflowStage.SPECIFY:
        return compile_specify_prompt(task, report_result)
    if stage is WorkflowStage.PLAN:
        return compile_plan_prompt(task)
    if stage is WorkflowStage.IMPLEMENT:
        return compile_implement_prompt(task)
    raise ValueError(f"Unknown workflow stage: {stage!r}")
