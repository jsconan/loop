"""Collect and render installation and storage status for user interfaces."""

from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from ..execution.sandbox import SandboxHealth
from ..utils import format_bytes, render_terminal_text
from .installation import Installation
from .maintenance import StoragePlan
from .paths import ApplicationPaths

_STATUS_WARNINGS_SHOWN = 3


def read_status(paths: ApplicationPaths, root: Path, health: SandboxHealth) -> dict:
    """Collect installation and bounded storage status without provisioning state.

    Args:
        paths (ApplicationPaths): Effective application storage.
        root (Path): Selected workspace root.
        health (SandboxHealth): Observed native installation state.

    Returns:
        dict: JSON-compatible installation, sandbox, directory, and storage measurements.
    """
    installed = Installation.discover()
    storage = {}
    for scope in ("user", "workspace"):
        size, complete, warnings = StoragePlan.report_usage(paths, root, scope=scope)
        storage[scope] = {"allocated_bytes": size, "complete": complete}
        if warnings:
            storage[scope]["warnings"] = warnings
    return {
        "version": installed.version,
        "installation": installed.state,
        "sandbox": asdict(health),
        "directories": {
            "configuration": str(paths.configuration_root),
            "data": str(paths.data_root),
            "state": str(paths.state_root),
            "workspace": str(root),
        },
        "storage": storage,
    }


def status_lines(report: dict) -> Iterator[str]:
    """Render a bounded human-readable status report with visible terminal controls.

    Args:
        report (dict): Measurements returned by :func:`read_status`.

    Yields:
        str: Plain status text for presentation by the entry point.
    """
    yield f"Loop {report['version']} ({report['installation']})"
    sandbox = report["sandbox"]
    yield f"Sandbox [{sandbox['state']}] {sandbox['detail']}"
    for name, path in report["directories"].items():
        yield f"{name.capitalize()}  {path!r}"
    for scope, usage in report["storage"].items():
        qualifier = "" if usage["complete"] else " (partial)"
        yield f"{scope.capitalize()} storage  {format_bytes(usage['allocated_bytes'])}{qualifier}"
        warnings = usage.get("warnings", ())
        for warning in warnings[:_STATUS_WARNINGS_SHOWN]:
            yield f"  {render_terminal_text(warning)}"
        if len(warnings) > _STATUS_WARNINGS_SHOWN:
            yield "  Additional storage findings are available with loop status --json."
