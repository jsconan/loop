"""Parse and dispatch explicit host CLI commands without starting a conversation."""

import argparse
import json
import logging
import sqlite3
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from typing import get_args

from rich.console import Console
from rich.text import Text

from .. import constants
from ..application.installation import Installation
from ..application.maintenance import StoragePlan, application_lease
from ..application.paths import ApplicationPaths
from ..application.scratch_recovery import ScratchRecovery
from ..application.status import read_status, status_lines
from ..benchmark import REPEAT_COUNTS, BenchmarkFormat
from ..configuration import ConfigurationManager
from ..errors import Problem, ProblemException, log_problem
from ..execution.sandbox import SandboxCommands
from ..interaction import ConsoleInteraction, Interaction
from ..permissions import PermissionManager, PermissionNamespaceError
from ..utils import ShutdownRequested, render_terminal_text
from ..workspace import Workspace, WorkspaceRepository
from .benchmark import run_benchmark
from .diagnostics import diagnose

_LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    """Define the session-free host CLI commands and their scope switches."""
    parser_type = partial(argparse.ArgumentParser, allow_abbrev=False)
    parser = parser_type(prog=constants.APP_NAME, description="Run or manage Loop.")
    parser.add_argument("--version", action="version", version=Installation.discover().version)
    commands = parser.add_subparsers(dest="action", required=True, parser_class=parser_type)
    status = commands.add_parser("status", help="Report installation and storage usage.")
    status.add_argument("--json", action="store_true", help="Emit machine-readable status.")
    doctor = commands.add_parser("doctor", help="Diagnose configuration, permissions and backend.")
    doctor.add_argument("--offline", action="store_true", help="Skip the backend network probe.")
    doctor.add_argument("--fix", action="store_true", help="Offer reviewed native repairs.")
    benchmark = commands.add_parser("benchmark", help="Assess the selected model through Loop.")
    benchmark.add_argument("--model", help="Use this model for the benchmark only.")
    benchmark.add_argument(
        "--output",
        type=Path,
        help="Set a report directory or filename (.md, .markdown, .json). "
        "Defaults to the current directory.",
    )
    benchmark.add_argument(
        "--format",
        choices=get_args(BenchmarkFormat),
        help="Choose the export format. Defaults to Markdown or follows the filename.",
    )
    benchmark.add_argument(
        "--repeats",
        type=int,
        choices=REPEAT_COUNTS,
        metavar="N",
        help="Run each case N times (1 to 10, default 3).",
    )
    benchmark.add_argument(
        "--no-export",
        action="store_true",
        help="Show the score without saving.",
    )
    benchmark.add_argument("--details", action="store_true", help="Show individual trial results.")
    install = commands.add_parser("install", help="Initialize settings and install native setup.")
    install.add_argument("--skip-sandbox", action="store_true", help="Initialize settings only.")
    clean = commands.add_parser("clean", help="Remove Loop state at the selected scope.")
    reset = commands.add_parser("reset", help="Restore defaults, optionally purging saved data.")
    uninstall = commands.add_parser(
        "uninstall",
        help="Remove Loop-managed setup and show how to finish package removal.",
    )
    recovery = commands.add_parser("recover", help="Review and copy legacy macOS scratch.")
    recovery.add_argument("--session", help="Select an exact saved session ID.")
    for command in (clean, reset, recovery):
        command.add_argument("--scope", choices=("workspace", "user"), default="workspace")
    for command in (reset, uninstall):
        command.add_argument(
            "--purge",
            action="store_true",
            help="Also delete saved application data.",
        )
    for command in (clean, uninstall):
        command.add_argument(
            "--keep-sandbox",
            action="store_true",
            help="Keep native setup installed.",
        )
    for command in (clean, reset, uninstall, recovery):
        command.add_argument("--dry-run", action="store_true", help="Preview the selected changes.")
    for command in (clean, reset, uninstall):
        command.add_argument(
            "--yes",
            action="store_true",
            help="Confirm the selected local changes.",
        )
    return parser


def run_maintenance(
    arguments: Sequence[str],
    load_dotenv_routing: Callable[[], frozenset[str]],
    *,
    selection: tuple[ApplicationPaths, Path] | None = None,
) -> int:
    """Dispatch an explicit maintenance command without creating a conversation.

    Args:
        arguments (Sequence[str]): Arguments after the executable name.
        load_dotenv_routing (Callable[[], frozenset[str]]): Load dotenv and identify workspace
            routing variables for diagnostic provenance.
        selection (tuple[ApplicationPaths, Path] | None): The profile and workspace from a
            closed interactive runtime. If omitted, discover both from the host invocation.

    Returns:
        int: Zero after successful Loop-managed work or a preview, one for incomplete work, two
            for declined review, or 130 after interrupted input or execution.

    Raises:
        SystemExit: Help, version, invalid syntax, or failed policy provisioning.
    """
    if arguments and arguments[0] == "--initialize-policy":
        _provision_policy(arguments[1:])
        return 0
    command = _parser().parse_args(arguments)
    try:
        paths, root = (
            (ApplicationPaths.discover(), Workspace.discover(Path.cwd()).root)
            if selection is None
            else selection
        )
        exclusive = (
            command.action in {"clean", "reset", "install", "uninstall", "recover"}
            and not getattr(command, "dry_run", False)
            or command.action == "doctor"
            and command.fix
        )
        with ExitStack() as lease:
            try:
                lease.enter_context(application_lease(exclusive=exclusive))
            except BlockingIOError:
                print(
                    "Close other Loop sessions and maintenance commands, then retry.",
                    file=sys.stderr,
                )
                return 1
            if command.action == "recover":
                return _recover_scratch(command, paths, root)
            if command.action == "benchmark":
                return run_benchmark(
                    paths,
                    root,
                    model=command.model,
                    output=command.output,
                    repeats=command.repeats,
                    export=not command.no_export,
                    details=command.details,
                    format=command.format,
                    dotenv_routing=load_dotenv_routing(),
                )
            sandbox = SandboxCommands(main_app=True)
            if command.action == "status":
                report = read_status(paths, root, sandbox.health())
                print(json.dumps(report) if command.json else "\n".join(status_lines(report)))
                return 0
            if command.action == "doctor":
                return diagnose(
                    paths,
                    root,
                    sandbox,
                    load_dotenv_routing(),
                    offline=command.offline,
                    review=_review_interaction if command.fix else None,
                )
            if command.action == "install":
                return _install(command, paths, sandbox)
            return _remove(command, paths, root, sandbox)
    except EOFError, KeyboardInterrupt, ShutdownRequested:
        if command.action == "benchmark":
            print("Model assessment interrupted.", file=sys.stderr)
            return 130
        print("Maintenance interrupted. Review the current state before retrying.", file=sys.stderr)
        return 130
    except ProblemException as error:
        log_problem(_LOGGER, error.problem, error)
        print(render_terminal_text(error.problem.detail), file=sys.stderr)
    except (
        OSError,
        PermissionNamespaceError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
    ) as error:
        _report_failure(
            command.action,
            error,
            (
                "The model assessment could not complete."
                if command.action == "benchmark"
                else "Review the storage and installation state, then retry."
            ),
        )
    return 1


def _provision_policy(arguments: Sequence[str]) -> None:
    """Dispatch the direct headless policy-provisioning command."""
    if len(arguments) != 2:
        raise SystemExit(
            f"Usage: {constants.APP_NAME} --initialize-policy <workspace|user> <identity>",
        )
    try:
        with application_lease():
            _initialize_policy_namespace(*arguments)
    except (PermissionNamespaceError, ValueError, OSError) as error:
        raise SystemExit(f"Policy initialization failed: {error}") from error


def _initialize_policy_namespace(scope: str, identity: str) -> None:
    """Provision one durable policy namespace from an explicit host CLI invocation."""
    paths = ApplicationPaths.discover()
    repository = WorkspaceRepository(paths.workspace_catalog)
    workspace = repository.initialize(Workspace.discover(Path.cwd()))
    if workspace.id is None:
        raise ValueError("Workspace identity is unavailable.")
    workspace_paths = paths.for_workspace(workspace.id, workspace.root)
    manager = PermissionManager(
        workspace.root,
        configuration_path=workspace_paths.permissions,
        user_configuration_path=paths.user_permissions,
        protected_host_roots=(paths.configuration_root, paths.data_root, paths.state_root),
        workspace_id=workspace.id,
        namespace_catalog_path=paths.workspace_catalog,
        user_namespace_identity=str(paths.data_root),
    )
    try:
        manager.initialize_policy_namespace(scope, identity, authorized=True)
    finally:
        manager.close()


def _report_failure(operation: str, error: Exception, detail: str) -> None:
    """Report a maintenance failure once with its operational context."""
    problem = Problem(
        code="application.maintenance_incomplete",
        title="Loop maintenance could not complete",
        detail=detail,
        severity="error",
        operation=operation,
    )
    log_problem(_LOGGER, problem, error)
    print(render_terminal_text(f"{problem.detail} {error}"), file=sys.stderr)


def _install(command: argparse.Namespace, paths: ApplicationPaths, sandbox: SandboxCommands) -> int:
    """Provision user settings after any required native setup succeeds."""
    configuration = ConfigurationManager(paths.user_configuration)
    configuration.verify_user_file()
    if not command.skip_sandbox:
        health = sandbox.health()
        print(health.detail)
        if health.repair is not None:
            interaction = _review_interaction()
            if interaction is None:
                print("Run loop install or loop doctor --fix in a real terminal to complete setup.")
                return 1
            if not sandbox.manage(health.repair, interaction):
                return 2
        elif health.state != "ready":
            return 1
    path = configuration.initialize()
    print(f"Loop settings  {str(path)!r}")
    return 0


def _remove(
    command: argparse.Namespace,
    paths: ApplicationPaths,
    root: Path,
    sandbox: SandboxCommands,
) -> int:
    """Preview and apply offline removals, retiring native admission before deleting data."""
    uninstall = command.action == "uninstall"
    scope = "user" if uninstall else command.scope
    purge = command.action == "clean" or command.purge
    plan = (
        StoragePlan.build(paths, root, scope=scope, purge=purge) if not uninstall or purge else None
    )
    native = (
        sandbox.health()
        if scope == "user" and command.action != "reset" and not command.keep_sandbox
        else None
    )
    print(f"Loop {command.action} ({scope})")
    if native is not None:
        print(f"Native sandbox [{native.state}] {native.detail}")
    if plan is not None:
        for entry in plan.entries:
            suffix = " if empty" if entry.empty_only else ""
            print(f"  Remove {str(entry.path)!r}{suffix}")
        if plan.workspace_ids:
            print(f"  Remove {len(plan.workspace_ids)} workspace registration(s)")
        for entry, _prune in plan.shared_databases:
            print(f"  Remove selected workspace records from {str(entry.path)!r}")
        if plan.policy_registrations:
            print("  Clear the selected permission registrations")
    if uninstall:
        print("  The original installer handles package removal.")
    sys.stdout.flush()
    if command.dry_run:
        return 0
    if not command.yes:
        interaction = _review_interaction()
        if (
            interaction is None
            or interaction.confirm("Apply these changes?", default=False) is not True
        ):
            print(
                "Maintenance cancelled. "
                "Use --dry-run to preview or --yes to confirm local changes.",
            )
            return 2
    if native is not None and native.removable:
        interaction = _review_interaction()
        if interaction is None:
            print("Native removal requires a real terminal. Retry there or use --keep-sandbox.")
            return 1
        print("Preparing native sandbox removal.", flush=True)
        if not sandbox.manage("uninstall", interaction):
            return 2
    elif native is not None and native.state == "unavailable":
        print("Native removal is unavailable. Review the finding or use --keep-sandbox.")
        return 1
    if plan is not None:
        with _activity("Removing Loop storage.") as progress:
            plan.remove(progress)
    if uninstall:
        print(
            "Loop-managed uninstall steps completed. "
            "Remove the package with its original installer.",
        )
    else:
        print("Loop maintenance completed.")
    return 0


def _recover_scratch(command: argparse.Namespace, paths: ApplicationPaths, root: Path) -> int:
    """Show the exact candidate paths and require direct approval before copying."""
    candidates = tuple(
        ScratchRecovery.discover(paths, root, scope=command.scope, session_id=command.session),
    )
    if not candidates:
        print("No eligible legacy macOS scratch bindings in this scope.")
        return 0
    print(
        "The original volume was never recorded. Confirm these are the files you want to recover.",
    )
    for item in candidates:
        print(f"  Session {item.session_id!r} in {str(item.workspace)!r}")
        print(f"    Copy {str(item.source)!r}")
    print(
        "Loop will use a new private copy and retain the original for future reviewed cleanup.",
        flush=True,
    )
    if command.dry_run:
        return 0
    interaction = _review_interaction()
    if (
        interaction is None
        or interaction.confirm("Copy these working files?", default=False) is not True
    ):
        print("Scratch recovery cancelled. Approve the reviewed sources in a real terminal.")
        return 2
    recovered = 0
    with _activity("Copying reviewed working files.") as progress:
        for index, item in enumerate(candidates, 1):
            progress(f"Copying working files {index}/{len(candidates)} for {item.session_id!r}")
            try:
                item.apply()
            except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                _report_failure(
                    command.action,
                    error,
                    f"Could not recover session {item.session_id!r}. "
                    "Original storage was retained.",
                )
            else:
                recovered += 1
    print(f"Recovered working files for {recovered} of {len(candidates)} session(s).")
    return int(recovered != len(candidates))


@contextmanager
def _activity(message: str) -> Generator[Callable[[str], None]]:
    """Announce an approved operation and report its active step on any output stream."""
    print(message, flush=True)
    if _terminal():
        with Console().status(Text(message)) as status:
            yield lambda step: status.update(Text(step))
    else:
        yield lambda step: print(step, file=sys.stderr, flush=True)


def _terminal() -> bool:
    """Require a direct terminal for interactive confirmation."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _review_interaction() -> Interaction | None:
    """Prepare a fresh host review only when standard streams are attached to a terminal."""
    return ConsoleInteraction() if _terminal() else None
