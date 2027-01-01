"""Run checkout tests with a private environment and strictly qualify native smoke cases."""

import os
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]
_DARWIN_TEMP_ROOT = Path("/private/var/folders")
_DARWIN_SHORT_TEMP_ROOT = Path("/private/tmp")
_HOST_FIXTURE_GUIDANCE = (
    "In Loop, continue a pending host approval on the same job. Outside Loop, run from a "
    "terminal with the required host access."
)
_RUNNER_INPUTS = (
    "PATH",
    "COVERAGE_CORE",
    "LOOP_TEST_SCRATCH_ROOT",
    "LOOP_NATIVE_MACOS_TEST",
    "LOOP_NATIVE_LINUX_TEST",
    "LOOP_NATIVE_LAUNCHER_STAT",
    "LOOP_NATIVE_HOST_TEST",
    "LOOP_NATIVE_MACOS_BASH",
    "LOOP_NATIVE_FULL_PROJECT_TEST",
    "LOOP_NATIVE_BWRAP",
    "LOOP_NATIVE_CAPACITY_TEST",
    "LOOP_NATIVE_LONG_COMMAND_TEST",
    "LOOP_NATIVE_MANAGED_POLICY_TEST",
    "LOOP_NATIVE_MANAGEMENT_TEST",
    "LOOP_NATIVE_MANAGEMENT_WHEEL",
    "LOOP_NATIVE_INNER_ADVERSARIAL_TEST",
    "LOOP_NATIVE_WATCHDOG_TEST",
    "LOOP_NATIVE_RUNTIME_FIXTURE",
    "LOOP_NATIVE_SOCKET_ALIAS_DIRECTORY",
    "LOOP_NATIVE_ALTERNATIVE_CANARY",
    "LOOP_NATIVE_SYSTEM_ALIAS_FIXTURE",
    "LOOP_NATIVE_INGRESS_INTERFACE",
    "LOOP_NATIVE_EGRESS_FIXTURE_ORIGIN",
    "LOOP_NATIVE_EGRESS_HTTPS_FIXTURE_ORIGIN",
    "LOOP_NATIVE_EGRESS_MIXED_DNS_ORIGIN",
    "LOOP_NATIVE_EGRESS_PRIVATE_DNS_ORIGIN",
    "LOOP_NATIVE_EGRESS_PRIVATE_IP",
    "LOOP_NATIVE_EGRESS_REBIND_DNS_ORIGIN",
    "LOOP_NATIVE_EGRESS_REBIND_TEST",
    "LOOP_NATIVE_EGRESS_SUPERVISOR_TEST",
    "LOOP_NATIVE_EGRESS_SUSPEND_TEST",
    "LOOP_NATIVE_EGRESS_UV",
    "LOOP_MACOS_EGRESS_DNS_GATEWAY",
    "LOOP_MACOS_EGRESS_FIXTURE_GATEWAY",
)
_APPLICATION = "tests/integration/execution/test_application_storage.py"
_WRITE_SCOPES = "tests/integration/execution/test_write_scopes.py"
_INSTALLED = "tests/integration/linux/test_installed_execution.py"
_COMMON_NATIVE = (
    (
        f"{_APPLICATION}::"
        "test_native_enrolled_workspace_runs_ordinary_commands_without_unneeded_approval"
    ),
    f"{_APPLICATION}::test_native_user_command_output_stays_on_the_direct_user_surface",
    f"{_APPLICATION}::test_native_session_scratch_is_writable_but_control_state_is_not",
    f"{_WRITE_SCOPES}::test_native_allowed_commands_read_and_use_scratch_without_approval",
    f"{_WRITE_SCOPES}::test_native_exact_write_file_remembers_only_the_approved_command",
    f"{_WRITE_SCOPES}::test_native_default_process_ask_can_deny_without_effects",
    f"{_WRITE_SCOPES}::test_native_runtime_baseline_deny_refuses_before_command_effects",
)
_NATIVE_CASES = {
    "darwin": (
        (
            "tests/integration/macos/test_system.py::"
            "test_public_session_runs_pytest_from_private_unusual_scratch[False]"
        ),
        (
            "tests/integration/macos/test_command_jobs.py::"
            "test_native_command_default_wait_continues_same_process"
        ),
        "tests/integration/macos/test_sandbox.py::test_shebang_through_tmp_alias_preserves_read_scope",
    ),
    "linux": (
        f"{_INSTALLED}::test_installed_receiver_matches_checkout",
        f"{_INSTALLED}::test_installed_receiver_runs_the_selected_python",
        f"{_INSTALLED}::test_public_make_runs_unrelated_system_tools_in_one_call",
        f"{_INSTALLED}::test_public_runtime_directory_is_private_and_retired_with_the_attempt",
        f"{_INSTALLED}::test_native_private_temporary_hardlink_peers_remain_read_only",
        f"{_INSTALLED}::test_public_command_default_wait_continues_same_process",
    ),
}


def temporary_test_directory(
    prefix: str,
    *,
    prefer_runtime: bool = True,
    use_sandbox_runtime: bool = False,
) -> tempfile.TemporaryDirectory[str]:
    """Allocate disposable test scratch with an optional private Linux runtime parent.

    Args:
        prefix (str): Prefix for the fresh directory name.
        prefer_runtime (bool): Try the private runtime directory when no temporary path is set.
        use_sandbox_runtime (bool): Prefer a qualified runtime directory over Loop's default
            durable temporary directory for disposable unit tests.

    Returns:
        tempfile.TemporaryDirectory[str]: An owned directory that the caller cleans up.
    """
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if (
        prefer_runtime
        and sys.platform == "linux"
        and runtime
        and (
            use_sandbox_runtime
            or not any(os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP"))
        )
    ):
        parent = Path(runtime)
        try:
            details = parent.stat()
            if (
                parent.is_absolute()
                and parent.resolve(strict=True) == parent
                and stat.S_ISDIR(details.st_mode)
                and stat.S_IMODE(details.st_mode) == 0o700
                and details.st_uid == os.getuid()
                and not (os.statvfs(parent).f_flag & os.ST_NOEXEC)
            ):
                return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
        except OSError:
            pass
    return tempfile.TemporaryDirectory(prefix=prefix)


def _short_macos_test_directory() -> tempfile.TemporaryDirectory[str] | None:
    """Prefer a short private child when macOS supplied the inherited temporary directory."""
    inherited = os.environ.get("TMPDIR")
    if not inherited or any(os.environ.get(name) for name in ("TEMP", "TMP")):
        return None
    parent = _DARWIN_SHORT_TEMP_ROOT
    try:
        temporary = Path(inherited)
        if temporary.is_relative_to("/var/folders"):
            temporary = Path("/private") / temporary.relative_to("/")
        components = temporary.relative_to(_DARWIN_TEMP_ROOT).parts
        if len(components) != 3 or components[-1] != "T":
            return None
        account = temporary.stat()
        details = parent.stat()
        if (
            temporary.resolve(strict=True) == temporary
            and stat.S_ISDIR(account.st_mode)
            and account.st_uid == os.getuid()
            and stat.S_IMODE(account.st_mode) == 0o700
            and parent.resolve(strict=True) == parent
            and stat.S_ISDIR(details.st_mode)
            and details.st_uid == 0
            and details.st_mode & stat.S_ISVTX
            and _macos_directory_has_no_acl(parent)
        ):
            return tempfile.TemporaryDirectory(prefix="loop-checks-", dir=parent)
    except OSError, ValueError, subprocess.SubprocessError:
        pass
    return None


def _macos_directory_has_no_acl(path: Path) -> bool:
    """Require a complete listing without ACL entries before creating a private child."""
    listing = subprocess.run(
        ["/bin/ls", "-lde", str(path)],
        env={"LC_ALL": "C"},
        capture_output=True,
        check=True,
        timeout=2,
    )
    mode, _, _ = listing.stdout.partition(b" ")
    return (
        not listing.stderr
        and mode.startswith(b"d")
        and not mode.endswith(b"+")
        and listing.stdout.count(b"\n") == 1
    )


def _coverage_path(root: Path) -> Path:
    """Keep coverage in launcher scratch or a fresh Loop-owned output destination."""
    output = os.environ.get("LOOP_OUTPUT_DIR")
    requested = os.environ.get("COVERAGE_FILE")
    if output is None or requested is None:
        return root / ".coverage"
    directory = Path(output)
    path = Path(requested)
    if not directory.is_absolute() or path.parent != directory:
        return root / ".coverage"
    details = directory.stat()
    if (
        directory.resolve(strict=True) != directory
        or details.st_uid != os.getuid()
        or stat.S_IMODE(details.st_mode) != 0o700
        or not stat.S_ISDIR(details.st_mode)
        or os.path.lexists(path)
    ):
        raise SystemExit("Coverage requires a fresh file in the owned Loop output directory.")
    return path


def _environment(root: Path, inputs: dict[str, str]) -> dict[str, str]:
    """Provide fresh home and report paths plus the explicit test runner inputs."""
    home = root / "home"
    home.mkdir(mode=0o700)
    temporary = root / "tmp"
    temporary.mkdir(mode=0o700)
    return {
        **inputs,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "TMPDIR": str(temporary),
        "TMP": str(temporary),
        "TEMP": str(temporary),
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "COVERAGE_FILE": str(_coverage_path(root)),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _native_arguments(environment: dict[str, str], report: Path) -> tuple[str, ...]:
    """Select required cases and enable native testing for the current host."""
    platform_cases = _NATIVE_CASES.get(sys.platform)
    if platform_cases is None:
        raise SystemExit("Native qualification requires macOS or Linux.")
    if sys.platform == "darwin":
        environment["LOOP_NATIVE_MACOS_TEST"] = "owned-volume"
    else:
        environment["LOOP_NATIVE_LINUX_TEST"] = "installed"
    return (*_COMMON_NATIVE, *platform_cases, f"--junitxml={report}")


def _require_native_results(report: Path) -> None:
    """Require positive execution evidence from the selected native tests."""
    cases = list(ET.parse(report).iter("testcase"))
    if not cases or any(case.find("skipped") is not None for case in cases):
        raise SystemExit("Native qualification requires every selected case to run and pass.")


def _main(arguments: list[str]) -> int:
    """Run pytest from the checkout and remove the owned launcher workspace on exit."""
    if sys.version_info < (3, 14):  # noqa: UP036 - handle direct use with an old interpreter
        raise SystemExit("Loop's test launcher requires Python 3.14 or later.")
    native = arguments == ["--native"]
    integration = arguments == ["--integration"]
    system_temp = None
    if sys.platform == "darwin" and (integration or native):
        system_temp = ("macOS", _DARWIN_SHORT_TEMP_ROOT)
    elif sys.platform == "linux" and integration:
        system_temp = ("Linux", Path("/tmp"))
    if system_temp is not None:
        platform, parent = system_temp
        try:
            with tempfile.TemporaryDirectory(prefix="lt", dir=parent):
                pass
        except OSError as error:
            raise SystemExit(
                f"{platform} integration fixtures require writable directories under "
                f"{parent}. The setup probe reported {error}. "
                f"{_HOST_FIXTURE_GUIDANCE}",
            ) from error
    if sys.platform == "linux" and integration:
        try:
            os.close(os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC))
        except OSError as error:
            raise SystemExit(
                f"Linux integration fixtures require a readable filesystem root descriptor. "
                f"The setup probe reported {error}. "
                f"{_HOST_FIXTURE_GUIDANCE}",
            ) from error
    inputs = {name: os.environ[name] for name in _RUNNER_INPUTS if name in os.environ}
    host_fixtures = any(name.startswith(("LOOP_NATIVE_", "LOOP_MACOS_EGRESS_")) for name in inputs)
    prefer_runtime = not (native or host_fixtures or "LOOP_TEST_SCRATCH_ROOT" in inputs)
    unit = arguments[:1] == ["tests/unit"]
    sandbox_temporary = os.environ.get("TMPDIR")
    output_directory = os.environ.get("LOOP_OUTPUT_DIR")
    use_sandbox_runtime = bool(
        unit
        and sandbox_temporary
        and output_directory
        and Path(output_directory).parent == Path(sandbox_temporary)
        and all(os.environ.get(name) == sandbox_temporary for name in ("HOME", "TEMP", "TMP"))
    )
    scratch = (
        _short_macos_test_directory()
        if sys.platform == "darwin" and prefer_runtime and unit
        else None
    )
    if scratch is None:
        scratch = temporary_test_directory(
            "loop-checks-",
            prefer_runtime=prefer_runtime,
            use_sandbox_runtime=use_sandbox_runtime,
        )
    with scratch as directory:
        root = Path(directory).resolve(strict=True)
        environment = _environment(root, inputs)
        if unit and prefer_runtime:
            environment["LOOP_TEST_SCRATCH_ROOT"] = str(root)
        report = root / "native.xml"
        selected = arguments
        if native:
            selected = _native_arguments(environment, report)
        elif integration:
            selected = ("tests/integration",)
            if not host_fixtures:
                selected += ("-n", "auto", "--maxprocesses=4")
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "pytest", *selected],
            cwd=_PROJECT,
            env=environment,
            check=False,
        )
        if native and result.returncode == 0:
            _require_native_results(report)
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
