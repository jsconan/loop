"""Verify fixture output guards and isolated test launches."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

pytestmark = pytest.mark.integration


def test_native_directory_permits_owned_output_and_refuses_unowned_sibling(native_directory):
    """Native fixture registration permits only its fresh child and keeps siblings protected."""
    directory = native_directory(Path("/tmp"))
    owned = directory / "owned"
    owned.write_text("owned-output")
    assert owned.read_text() == "owned-output"
    unowned = directory.parent / ("loop-unowned-test-" + uuid4().hex)
    with pytest.raises(AssertionError, match="Test output escapes disposable scratch"):
        unowned.write_text("must-not-be-created")
    assert not unowned.exists()


def test_output_guard_checks_symlinks_and_descriptor_relative_writes(native_directory):
    """Keep write targets within the owned roots while permitting owned symlinks."""
    directory = native_directory(Path("/tmp"))
    outside = directory.parent / ("loop-unowned-test-" + uuid4().hex)
    ancestor = directory / "ancestor"
    ancestor.symlink_to(Path("/"), target_is_directory=True)
    dangling = directory / "dangling"
    dangling.symlink_to(outside / "file")
    owned = directory / "owned"
    alias = directory / "alias"
    alias.symlink_to(owned)

    alias.write_text("owned-output")
    assert owned.read_text() == "owned-output"
    with pytest.raises(AssertionError, match="Test output escapes disposable scratch"):
        dangling.write_text("must-not-be-created")
    with pytest.raises(AssertionError, match="Test output escapes disposable scratch"):
        (ancestor / "bin").mkdir()
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(AssertionError, match="Test output escapes disposable scratch"):
            os.open("ancestor/bin", os.O_WRONLY | os.O_CREAT | os.O_EXCL, dir_fd=descriptor)
    finally:
        os.close(descriptor)
    ancestor.unlink()
    assert not ancestor.is_symlink()
    assert not outside.exists()


@pytest.mark.parametrize(
    ("arguments", "native_opt_in", "worker", "scratch"),
    [
        (("-q", "tests/integration/test_owned_environment.py"), {}, False, "temporary"),
        (("--integration",), {}, True, "runtime"),
        (("--integration",), {"LOOP_NATIVE_LINUX_TEST": "installed"}, False, "runtime"),
        (("--integration",), {}, True, "shared"),
        (("--integration",), {}, True, "configured"),
        (("tests/unit", "-n", "1"), {}, True, "system-temporary"),
        (("tests/unit", "-n", "1"), {}, True, "short-parent-acl"),
        (("tests/unit", "-n", "1"), {}, True, "custom-temporary"),
        (("tests/unit", "-n", "1"), {}, True, "loop-runtime"),
        (("tests/unit", "-n", "1"), {}, True, "loop-custom-temporary"),
    ],
)
def test_launcher_uses_private_environment_and_report(
    tmp_path,
    arguments,
    native_opt_in,
    worker,
    scratch,
):
    """Preserve isolated inputs, scratch, and reports across native and ordinary runs."""
    project = tmp_path / "source"
    tests = project / "tests"
    suite = tests / ("unit" if arguments[0] == "tests/unit" else "integration")
    suite.mkdir(parents=True)
    launcher = tests / "run_checks.py"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "run_checks.py", launcher)
    report = tmp_path / "outside-report"
    report.write_text("original", encoding="utf-8")
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    if scratch == "shared":
        runtime.chmod(0o755)
    configured = str(tmp_path) if scratch == "configured" else None
    account_default = scratch in {"system-temporary", "short-parent-acl"}
    inherited_temporary = account_default or scratch in {
        "temporary",
        "custom-temporary",
        "loop-runtime",
        "loop-custom-temporary",
    }
    temporary_parent = Path(os.environ["TMPDIR"]).resolve()
    output_directory = temporary_parent / "attempt-output"
    if scratch == "loop-custom-temporary":
        temporary_parent = temporary_parent / "explicit"
        temporary_parent.mkdir(mode=0o700)
    expected_parent = temporary_parent if inherited_temporary else runtime
    launcher_arguments = [str(launcher)]
    if account_default and sys.platform == "darwin":
        account_root = tmp_path / "account-temp"
        temporary_parent = account_root / "ab" / "account" / "T"
        temporary_parent.mkdir(mode=0o700, parents=True)
        acl_probe = ""
        if scratch == "short-parent-acl":
            parent_with_acl = tmp_path / "acl-parent"
            parent_with_acl.mkdir(mode=0o700)
            subprocess.run(
                [
                    "/bin/chmod",
                    "+a",
                    "user:nobody allow read,search,directory_inherit",
                    str(parent_with_acl),
                ],
                check=True,
                timeout=5,
            )
            acl_probe = str(parent_with_acl)
            expected_parent = temporary_parent
        else:
            expected_parent = Path("/private/tmp")
        launcher_arguments = [
            "-c",
            (
                "import runpy, subprocess, sys\n"
                "from pathlib import Path\n"
                "main = runpy.run_path(sys.argv[1])['_main']\n"
                "main.__globals__['_DARWIN_TEMP_ROOT'] = Path(sys.argv[2])\n"
                "if sys.argv[3]:\n"
                "    original = subprocess.run\n"
                "    def probe(args, **kwargs):\n"
                "        if args[0] == '/bin/ls':\n"
                "            args = [*args[:-1], sys.argv[3]]\n"
                "        return original(args, **kwargs)\n"
                "    subprocess.run = probe\n"
                "raise SystemExit(main(sys.argv[4:]))\n"
            ),
            str(launcher),
            str(account_root),
            acl_probe,
        ]
    if sys.platform == "linux" and scratch == "loop-runtime":
        expected_parent = runtime
    uses_expected_parent = inherited_temporary or (
        sys.platform == "linux"
        and scratch == "runtime"
        and not native_opt_in
        and not (os.statvfs(runtime).f_flag & os.ST_NOEXEC)
    )
    (suite / "test_owned_environment.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "def test_owned_environment(pytestconfig):\n"
        f"    assert hasattr(pytestconfig, 'workerinput') is {worker!r}\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n"
        "    assert 'LOOP_CONFIG_HOME' not in os.environ\n"
        "    assert 'XDG_RUNTIME_DIR' not in os.environ\n"
        "    report = Path(os.environ['COVERAGE_FILE'])\n"
        "    case_root = os.environ.get('LOOP_TEST_SCRATCH_ROOT')\n"
        f"    assert case_root == "
        + ("str(report.parent)\n" if arguments[0] == "tests/unit" else f"{configured!r}\n")
        + "    assert Path.home() == report.parent / 'home'\n"
        f"    parent_matches = report.parent.parent == Path({str(expected_parent)!r})\n"
        f"    assert parent_matches is {uses_expected_parent!r}\n"
        "    report.write_text('fixture report')\n",
        encoding="utf-8",
    )
    environment = {
        **os.environ,
        "COVERAGE_FILE": str(report),
        "LOOP_CONFIG_HOME": str(tmp_path / "outside-config"),
        "OPENAI_API_KEY": "fixture",
        "PYTEST_ADDOPTS": "--collect-only",
        "XDG_RUNTIME_DIR": str(runtime),
        **native_opt_in,
    }
    if inherited_temporary:
        environment["TMPDIR"] = str(temporary_parent)
        environment.pop("TEMP", None)
        environment.pop("TMP", None)
        if scratch in {"loop-runtime", "loop-custom-temporary"}:
            environment.update(
                {name: str(temporary_parent) for name in ("HOME", "TEMP", "TMP", "TMPDIR")},
            )
            environment["LOOP_OUTPUT_DIR"] = str(output_directory)
    else:
        for name in ("TMPDIR", "TEMP", "TMP"):
            environment.pop(name, None)
    if configured is not None:
        environment["LOOP_TEST_SCRATCH_ROOT"] = configured

    result = subprocess.run(
        [sys.executable, "-I", "-B", *launcher_arguments, *arguments],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert report.read_text(encoding="utf-8") == "original"
    assert not list(runtime.iterdir())


@pytest.mark.parametrize(
    ("platform", "parent", "name", "target"),
    [
        ("darwin", "/private/tmp", "macOS", "--integration"),
        ("darwin", "/private/tmp", "macOS", "--native"),
        ("linux", "/tmp", "Linux", "--integration"),
    ],
)
def test_launcher_explains_integration_scratch_denial(tmp_path, platform, parent, name, target):
    """Report the shared fixture prerequisite before starting pytest under a restricted parent."""
    launcher = Path(__file__).resolve().parents[1] / "run_checks.py"
    script = """
import errno
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

def temporary_directory(*args, **kwargs):
    if kwargs.get("dir") == parent:
        raise PermissionError(errno.EACCES, "fixture parent refused", str(parent / "lt-probe"))
    return original(*args, **kwargs)

original = tempfile.TemporaryDirectory
platform, parent = sys.argv[1], Path(sys.argv[2])
sys.argv = sys.argv[3:]
with (
    patch.object(sys, "platform", platform),
    patch.object(tempfile, "TemporaryDirectory", temporary_directory),
    patch.object(subprocess, "run", side_effect=AssertionError("pytest started")),
):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""

    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, platform, parent, str(launcher), target],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    assert result.returncode == 1
    assert (
        f"{name} integration fixtures require writable directories under {parent}" in result.stderr
    )
    assert f"{parent}/lt-probe" in result.stderr
    assert "continue a pending host approval on the same job" in result.stderr
    assert "pytest started" not in result.stderr


def test_launcher_explains_linux_root_descriptor_denial(tmp_path):
    """Fail before pytest when private /tmp works but mount inventory cannot open its root."""
    launcher = Path(__file__).resolve().parents[1] / "run_checks.py"
    script = """
import errno
import os
import runpy
import subprocess
import sys
from unittest.mock import patch

original = os.open
def open_file(path, flags, *args, **kwargs):
    if path == "/" and flags & os.O_DIRECTORY:
        raise PermissionError(errno.EACCES, "Permission denied", path)
    return original(path, flags, *args, **kwargs)

sys.argv = [sys.argv[1], "--integration"]
with (
    patch.object(sys, "platform", "linux"),
    patch.object(os, "open", open_file),
    patch.object(subprocess, "run", side_effect=AssertionError("pytest started")),
):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(launcher)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 1
    assert "require a readable filesystem root descriptor" in result.stderr
    assert "Permission denied: '/'" in result.stderr
    assert "continue a pending host approval on the same job" in result.stderr
    assert "pytest started" not in result.stderr
