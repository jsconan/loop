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


@pytest.mark.parametrize(
    ("arguments", "native_opt_in", "worker", "scratch"),
    [
        (("-q", "tests/integration/test_owned_environment.py"), {}, False, "temporary"),
        (("--integration",), {}, True, "runtime"),
        (("--integration",), {"LOOP_NATIVE_LINUX_TEST": "installed"}, False, "runtime"),
        (("--integration",), {}, True, "shared"),
        (("--integration",), {}, True, "configured"),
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
    integration = tests / "integration"
    integration.mkdir(parents=True)
    launcher = tests / "run_checks.py"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "run_checks.py", launcher)
    report = tmp_path / "outside-report"
    report.write_text("original", encoding="utf-8")
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    if scratch == "shared":
        runtime.chmod(0o755)
    configured = str(tmp_path) if scratch == "configured" else None
    expected_parent = Path(os.environ["TMPDIR"]).resolve() if scratch == "temporary" else runtime
    uses_expected_parent = scratch == "temporary" or (
        sys.platform == "linux"
        and scratch == "runtime"
        and not native_opt_in
        and not (os.statvfs(runtime).f_flag & os.ST_NOEXEC)
    )
    (integration / "test_owned_environment.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "def test_owned_environment(pytestconfig):\n"
        f"    assert hasattr(pytestconfig, 'workerinput') is {worker!r}\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n"
        "    assert 'LOOP_CONFIG_HOME' not in os.environ\n"
        "    assert 'XDG_RUNTIME_DIR' not in os.environ\n"
        f"    assert os.environ.get('LOOP_TEST_SCRATCH_ROOT') == {configured!r}\n"
        "    report = Path(os.environ['COVERAGE_FILE'])\n"
        "    assert Path.home() == report.parent / 'home'\n"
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
    if scratch != "temporary":
        for name in ("TMPDIR", "TEMP", "TMP"):
            environment.pop(name, None)
    if configured is not None:
        environment["LOOP_TEST_SCRATCH_ROOT"] = configured

    result = subprocess.run(
        [sys.executable, "-I", "-B", str(launcher), *arguments],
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
