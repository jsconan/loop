"""Verify explicitly owned native fixture paths preserve the filesystem output guard."""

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


def test_launcher_uses_private_environment_and_report(tmp_path):
    """The test launcher isolates inherited settings and preserves outside report data."""
    project = tmp_path / "source"
    tests = project / "tests"
    tests.mkdir(parents=True)
    launcher = tests / "run_checks.py"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "run_checks.py", launcher)
    report = tmp_path / "outside-report"
    report.write_text("original", encoding="utf-8")
    (project / "test_owned_environment.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "def test_owned_environment():\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n"
        "    assert 'LOOP_CONFIG_HOME' not in os.environ\n"
        "    report = Path(os.environ['COVERAGE_FILE'])\n"
        "    assert Path.home() == report.parent / 'home'\n"
        "    report.write_text('fixture report')\n",
        encoding="utf-8",
    )
    environment = {
        **os.environ,
        "COVERAGE_FILE": str(report),
        "LOOP_CONFIG_HOME": str(tmp_path / "outside-config"),
        "OPENAI_API_KEY": "fixture",
        "PYTEST_ADDOPTS": "--collect-only",
    }

    result = subprocess.run(
        [sys.executable, "-I", "-B", str(launcher), "-q", "test_owned_environment.py"],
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
