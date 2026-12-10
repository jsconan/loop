"""Check isolated retained and privileged package imports against the real native catalog."""

import subprocess
import sys
from pathlib import Path

import pytest

from loop.execution.sandbox.linux.catalog import runtime_catalog, setup_import_snapshot
from loop.execution.sandbox.linux.constants import RECEIVER_FILENAME, UNINSTALLER_FILENAME

pytestmark = [
    pytest.mark.integration,
    pytest.mark.linux,
    pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux host tools"),
]


def test_catalog_imports_without_application_or_site_packages(tmp_path):
    """Use reviewed distribution bytes for execution and setup imports."""
    contents, _, _, _ = runtime_catalog(
        Path("/usr/local/libexec/loop/native"),
        "native_test",
        management_only=True,
    )
    for name, data in setup_import_snapshot(contents).items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            (
                "import runpy, sys; sys.path.insert(0, sys.argv[1]); "
                "from loop.execution.sandbox.linux import setup, management, runtime; "
                "runpy.run_path(sys.argv[2]); runpy.run_path(sys.argv[3])"
            ),
            str(tmp_path),
            str(tmp_path / RECEIVER_FILENAME),
            str(tmp_path / UNINSTALLER_FILENAME),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
