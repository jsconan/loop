"""Check repository-wide import and dependency boundaries."""

import ast
import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import loop
from loop.sandbox_catalog import SANDBOX_OPTIONS


def test_native_option_vocabulary_belongs_to_backends():
    """General policy, execution and model tools consume a backend’s opaque option keys."""
    source = Path(loop.__file__).parent
    generic = [
        *source.joinpath("permissions").rglob("*.py"),
        source / "execution" / "coordinator.py",
        source / "execution" / "facade.py",
        source / "execution" / "sandbox" / "contracts.py",
        source / "tools" / "system.py",
        source / "application" / "verification.py",
    ]
    for module in generic:
        code = module.read_text().lower()
        assert not any(key in code for key in SANDBOX_OPTIONS), module
    for module in source.joinpath("permissions").rglob("*.py"):
        code = module.read_text().lower()
        assert not any(word in code for word in ("sys.platform", "darwin", "seatbelt", "linux")), (
            module
        )


def test_app_import_avoids_native_sandbox_modules(tmp_path):
    """Importing the application does not select or load a native sandbox implementation."""
    source = """
import sys
import loop
import loop.cli
import loop.execution.sandbox
import loop.main
from loop.utils import VirtualPath
from loop.utils.virtual_path import VirtualPath as OwnedVirtualPath
assert VirtualPath is OwnedVirtualPath
assert not any(
    name.split('.')[:4] in (
        ['loop', 'execution', 'sandbox', 'linux'],
        ['loop', 'execution', 'sandbox', 'macos'],
    )
    for name in sys.modules
)
"""
    subprocess.run(
        [sys.executable, "-c", source],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(loop.__file__).resolve().parent.parent)},
        check=True,
        capture_output=True,
    )


def test_backend_selection_imports_only_the_current_host_package(tmp_path):
    """Selecting one host imports no package for another host."""
    source = """
import sys
from loop.execution.sandbox.selection import selected_backend_module
module = selected_backend_module()
assert module is not None
foreign = 'linux' if sys.platform == 'darwin' else 'macos'
assert f'loop.execution.sandbox.{foreign}' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", source],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(loop.__file__).resolve().parent.parent)},
        check=True,
        capture_output=True,
    )


def test_native_backend_barrels_contain_only_exports():
    """Keep executable host behavior in backend modules instead of package barrels."""
    for package in ("linux", "macos"):
        source = files(f"loop.execution.sandbox.{package}").joinpath("__init__.py")
        tree = ast.parse(source.read_text())
        assert isinstance(tree.body[0], ast.Expr)
        assert isinstance(tree.body[0].value, ast.Constant)
        assert isinstance(tree.body[0].value.value, str)
        assert all(isinstance(node, (ast.Assign, ast.ImportFrom)) for node in tree.body[1:])
        assignments = [node for node in tree.body[1:] if isinstance(node, ast.Assign)]
        assert len(assignments) == 1
        assert [target.id for target in assignments[0].targets] == ["__all__"]


def test_retained_contract_import_avoids_filesystem_ignore_dependency(tmp_path):
    """Retained contracts import from their owner without application dependencies."""
    modules = (
        "constants.py",
        "utils/virtual_path.py",
        "utils/process.py",
        "utils/hashing.py",
        "utils/json.py",
        "utils/network.py",
        "permissions/protection.py",
        "execution/sandbox/contracts.py",
        "execution/sandbox/constants.py",
    )
    for prefix in ("", "utils/", "permissions/", "execution/", "execution/sandbox/"):
        barrel = tmp_path / "loop" / prefix / "__init__.py"
        barrel.parent.mkdir(parents=True, exist_ok=True)
        barrel.write_text("")
    for name in modules:
        (tmp_path / "loop" / name).write_bytes(files("loop").joinpath(name).read_bytes())
    source = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
from loop.execution.sandbox.contracts import SandboxRequest
from loop.utils.virtual_path import VirtualPath
assert VirtualPath.__module__ == 'loop.utils.virtual_path'
assert (VirtualPath.WORKSPACE, VirtualPath.TEMPORARY, VirtualPath.SKILLS) == (
    '$WORKSPACE_ROOT', '$TMPDIR', '/skills'
)
assert 'pathspec' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", source],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )


def test_privileged_linux_sources_parse_on_python314():
    """The retained catalog uses syntax supported by the minimum native Python."""
    from loop.execution.sandbox.linux.catalog import runtime_catalog

    catalog, _, _, _ = runtime_catalog(
        Path("/var/lib/loop-fixture"),
        "native_test",
        management_only=True,
    )
    for name, data in catalog.items():
        if name.endswith(".py"):
            ast.parse(data, filename=name, feature_version=(3, 14))


def test_sandbox_contract_has_no_host_execution_dependency():
    """Sandbox contract imports no host launcher or application retry authority."""
    source = files("loop.execution.sandbox").joinpath("contracts.py")
    tree = ast.parse(source.read_text())
    names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    names.update(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
    assert not any("host" in name or "application" in name for name in names)


def test_generic_command_and_facade_layers_avoid_host_specific_branches():
    """Keep management workflow and denial interpretation inside backend packages."""
    sources = (
        files("loop.execution.sandbox").joinpath("commands.py"),
        files("loop.execution").joinpath("facade.py"),
    )
    for source in sources:
        tree = ast.parse(source.read_text())
        literals = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert not {"Linux", "Darwin", "macos-kernel-log", "linux-kernel-journal"} & literals
        assert "platform" not in imports


def test_application_maintenance_uses_the_host_dispatch_boundary():
    """Keep native mount imports out of the application, including function-local imports."""
    source = files("loop.application").joinpath("maintenance.py")
    tree = ast.parse(source.read_text())
    imports = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    imports.extend(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
    assert all({"linux", "macos"}.isdisjoint(name.split(".")) for name in imports)
