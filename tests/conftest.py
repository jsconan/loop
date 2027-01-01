"""Isolate both suites from user configuration and clean all disposable test data."""

import ctypes
import errno
import fcntl
import os
import shutil
import stat
import struct
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote
from uuid import uuid4
from weakref import WeakSet, finalize

import pytest

sys.dont_write_bytecode = True

from loop.commands import CommandManager
from loop.permissions import PermissionManager
from loop.permissions import manager as permission_module
from loop.permissions.managed import ManagedPolicyStore
from loop.session.store import memory as memory_session_module
from loop.telemetry import get_telemetry, set_telemetry
from loop.utils import content as content_module
from loop.utils.path import ensure_private_directory

_OUTPUT_ROOT: str | None = None
_COVERAGE_DATA_FILE: str | None = None
_NATIVE_OUTPUT_ROOTS: list[str] = []
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_REALPATH = os.path.realpath
_ABSPATH = os.path.abspath
_LSTAT = os.lstat
_READLINK = os.readlink
_FCNTL = fcntl.fcntl
_OPEN = os.open

# Darwin attrlist and its returned length and attrreference for ATTR_CMN_FULLPATH.
_FULLPATH_REQUEST = struct.pack("=HH5I", 5, 0, 0x08000000, 0, 0, 0, 0)
_FULLPATH_HEADER = struct.Struct("=IiI")
_GETATTRLIST = getattr(ctypes.CDLL(None), "getattrlist", None) if sys.platform == "darwin" else None
if _GETATTRLIST is not None:
    _GETATTRLIST.argtypes = (
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    )
    _GETATTRLIST.restype = ctypes.c_int


def _darwin_exact_path(path):
    """Check that the kernel resolves an existing path to its exact spelling."""
    encoded = os.fsencode(path)
    buffer = ctypes.create_string_buffer(4096)
    if _GETATTRLIST(encoded, _FULLPATH_REQUEST, buffer, len(buffer), 0):
        return False
    size, offset, length = _FULLPATH_HEADER.unpack_from(buffer)
    start = offset + 4  # attrreference offsets are relative to the reference.
    return (
        _FULLPATH_HEADER.size <= start < start + length <= size <= len(buffer)
        and buffer[start : start + length] == encoded + b"\0"
    )


def _canonical_output(absolute, *, follow):
    """Resolve mutation paths, using a fresh Darwin lookup for an unaliased parent."""
    if _GETATTRLIST is not None and _darwin_exact_path(os.path.dirname(absolute)):
        if not follow:
            return absolute
        try:
            if not stat.S_ISLNK(_LSTAT(absolute).st_mode):
                return absolute
        except FileNotFoundError:
            return absolute
        except OSError:
            pass
    if follow:
        return _REALPATH(absolute)
    parent, leaf = os.path.split(absolute)
    return os.path.join(_REALPATH(parent), leaf)


def _check_output(path, *, follow=True, directory=None, exact_file=None):
    """Reject mutation paths, including descriptor-relative paths, outside test scratch."""
    if isinstance(path, int):
        return
    path = os.fsdecode(path)
    if not os.path.isabs(path) and directory is not None and directory >= 0:
        if sys.platform == "darwin":
            parent = os.fsdecode(_FCNTL(directory, 50, b"\0" * 1024).split(b"\0", 1)[0])
        else:
            parent = _READLINK(f"/proc/self/fd/{directory}")
        path = os.path.join(parent, path)
    absolute = _ABSPATH(path)
    if follow and absolute == _ABSPATH(os.devnull):
        return
    canonical = _canonical_output(absolute, follow=follow)
    if canonical == exact_file:
        return
    roots = (_OUTPUT_ROOT, *_NATIVE_OUTPUT_ROOTS)
    if not any(canonical == root or canonical.startswith(root + os.sep) for root in roots):
        raise AssertionError(f"Test output escapes disposable scratch: {canonical}")


def _isolated_open(path, flags, mode=0o777, *, dir_fd=None):
    """Check os.open's directory descriptor, which Python's open audit event omits."""
    if _OUTPUT_ROOT is not None and dir_fd is not None and flags & _WRITE_FLAGS:
        _check_output(path, directory=dir_fd)
    return _OPEN(path, flags, mode, dir_fd=dir_fd)


def _audit_output(event, arguments):
    """Guard Python filesystem mutations while a test's isolated environment is active."""
    if _OUTPUT_ROOT is None:
        return
    if event == "open":
        path, mode, flags = arguments
        if (isinstance(flags, int) and flags & _WRITE_FLAGS) or (
            isinstance(mode, str) and any(value in mode for value in "wax+")
        ):
            _check_output(path)
    elif event in {
        "os.mkdir",
        "os.remove",
        "os.rmdir",
        "os.chmod",
        "os.truncate",
        "os.utime",
        "os.chown",
    }:
        directory = arguments[-1] if event != "os.truncate" else None
        _check_output(
            arguments[0],
            follow=event in {"os.chmod", "os.truncate", "os.utime", "os.chown"},
            directory=directory,
        )
    elif event in {"os.rename", "os.link"}:
        for index, path in enumerate(arguments[:2]):
            _check_output(path, follow=False, directory=arguments[index + 2])
    elif event == "os.symlink":
        _check_output(arguments[1], follow=False, directory=arguments[2])
    elif event == "sqlite3.connect":
        database = os.fsdecode(arguments[0])
        if database.startswith("file:"):
            database = unquote(database[5:].split("?", 1)[0])
        if database != ":memory:":
            _check_output(database, exact_file=_COVERAGE_DATA_FILE)


sys.addaudithook(_audit_output)


def pytest_sessionstart(session):
    """Keep normal runs away from installed machine policy inputs."""
    owned_policy = os.environ.get("LOOP_NATIVE_MANAGED_POLICY_TEST")
    if owned_policy in {"owned-root-fixture", "macos-root-fixture", "disposable-linux-host"}:
        return
    store = ManagedPolicyStore()
    if store.directory is not None and (
        os.path.lexists(store.directory) or os.path.lexists(store.expectation_path)
    ):
        raise pytest.UsageError(
            "An administrator policy is present. Use a disposable test host with owned policy data.",
        )


@pytest.hookimpl(trylast=True)
def pytest_collection_finish():
    """Bind the active coverage runner's exact SQLite file once it has measured imports."""
    global _COVERAGE_DATA_FILE
    _COVERAGE_DATA_FILE = None
    module = sys.modules.get("coverage")
    active = module.Coverage.current() if module is not None else None
    if active is not None:
        try:
            _COVERAGE_DATA_FILE = _REALPATH(active.get_data().data_filename())
        except (module.CoverageException, OSError) as error:
            raise pytest.UsageError(
                "Coverage output is unavailable. Set COVERAGE_FILE to a file in a writable "
                f"directory before starting the tests. {error}",
            ) from error


@pytest.fixture(scope="session")
def temporary_scratch():
    """Allocate owned scratch in the interpreter's temporary directory."""
    return tempfile.TemporaryDirectory(prefix="l")


@pytest.fixture(scope="session")
def scratch_root(request):
    """Select owned private scratch without constraining its physical spelling."""
    selected = os.environ.get("LOOP_TEST_SCRATCH_ROOT")
    if selected is None:
        try:
            temporary = request.getfixturevalue("temporary_scratch")
        except OSError as error:
            pytest.fail(f"Cannot create test scratch; set LOOP_TEST_SCRATCH_ROOT: {error}")
        with temporary as directory:
            root = Path(directory).resolve()
            _validate_scratch_root(root)
            yield root
    else:
        path = Path(selected)
        if not path.is_absolute():
            pytest.fail("LOOP_TEST_SCRATCH_ROOT must be an absolute existing directory.")
        try:
            root = path.resolve(strict=True)
        except OSError as error:
            pytest.fail(f"LOOP_TEST_SCRATCH_ROOT cannot be resolved: {error}")
        _validate_scratch_root(root)
        yield root


def _validate_scratch_root(root):
    """Reject scratch roots without private, stable directory authority."""
    try:
        ensure_private_directory(root, create=False)
        if sys.platform == "linux":
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                bound = os.fstat(descriptor)
                current = root.lstat()
                if (bound.st_dev, bound.st_ino) != (current.st_dev, current.st_ino):
                    raise ValueError("Test scratch root changed during ACL validation.")
                try:
                    default_acl = os.getxattr(descriptor, "system.posix_acl_default")
                except OSError as error:
                    if error.errno not in (errno.ENODATA, errno.ENOTSUP):
                        raise
                else:
                    if default_acl:
                        raise ValueError("Test scratch root has a default access list.")
            finally:
                os.close(descriptor)
    except (OSError, ValueError) as error:
        pytest.fail(
            "Test scratch root must be an existing directory owned by the user with mode 0700 "
            f"and no extended access list: {error}",
        )


@pytest.fixture
def case_root(scratch_root):
    """Own each case's disposable directories, including paths outside its workspace."""
    try:
        temporary = tempfile.TemporaryDirectory(prefix="", dir=scratch_root)
    except OSError as error:
        pytest.fail(f"Cannot create test scratch in LOOP_TEST_SCRATCH_ROOT: {error}")
    with temporary as directory:
        yield Path(directory)


@pytest.fixture
def tmp_path(case_root):
    """Create a fresh workspace for tests that exercise the filesystem."""
    workspace = case_root / "workspace"
    workspace.mkdir(mode=0o700)
    return workspace


@pytest.fixture
def environment_patch(case_root):
    """Keep fixture environment ownership independent of case-specific mocks."""
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture
def monkeypatch(environment_patch):
    """Restore case-specific patches before the owning environment is removed."""
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture(autouse=True)
def isolated_environment(environment_patch, case_root):
    """Replace ambient inputs and redirect every application and temporary output root."""
    monkeypatch = environment_patch
    root = case_root
    home = root / "home"
    temporary = root / "temporary"
    working = root / "cwd"
    working.mkdir(mode=0o700)
    home.mkdir(mode=0o700)
    temporary.mkdir(mode=0o700)
    environment = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(temporary),
        "TEMP": str(temporary),
        "TMP": str(temporary),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_STATE_HOME": str(home / "state"),
        "XDG_CACHE_HOME": str(home / "cache"),
        "LOOP_CONFIG_HOME": str(home / "loop-config"),
        "LOOP_DATA_HOME": str(home / "loop-data"),
        "LOOP_STATE_HOME": str(home / "loop-state"),
    }
    for name in os.environ.keys() - environment.keys():
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    monkeypatch.chdir(working)
    monkeypatch.setattr(sys.modules[__name__], "_OUTPUT_ROOT", str(root))
    monkeypatch.setattr(sys.modules[__name__], "_NATIVE_OUTPUT_ROOTS", [])
    monkeypatch.setattr(content_module, "_CACHE", SimpleNamespace(name=str(temporary)))
    monkeypatch.setattr(content_module, "_SOURCES", {})
    monkeypatch.setattr(content_module, "_METADATA", {})
    monkeypatch.setattr(content_module, "_USER_ONLY_HANDLES", set())
    monkeypatch.setattr(permission_module, "_LIVE_MANAGERS", WeakSet())
    monkeypatch.setattr(os, "open", _isolated_open)
    previous = get_telemetry()
    set_telemetry(None)
    yield
    current = get_telemetry()
    if current is not None and current is not previous:
        current.close()
    set_telemetry(previous)


@pytest.fixture
def native_directory(isolated_environment):
    """Own exact disposable directories on a native filesystem while retaining output guards."""
    directories = []

    def create(parent, *, name=None):
        """Register one fresh canonical child before creation and retain it through cleanup."""
        parent = Path(parent).resolve(strict=True)
        child_name = name or "loop-native-test-" + uuid4().hex
        assert Path(child_name).name == child_name and child_name not in {".", ".."}
        path = parent / child_name
        assert not path.exists() and not path.is_symlink()
        _NATIVE_OUTPUT_ROOTS.append(str(path))
        path.mkdir(mode=0o700)
        directories.append(path)
        return path

    yield create
    for path in reversed(directories):
        if path.exists() or path.is_symlink():
            shutil.rmtree(path)
        _NATIVE_OUTPUT_ROOTS.remove(str(path))


@pytest.fixture
def native_file(isolated_environment):
    """Own exact disposable files on a native filesystem while retaining output guards."""
    files = []

    def create(parent, *, name):
        """Register and exclusively create one fresh canonical child file."""
        parent = Path(parent).resolve(strict=True)
        assert Path(name).name == name and name not in {".", ".."}
        path = parent / name
        assert not path.exists() and not path.is_symlink()
        _NATIVE_OUTPUT_ROOTS.append(str(path))
        try:
            with path.open("x", encoding="utf-8"):
                pass
        except BaseException:
            _NATIVE_OUTPUT_ROOTS.remove(str(path))
            raise
        files.append(path)
        return path

    yield create
    for path in reversed(files):
        path.unlink(missing_ok=True)
        _NATIVE_OUTPUT_ROOTS.remove(str(path))


@pytest.fixture(autouse=True)
def close_permission_managers(monkeypatch, isolated_environment):
    """Close temporary directories owned by permission managers created in each test."""
    managers: list[PermissionManager] = []
    initialize: Callable[..., None] = PermissionManager.__init__

    def tracked_initialize(manager: PermissionManager, *args: object, **kwargs: object) -> None:
        """Track only successfully initialized permission authorities for cleanup."""
        initialize(manager, *args, **kwargs)
        managers.append(manager)

    monkeypatch.setattr(PermissionManager, "__init__", tracked_initialize)
    yield
    for manager in reversed(managers):
        manager.close()


@pytest.fixture(autouse=True)
def close_command_managers(monkeypatch, isolated_environment):
    """Close command runners and bounded executors owned by each test's managers."""
    managers: list[CommandManager] = []
    initialize: Callable[..., None] = CommandManager.__init__

    def tracked_initialize(manager: CommandManager, *args: object, **kwargs: object) -> None:
        """Track successfully initialized dispatch owners for deterministic cleanup."""
        initialize(manager, *args, **kwargs)
        managers.append(manager)

    monkeypatch.setattr(CommandManager, "__init__", tracked_initialize)
    yield
    for manager in reversed(managers):
        manager.close()


@pytest.fixture(autouse=True)
def close_memory_session_directories(environment_patch, isolated_environment):
    """Settle in-memory stores' working-directory finalizers in the case that owns them."""
    releases = []

    def track(store, cleanup):
        """Keep the real finalizer available without retaining the store itself."""
        release = finalize(store, cleanup)
        releases.append(release)
        return release

    environment_patch.setattr(memory_session_module, "finalize", track)
    yield
    for release in reversed(releases):
        release()


@pytest.fixture
def native_mount_point(isolated_environment):
    """Register exact future native mount paths and require their owner to remove them."""
    paths = []

    def reserve(path):
        """Retain the output guard while permitting one verified native owner to mount here."""
        path = Path(path)
        assert path.is_absolute() and path.parent.resolve(strict=True) == path.parent
        assert not path.exists() and not path.is_symlink()
        _NATIVE_OUTPUT_ROOTS.append(str(path))
        paths.append(path)

    yield reserve
    for path in paths:
        assert not path.exists() and not path.is_symlink(), f"Native owner retained {path}"
        _NATIVE_OUTPUT_ROOTS.remove(str(path))
