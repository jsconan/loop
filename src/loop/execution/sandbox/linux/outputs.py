"""Own the Linux workspace projection and publication of its generated directories."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import re
import select
import stat
import struct
import tempfile
import time
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from ....constants import AGENT_IGNORE_FILENAME, APP_DIRECTORY
from ....permissions.protection import is_private_component
from .constants import (
    NATIVE_OUTPUT_PATH,
    NATIVE_PROJECTED_LINKS_PATH,
    NATIVE_PUBLICATION_PATH,
    OUTPUT_LOCK_FILENAME,
    OUTPUT_VIEW_FILENAME,
)
from .host import native_runtime_directory
from .mountinfo import MINIMUM_MOUNTINFO_FIELDS, read_mountinfo

if TYPE_CHECKING:
    from ..contracts import SandboxRequest

_MANIFEST_LIMIT = 65536
_DIRECTORY_RULE = re.compile(r"/?([A-Za-z0-9._-]+)/")
_DIRECTORY_FLAGS = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_RENAME_NOREPLACE = 1
_CLONE_NEWNS = 0x00020000
_MS_NOSUID_NODEV = 6
_PR_CAPBSET_DROP = 24
_PR_CAP_AMBIENT = 47
_PR_CAP_AMBIENT_LOWER = 3
_CAP_SYS_ADMIN = 21
_FUSE_DEVICE = Path("/dev/fuse")
_KERNEL_CONFIG_DIRECTORY = Path("/boot")
# Linux's asm-generic/fcntl.h ABI also applies when Python omits these names.
_F_OFD_GETLK = 36
_F_OFD_SETLK = 37
# Each scope uses one byte for raw writers and another for projected writers.
_SCOPE_LOCK_SIZE = 2
_SCOPE_BUCKETS = (1 << 62) // _SCOPE_LOCK_SIZE - 1
_ALL_WRITERS = _SCOPE_BUCKETS * _SCOPE_LOCK_SIZE
_GUARDED_WRITERS = _ALL_WRITERS + 1
_PUBLICATION_FILENAME = "published-output"
_PUBLICATION_SIZE_LIMIT = 65536
_DIRECTORY_IDENTITY = struct.Struct("=QQ")


def output_view_available() -> bool:
    """Check whether the running kernel supplies the native workspace view.

    Returns:
        bool: The local FUSE device and the running kernel's passthrough support are available.
    """
    release = os.uname().release
    if not _FUSE_DEVICE.is_char_device() or not re.fullmatch(r"[A-Za-z0-9._+-]+", release):
        return False
    try:
        with (_KERNEL_CONFIG_DIRECTORY / f"config-{release}").open("rb") as config:
            return b"CONFIG_FUSE_PASSTHROUGH=y\n" in config
    except OSError:
        return False


class OutputRole(StrEnum):
    """Distinguish the raw filesystem worker from the projected command."""

    WORKER = "worker"
    GUARDED_COMMAND = "guarded_command"
    COMMAND = "command"


def _output_routes(workspace: int, request: SandboxRequest) -> tuple[str, ...]:
    """Recognize bounded, literal, directory-only rules without interpreting exceptions."""
    try:
        descriptor = os.open(
            AGENT_IGNORE_FILENAME,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=workspace,
        )
    except OSError as error:
        if error.errno in {errno.ENOENT, errno.EACCES, errno.ELOOP}:
            return ()
        raise
    try:
        details = os.fstat(descriptor)
        if (
            not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or details.st_uid not in (0, os.getuid())
            or details.st_mode & 0o002
            or ((details.st_mode & 0o020) and details.st_gid != os.getgid())
            or details.st_size > _MANIFEST_LIMIT
        ):
            return ()
        content = os.read(descriptor, _MANIFEST_LIMIT + 1)
        after = os.fstat(descriptor)
        if (
            len(content) != details.st_size
            or after.st_mtime_ns != details.st_mtime_ns
            or after.st_ctime_ns != details.st_ctime_ns
        ):
            return ()
    finally:
        os.close(descriptor)
    try:
        rules = content.decode().splitlines()
    except UnicodeError:
        return ()
    if any(rule.startswith("!") for rule in rules):
        return ()
    names = set()
    protection = request.protected_paths
    for rule in rules:
        match = _DIRECTORY_RULE.fullmatch(rule)
        if match is None:
            continue
        name = match[1]
        if (
            name not in {".", ".."}
            and not is_private_component(name)
            and not protection.protects_write_file(Path(name))
            and not protection.ends_with_directory_prefix(Path(name))
            and not request.denies_path(request.workspace / name)
        ):
            names.add(name)
    return tuple(sorted(names))


@dataclass(frozen=True)
class OutputStage:
    """Retain the host bindings for one trusted projected output attempt.

    Args:
        workspace_fd (int): Open descriptor for the original workspace root.
        stage_fd (int): Open descriptor for the private backing directory.
        names (tuple[str, ...]): Directory routes authorized when the attempt started.
    """

    workspace_fd: int
    stage_fd: int
    names: tuple[str, ...]

    def publish(self, request: SandboxRequest, publication: int | None = None) -> None:
        """Publish new output roots without replacing competing workspace entries.

        Args:
            request (SandboxRequest): Original request binding after this attempt exits.
            publication (int | None): Authenticated registry under the transaction lock.

        Raises:
            ValueError: Workspace authority, the ignore manifest or staged output changed.
            OSError: A staged path cannot be inspected or published atomically.
        """
        names = sorted(os.listdir(self.stage_fd))
        if not names:
            return
        original_workspace = os.fstat(self.workspace_fd)
        current_workspace = request.workspace.stat(follow_symlinks=False)
        if (
            not os.path.samestat(original_workspace, current_workspace)
            or request.workspace.resolve(strict=True) != request.workspace
        ):
            raise ValueError("Generated output authority changed before publication.")
        directories = {}
        for name in names:
            details = os.stat(name, dir_fd=self.stage_fd, follow_symlinks=False)
            if name not in self.names or not stat.S_ISDIR(details.st_mode):
                raise ValueError("Native output contains an unexpected root.")
            directories[name] = details
        if not set(names).issubset(_output_routes(self.workspace_fd, request)):
            raise ValueError("Generated output authority changed before publication.")
        for name in names:
            try:
                os.stat(name, dir_fd=self.workspace_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise ValueError(f"Generated output destination '{name}' already exists.")
        if publication is not None:
            size = os.fstat(publication).st_size
            if (
                size % _DIRECTORY_IDENTITY.size
                or size + len(names) * _DIRECTORY_IDENTITY.size > _PUBLICATION_SIZE_LIMIT
            ):
                raise ValueError("Native output publication data exceeds its verified bounds.")
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameat2
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        published = []
        try:
            for name, details in directories.items():
                if publication is not None:
                    record = _DIRECTORY_IDENTITY.pack(details.st_dev, details.st_ino)
                    if os.pwrite(publication, record, size) != len(record):
                        os.ftruncate(publication, size)
                        raise OSError("Could not register the isolated generated directory.")
                spelling = os.fsencode(name)
                if rename(self.stage_fd, spelling, self.workspace_fd, spelling, _RENAME_NOREPLACE):
                    error = ctypes.get_errno()
                    if publication is not None:
                        os.ftruncate(publication, size)
                    raise OSError(error, "Could not publish isolated generated output.")
                published.append(name)
                if publication is not None:
                    size += _DIRECTORY_IDENTITY.size
        except OSError as error:
            if not published:
                raise
            raise ValueError(
                "Generated output was partially published. "
                f"Committed roots: {', '.join(published)}.",
            ) from error


def _projection_has_native_mounts(workspace: Path) -> bool:
    """Keep distinct descendant mounts in the ordinary native view."""
    try:
        rows = read_mountinfo()
    except OSError, ValueError:
        return False
    return bool(rows) and all(
        len(row) >= MINIMUM_MOUNTINFO_FIELDS
        and (Path(row[4]) == workspace or not Path(row[4]).is_relative_to(workspace))
        for row in rows
    )


def _output_backing_parent(
    workspace: int,
    scratch: Path,
    device: int,
    stack: ExitStack,
) -> Path | None:
    """Keep cross-volume backing in the workspace's protected application directory."""
    if scratch.parent.stat().st_dev == device:
        return scratch.parent
    try:
        try:
            os.mkdir(APP_DIRECTORY, mode=0o700, dir_fd=workspace)
        except FileExistsError:
            pass
        descriptor = os.open(APP_DIRECTORY, os.O_RDONLY | _DIRECTORY_FLAGS, dir_fd=workspace)
        stack.callback(os.close, descriptor)
        details = os.fstat(descriptor)
    except OSError:
        return None
    if (
        details.st_dev == device
        and details.st_uid == os.getuid()
        and stat.S_IMODE(details.st_mode) == 0o700
    ):
        return Path(f"/proc/self/fd/{descriptor}")
    return None


@contextmanager
def prepare_output_view(
    request: SandboxRequest,
    scratch: Path,
) -> Generator[tuple[bool, OutputStage | None], None, None]:
    """Prepare a projected write guard and provision output backing when eligible.

    Args:
        request (SandboxRequest): Admitted request with its original workspace and scope.
        scratch (Path): Original command scratch bound by the native receiver.

    Yields:
        tuple[bool, OutputStage | None]: Whether the view guards workspace writes and
            its optional private output backing.

    Raises:
        OSError: The original workspace or private stage cannot be opened or verified.
    """
    if (
        request.workspace not in request.write_roots
        or not request.cwd.is_relative_to(request.workspace)
        or request.workspace.is_relative_to(scratch)
        or scratch.is_relative_to(request.workspace)
        or request.denies_path(request.workspace / AGENT_IGNORE_FILENAME)
        or not output_view_available()
        or not _projection_has_native_mounts(request.workspace)
    ):
        yield False, None
        return
    if (
        request.write_files
        or any(
            root != request.workspace and root.is_relative_to(request.workspace)
            for root in request.write_roots
        )
        or any(
            scratch.parent.is_relative_to(root)
            for root in (request.workspace, *request.read_roots, *request.write_roots)
        )
    ):
        yield True, None
        return
    workspace_fd = os.open(request.workspace, os.O_RDONLY | _DIRECTORY_FLAGS)
    try:
        names = _output_routes(workspace_fd, request)
        device = os.fstat(workspace_fd).st_dev
        with ExitStack() as stack:
            parent = _output_backing_parent(workspace_fd, scratch, device, stack) if names else None
            if parent is None:
                yield True, None
                return
            try:
                directory = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="loop-output-", dir=parent),
                )
            except PermissionError:
                if parent == scratch.parent:
                    raise
                yield True, None
                return
            stage_fd = os.open(directory, os.O_RDONLY | _DIRECTORY_FLAGS)
            try:
                stage = (
                    OutputStage(workspace_fd, stage_fd, names)
                    if os.fstat(stage_fd).st_dev == device
                    else None
                )
                yield True, stage
            finally:
                os.close(stage_fd)
    finally:
        os.close(workspace_fd)


@contextmanager
def output_transaction(descriptor: int, deadline: float) -> Generator[None, None, None]:
    """Serialize writer admission and generated-root publication.

    Args:
        descriptor (int): Open, authenticated generation lock.
        deadline (float): Absolute deadline for the original command phase.

    Yields:
        None: The short-lived transaction lock is held.

    Raises:
        TimeoutError: A concurrent filesystem operation retained the lock through the deadline.
        OSError: The bound lock could not be acquired.
    """
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Native generated output authority is busy.")
            time.sleep(min(0.001, remaining))
    try:
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


class _WriterRange(ctypes.Structure):
    """Describe a Linux 64-bit struct flock for open-file-description leases."""

    _fields_ = [
        ("kind", ctypes.c_short),
        ("whence", ctypes.c_short),
        ("start", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("pid", ctypes.c_int),
    ]


def _hold_writer(descriptor: int, offset: int) -> None:
    """Retain a shared lease until the last copy of the writer descriptor closes."""
    lock = _WriterRange(fcntl.F_RDLCK, os.SEEK_SET, offset, 1, 0)
    fcntl.fcntl(descriptor, _F_OFD_SETLK, bytes(lock))


def _other_writer(descriptor: int, start: int, length: int = 1) -> bool:
    """Query conflicts through a read-only descriptor, ignoring its own leases."""
    lock = _WriterRange(fcntl.F_WRLCK, os.SEEK_SET, start, length, 0)
    result = fcntl.fcntl(descriptor, _F_OFD_GETLK, bytes(lock))
    return _WriterRange.from_buffer_copy(result).kind != fcntl.F_UNLCK


@contextmanager
def publication_registry(
    generation_lock: int,
    deadline: float,
) -> Generator[int | None, None, None]:
    """Bind the shared published-directory inventory for one guarded view.

    All guarded writers keep a lease on the same inventory inode. A substituted or
    recreated runtime file cannot be used while readers of the old inode remain.

    Args:
        generation_lock (int): Attempt-owned description of the installed output lock.
        deadline (float): Deadline for native preparation.

    Yields:
        int | None: Verified writer descriptor, or no shared guard when unavailable.
    """
    with native_runtime_directory() as directory:
        if directory is None:
            yield None
            return
        with output_transaction(generation_lock, deadline):
            descriptor = os.open(
                _PUBLICATION_FILENAME,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                0o600,
                dir_fd=directory,
            )
            try:
                details = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(details.st_mode)
                    or stat.S_IMODE(details.st_mode) != 0o600
                    or details.st_uid != os.getuid()
                    or details.st_nlink != 1
                    or (
                        _other_writer(generation_lock, _GUARDED_WRITERS)
                        and not _other_writer(descriptor, 0)
                    )
                ):
                    os.close(descriptor)
                    descriptor = None
                else:
                    if not _other_writer(descriptor, 0):
                        os.ftruncate(descriptor, 0)
                    _hold_writer(descriptor, 0)
                    _hold_writer(generation_lock, _GUARDED_WRITERS)
            except BaseException:
                os.close(descriptor)
                raise
        try:
            yield descriptor
        finally:
            if descriptor is not None:
                os.close(descriptor)


def _writer_scope(info: os.stat_result) -> int:
    """Key a conservative scope bucket by its physical directory identity."""
    digest = sha256(f"{info.st_dev}:{info.st_ino}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") % _SCOPE_BUCKETS * _SCOPE_LOCK_SIZE


def register_output_writer(
    descriptor: int,
    request: SandboxRequest,
    scratch: Path,
    guarded: bool,
) -> None:
    """Lease the physical directory scopes this attempt can write during its lifetime.

    Args:
        descriptor (int): This attempt's own open description of the generation lock.
        request (SandboxRequest): Bound writable scopes used to prepare native mounts.
        scratch (Path): Real root backing the writable private scratch mount.
        guarded (bool): Whether the attempt's workspace writes use the live directory guard.
    """
    _hold_writer(descriptor, _ALL_WRITERS)
    for path in dict.fromkeys((scratch, *request.write_roots)):
        scope = _writer_scope(path.stat())
        _hold_writer(descriptor, scope + int(guarded and path == request.workspace))


def verify_output_writers(descriptor: int, request: SandboxRequest, stage: OutputStage) -> None:
    """Require a live generated-directory guard on every overlapping workspace view.

    Args:
        descriptor (int): This attempt's lease, under the generation transaction lock.
        request (SandboxRequest): Original request binding for the publication target.
        stage (OutputStage): Retains the physical workspace and its routing policy.

    Raises:
        ValueError: A concurrent writer may reach the output without its routing guard.
    """
    if not _other_writer(descriptor, _ALL_WRITERS):
        return
    info = os.fstat(stage.workspace_fd)
    scope = _writer_scope(info)
    device = f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
    # A bind alias can expose ancestors outside the workspace's canonical spelling.
    # Fall back to the generation-wide conflict query when the mount table cannot
    # prove that walking the workspace's host ancestors covers the same filesystem.
    mounts = read_mountinfo()
    filesystem = [
        row for row in mounts if len(row) >= MINIMUM_MOUNTINFO_FIELDS and row[2] == device
    ]
    uncertain = (
        len(filesystem) != 1
        or filesystem[0][3] != "/"
        or not request.workspace.is_relative_to(Path(filesystem[0][4]))
        or any(len(row) < MINIMUM_MOUNTINFO_FIELDS for row in mounts)
    )
    conflict = (
        uncertain
        or _other_writer(descriptor, scope)
        or any(
            _other_writer(descriptor, _writer_scope(parent.stat()), _SCOPE_LOCK_SIZE)
            for parent in request.workspace.parents
        )
    )
    if conflict:
        raise ValueError("An overlapping native writer cannot isolate this generated output.")


def _check(result: int) -> None:
    """Surface the last Linux syscall error."""
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _drop_mount_authority(libc: ctypes.CDLL) -> None:
    """Remove only the mount capability before ordinary trusted AppArmor entry."""
    from .bootstrap import CapabilityHeader, CapabilityWord

    libc.prctl.argtypes = [ctypes.c_int, *([ctypes.c_ulong] * 4)]
    libc.prctl.restype = ctypes.c_int
    libc.capget.argtypes = [ctypes.POINTER(CapabilityHeader), ctypes.POINTER(CapabilityWord)]
    libc.capset.argtypes = libc.capget.argtypes
    header = CapabilityHeader(0x20080522, 0)
    capabilities = (CapabilityWord * 2)()
    _check(libc.capget(ctypes.byref(header), capabilities))
    _check(libc.prctl(_PR_CAP_AMBIENT, _PR_CAP_AMBIENT_LOWER, _CAP_SYS_ADMIN, 0, 0))
    _check(libc.prctl(_PR_CAPBSET_DROP, _CAP_SYS_ADMIN, 0, 0, 0))
    for key in ("effective", "permitted", "inheritable"):
        setattr(capabilities[0], key, getattr(capabilities[0], key) & ~(1 << _CAP_SYS_ADMIN))
    _check(libc.capset(ctypes.byref(header), capabilities))


def _wait_marker(descriptor: int, marker: bytes, deadline: float) -> None:
    """Wait for the attempt-owned worker to confirm one setup boundary."""
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not select.select([descriptor], [], [], remaining)[0]:
        raise TimeoutError("Native workspace projection did not finish setup.")
    if os.read(descriptor, 1) != marker:
        raise ValueError("Native workspace projection did not establish its filesystem view.")


def project_workspace(
    request: SandboxRequest,
    names: list[str],
    registration: int,
    confine: Callable[[tuple[int, ...]], None],
    activate: Callable[[int], None],
) -> None:
    """Mount a routed view over a checkout backed by the confined native worker.

    Args:
        request (SandboxRequest): Original bound request with the preparation deadline.
        names (list[str]): Backed directory candidates. An empty list mounts just the guard.
        registration (int): Attempt-owned registration channel inherited from the receiver.
        confine (Callable[[tuple[int, ...]], None]): Raw policy entry retaining worker descriptors.
        activate (Callable[[int], None]): Command policy entry retaining only the readiness pipe.

    Raises:
        ValueError: The original authority, mapped setup or worker readiness differs.
        TimeoutError: The worker does not establish the view before the deadline.
        OSError: A native mount, capability transition or descriptor operation fails.
    """
    from .bootstrap import _CAP_MAC_ADMIN, _CAP_SETPCAP, _status

    status = _status()
    if (
        not request.paths_are_current()
        or Path.cwd() != request.cwd
        or status["NoNewPrivs"] != 1
        or status["CapEff"] != ((1 << _CAP_SYS_ADMIN) | (1 << _CAP_SETPCAP) | (1 << _CAP_MAC_ADMIN))
    ):
        raise ValueError("Workspace projection lacks its original native setup authority.")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mount.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_ulong,
        ctypes.c_char_p,
    ]
    libc.mount.restype = ctypes.c_int
    device = os.open(_FUSE_DEVICE, os.O_RDWR | os.O_CLOEXEC)
    read, write = os.pipe()
    worker = os.fork()
    if worker == 0:
        try:
            os.close(read)
            _check(libc.unshare(_CLONE_NEWNS))
            os.write(write, b"N")
            _drop_mount_authority(libc)
            keep = (device, registration, write)
            confine(keep)
            for fd in keep:
                os.set_inheritable(fd, True)
            app = Path(__file__).parents[4] / OUTPUT_VIEW_FILENAME
            os.execve(
                str(app),
                [
                    str(app),
                    str(request.workspace),
                    str(NATIVE_OUTPUT_PATH),
                    str(device),
                    str(registration),
                    str(write),
                    str(app.with_name(OUTPUT_LOCK_FILENAME)),
                    str(NATIVE_PUBLICATION_PATH),
                    str(NATIVE_PROJECTED_LINKS_PATH),
                    *names,
                ],
                {"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            )
        finally:
            os._exit(70)
    os.close(write)
    os.close(registration)
    try:
        try:
            _wait_marker(read, b"N", request.deadline)
            options = f"fd={device},rootmode=40000,user_id=0,group_id=0,default_permissions"
            _check(
                libc.mount(
                    b"loop-view",
                    os.fsencode(request.workspace),
                    b"fuse",
                    _MS_NOSUID_NODEV,
                    options.encode(),
                ),
            )
        finally:
            os.close(device)
        _drop_mount_authority(libc)
        # Prepare the original command confinement while the worker establishes its view.
        # The command cannot enter until the trusted readiness marker has been received.
        activate(read)
        _wait_marker(read, b"\x01", request.deadline)
        os.chdir(request.cwd)
        if Path.cwd() != request.cwd:
            raise ValueError("Projected working directory differs from the original request.")
    finally:
        os.close(read)
