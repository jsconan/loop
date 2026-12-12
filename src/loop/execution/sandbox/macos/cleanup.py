"""Mediate removal of inert skill artifacts from approved macOS output trees."""

from __future__ import annotations

import errno
import hmac
import os
import secrets
import selectors
import socket
import stat
import struct
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import copy_context
from pathlib import Path
from unicodedata import normalize

from .... import constants
from ....permissions.protection import is_private_component, open_alias_directory
from ....telemetry import telemetry_audit
from ....utils import (
    find_project_root,
    has_extended_access_acl,
    is_path_ignored,
    open_selected_parent,
    read_ready,
)
from ..contracts import DirectoryIdentity, SandboxRequest

CLEANUP_SOCKET_NAME = "cleanup.sock"
CLEANUP_TOKEN_NAME = "cleanup.token"
CLEANUP_ENVIRONMENT_VARIABLE = "LOOP_NATIVE_OUTPUT_CLEANUP"
_TOKEN_BYTES = 32
_HEADER = struct.Struct("!32scQQQ")
_REQUEST_BYTES = _HEADER.size + 1024
_CONNECTION_SECONDS = 0.15
_CONNECTION_NS = 150_000_000
_IGNORE_FILE_BYTES = 64 * 1024
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _read_ignore(path: Path) -> str | None:
    """Read an ordinary ignore file without following its entries or aliases."""
    with open_selected_parent(path) as parent:
        try:
            descriptor = os.open(
                path.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=parent,
            )
        except FileNotFoundError:
            return None
        try:
            details = os.fstat(descriptor)
            if (
                not stat.S_ISREG(details.st_mode)
                or details.st_nlink != 1
                or details.st_uid not in {0, os.getuid()}
                or details.st_mode & constants.GROUP_AND_OTHER_WRITE_MODE_MASK
                or has_extended_access_acl(descriptor, ignore_darwin_denies=True)
            ):
                raise ValueError("An output declaration requires a trusted regular ignore file.")
            with os.fdopen(descriptor, "rb", closefd=False) as source:
                content = source.read(_IGNORE_FILE_BYTES + 1)
            if len(content) > _IGNORE_FILE_BYTES:
                raise ValueError("The output declaration exceeds the ignore-file budget.")
            current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if (details.st_dev, details.st_ino, details.st_ctime_ns) != (
                current.st_dev,
                current.st_ino,
                current.st_ctime_ns,
            ):
                raise ValueError("The ignore file changed while it was read.")
            return content.decode("utf-8")
        finally:
            os.close(descriptor)


def _clock_ns() -> int:
    """Use the same monotonic clock as the native cleanup client."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class OutputCleanup:
    """Bind ignored skill-shaped data to an approved workspace write scope.

    Args:
        request (SandboxRequest): Approved native request with its frozen filesystem policy.
        skill_directories (tuple[Path, ...]): Existing physical skill directories witnessed in
            the native census.
        control_aliases (tuple[Path, ...]): Workspace control links witnessed in the same census.
    """

    _request: SandboxRequest
    _scopes: dict[Path, DirectoryIdentity]
    _alias_targets: tuple[Path, ...]
    _protected_names: frozenset[str]
    _denied: tuple[Path, ...]
    _stopping: threading.Event
    _token: bytes

    def __init__(
        self,
        request: SandboxRequest,
        skill_directories: tuple[Path, ...],
        control_aliases: tuple[Path, ...] = (),
    ) -> None:
        self._request = request
        protection = request.protected_paths
        self._protected_names = frozenset(
            name.casefold()
            for name in (
                constants.GIT_DIRECTORY.name,
                constants.APP_DIRECTORY.name,
                *protection.files,
                *(
                    name
                    for name in request.protected_instruction_names
                    if name.casefold() != constants.DEFAULT_SKILL_FILENAME.casefold()
                ),
            )
        ) | {constants.DEFAULT_AGENTS_FILENAME.casefold()}
        self._denied = tuple(
            self._fold(path) for path in (*request.hard_denied_paths, *request.protected_host_roots)
        )
        self._scopes = {}
        self._alias_targets = ()
        self._stopping = threading.Event()
        self._token = secrets.token_bytes(_TOKEN_BYTES)
        outputs: dict[Path, DirectoryIdentity | None] = {}
        for directory in skill_directories:
            scope = directory.parents[1]
            if scope == request.workspace or not scope.is_relative_to(request.workspace):
                continue
            output = request.workspace / scope.relative_to(request.workspace).parts[0]
            if any(
                root.is_relative_to(output)
                and (root.is_relative_to(directory) or directory.is_relative_to(root))
                for root in request.read_roots
            ):
                continue
            try:
                if not self._permitted(directory):
                    continue
                if output not in outputs:
                    outputs[output] = None
                    if self._is_output(output):
                        outputs[output] = DirectoryIdentity.capture(output)
                if (identity := outputs[output]) is not None:
                    self._scopes[directory] = identity
            except OSError, ValueError:
                # Ambiguous ownership leaves the ordinary native guard in force.
                continue
        if self._scopes:
            try:
                data = {identity.path for identity in self._scopes.values()}
                self._alias_targets = tuple(
                    self._fold(path.resolve())
                    for path in control_aliases
                    if request.workspace / path.relative_to(request.workspace).parts[0] not in data
                )
            except OSError, RuntimeError, ValueError:
                self._scopes.clear()

    @staticmethod
    def _fold(path: Path) -> Path:
        """Conservatively treat case and Unicode-equivalent paths as the same on macOS."""
        return Path(normalize("NFD", os.fspath(path)).casefold())

    def _is_output(self, path: Path) -> bool:
        """Require a top-level output excluded by the repository's own discovery rules."""
        workspace = self._request.workspace
        return find_project_root(path) == workspace and is_path_ignored(
            path,
            root=workspace,
            read_ignore=_read_ignore,
        )

    def _permitted(self, path: Path, *, directory: bool = False) -> bool:
        """Preserve hard denials and independently protected control entries."""
        workspace = self._request.workspace
        parts = path.relative_to(workspace).parts
        folded = self._fold(path)
        return (
            any(path.is_relative_to(root) for root in self._request.write_roots)
            and not any(
                is_private_component(part) or part.casefold() in self._protected_names
                for part in parts
            )
            and not any(
                folded.is_relative_to(denied) or directory and denied.is_relative_to(folded)
                for denied in (*self._denied, *self._alias_targets)
            )
            and find_project_root(path.parent) == workspace
        )

    def __bool__(self) -> bool:
        """Report whether admission found any eligible output scopes."""
        return bool(self._scopes)

    def remove(
        self,
        path: Path,
        *,
        directory: bool,
        parent_identity: tuple[int, int] | None = None,
        live: Callable[[], bool] | None = None,
    ) -> None:
        """Remove one eligible single-link file or empty directory.

        Args:
            path (Path): Absolute requested name from the confined process.
            directory (bool): Whether the caller requested an empty-directory removal.
            parent_identity (tuple[int, int] | None): Client's bound parent device and inode.
            live (Callable[[], bool] | None): Whether the client is still awaiting a reply.

        Raises:
            PermissionError: The request is outside the bound data authority.
            OSError: The target cannot be removed with the requested operation.
        """
        workspace = self._request.workspace
        if not path.is_relative_to(workspace) or path == workspace or ".." in path.parts:
            raise PermissionError(errno.EACCES, "Removal requires a bound output path.")
        for skill_directory, output in self._scopes.items():
            if not path.is_relative_to(output.path) or not (
                path.is_relative_to(skill_directory)
                or directory
                and skill_directory.is_relative_to(path)
            ):
                continue
            if (
                not self._request.paths_are_current()
                or not output.is_current()
                or not self._is_output(output.path)
            ):
                break
            if self._permitted(path, directory=directory):
                self._remove_bound(path, output, directory, parent_identity, live)
                return
        raise PermissionError(errno.EACCES, "The selected name is outside cleanup authority.")

    def _remove_bound(
        self,
        path: Path,
        output: DirectoryIdentity,
        directory: bool,
        parent_identity: tuple[int, int] | None,
        live: Callable[[], bool] | None,
    ) -> None:
        """Bind the physical parent before removing a file or an empty directory."""
        with open_selected_parent(output.path) as parent:
            descriptor = os.open(output.path.name, _DIRECTORY_FLAGS, dir_fd=parent)
            try:
                details = os.fstat(descriptor)
                if (details.st_dev, details.st_ino) != (output.device, output.inode):
                    raise PermissionError(errno.EACCES, "The output root changed.")
                if path == output.path:
                    self._remove_entry(parent, path.name, directory, parent_identity, live)
                else:
                    relative = path.parent.relative_to(output.path)
                    with open_alias_directory(relative, _DIRECTORY_FLAGS, descriptor) as bound:
                        self._remove_entry(bound, path.name, directory, parent_identity, live)
            finally:
                os.close(descriptor)

    def _remove_entry(
        self,
        parent: int,
        name: str,
        directory: bool,
        parent_identity: tuple[int, int] | None,
        live: Callable[[], bool] | None,
    ) -> None:
        """Keep rename and file-type changes outside the removal service."""
        if parent_identity is not None:
            bound = os.fstat(parent)
            if (bound.st_dev, bound.st_ino) != parent_identity:
                raise PermissionError(errno.EACCES, "The requested parent directory changed.")
        details = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if self._stopping.is_set():
            raise PermissionError(errno.EACCES, "The cleanup scope has closed.")
        if live is not None and not live():
            raise TimeoutError(errno.ETIMEDOUT, "The cleanup request expired.")
        if directory and stat.S_ISDIR(details.st_mode):
            os.rmdir(name, dir_fd=parent)
        elif not directory and stat.S_ISREG(details.st_mode) and details.st_nlink == 1:
            os.unlink(name, dir_fd=parent)
        else:
            raise PermissionError(errno.EACCES, "The requested entry cannot be removed.")

    @contextmanager
    def listen(self, endpoint: Path) -> Generator[None]:
        """Own one attempt-local socket for bounded removal requests.

        Args:
            endpoint (Path): Fresh socket path in the attempt's protected assets.

        Yields:
            None: Requests are accepted for the duration of the context.
        """
        with endpoint.with_name(CLEANUP_TOKEN_NAME).open("xb") as token:
            os.fchmod(token.fileno(), 0o400)
            token.write(self._token)
        wake_reader, wake_writer = socket.socketpair()
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
            wake_reader,
            wake_writer,
            selectors.DefaultSelector() as selector,
        ):
            listener.bind(os.fspath(endpoint))
            listener.listen()
            listener.setblocking(False)
            selector.register(listener, selectors.EVENT_READ)
            selector.register(wake_reader, selectors.EVENT_READ)
            worker = threading.Thread(
                target=copy_context().run,
                args=(self._serve, listener, selector),
                daemon=True,
            )
            worker.start()
            try:
                yield
            finally:
                self._stopping.set()
                wake_writer.sendall(b"\0")
                worker.join(2 * _CONNECTION_SECONDS + 0.1)
                if worker.is_alive():
                    raise TimeoutError("The output cleanup service did not finish in time.")

    def _serve(self, listener: socket.socket, selector: selectors.BaseSelector) -> None:
        """Accept each bounded request while the attempt owns the cleanup socket."""
        while True:
            selector.select()
            if self._stopping.is_set():
                return
            try:
                client, _ = listener.accept()
            except BlockingIOError:
                continue
            with client:
                try:
                    deadline = _clock_ns() + _CONNECTION_NS
                    data = bytearray()
                    while len(data) < _REQUEST_BYTES:
                        remaining = deadline - _clock_ns()
                        if remaining <= 0:
                            raise TimeoutError("Cleanup request read expired.")
                        client.settimeout(remaining / 1e9)
                        part = client.recv(_REQUEST_BYTES - len(data))
                        if not part:
                            break
                        data.extend(part)
                    code = self._handle(data, client, deadline)
                    client.sendall(code.to_bytes(2, "big"))
                except OSError:
                    continue

    def _handle(self, data: bytearray, client: socket.socket, deadline: int) -> int:
        """Convert one fixed-size request to an errno without exposing host paths."""
        if len(data) != _REQUEST_BYTES:
            return errno.EINVAL
        token, operation, device, inode, client_deadline = _HEADER.unpack_from(data)
        if not hmac.compare_digest(self._token, token):
            return errno.EACCES
        path, terminator, _ = bytes(data[_HEADER.size :]).partition(b"\0")
        if operation not in {b"f", b"d"} or not terminator:
            return errno.EINVAL
        directory = operation == b"d"
        deadline = min(deadline, client_deadline)

        def live() -> bool:
            """Reject expiry, disconnects, and additional input before mutation."""
            return _clock_ns() < deadline and not read_ready((client,), 0)

        try:
            self.remove(
                Path(os.fsdecode(path)),
                directory=directory,
                parent_identity=(device, inode),
                live=live,
            )
        except OSError as error:
            return error.errno or errno.EACCES
        except RuntimeError, ValueError:
            return errno.EACCES
        telemetry_audit(
            "sandbox.output_cleanup",
            attempt_id=self._request.attempt_id,
            workspace_id=self._request.workspace_id,
            entry_type="directory" if directory else "file",
        )
        return 0
