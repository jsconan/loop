"""Keep bounded advisory state for Linux hardlink discovery."""

from __future__ import annotations

import json
import os
import stat
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Self
from uuid import uuid4

from .... import constants
from ....permissions.protection import DirectoryTopology
from ....utils.hashing import sha256_digest
from .host import native_runtime_directory

if TYPE_CHECKING:
    from ..contracts import SandboxRequest

_MAX_BYTES = 512 * 1024
_REVIEW_WITNESS_LIFETIME_NS = 900 * 1_000_000_000


class LinkWitness(NamedTuple):
    """Remember an advisory observation, including its original expiry basis."""

    path: Path
    state: tuple[int, int, int, int]
    observed_ns: int
    topology: DirectoryTopology = ()

    @classmethod
    def observe(cls, path: Path, details: os.stat_result, topology: DirectoryTopology = ()) -> Self:
        """Record the current metadata of one visible hardlink name.

        Args:
            path (Path): Visible name from the authorized view.
            details (os.stat_result): Metadata from the inventory for that name.
            topology (DirectoryTopology): Checked locations that determine visible membership.

        Returns:
            LinkWitness: A bounded non-authorizing observation.
        """
        return cls(
            path,
            (details.st_dev, details.st_ino, details.st_nlink, details.st_ctime_ns),
            time.monotonic_ns(),
            topology,
        )

    def matches(self, details: os.stat_result) -> bool:
        """Compare a live regular file against the original linked inode.

        Args:
            details (os.stat_result): Current no-follow metadata for the candidate name.

        Returns:
            bool: Whether its identity, link count, and change time still agree.
        """
        state = (details.st_dev, details.st_ino, details.st_nlink, details.st_ctime_ns)
        return stat.S_ISREG(details.st_mode) and details.st_nlink > 1 and state == self.state

    @property
    def fresh(self) -> bool:
        """Return whether the original observation is recent in the current boot.

        Returns:
            bool: Whether to consider this observation for a fresh scope review.
        """
        return 0 <= time.monotonic_ns() - self.observed_ns < _REVIEW_WITNESS_LIFETIME_NS

    def topology_is_current(self, roots: tuple[Path, ...]) -> bool:
        """Refuse cached permission advice after any relevant directory change.

        Args:
            roots (tuple[Path, ...]): Canonical data roots of the same review scope.

        Returns:
            bool: Whether all recorded directory identities and change times still match.
        """
        prefixes = tuple(f"{root}/" for root in roots)
        anchors = frozenset(map(str, roots))
        if not self.topology:
            return False
        try:
            for name, state in self.topology:
                if (
                    name not in anchors
                    and not name.startswith(prefixes)
                    or "/../" in name
                    or name.endswith("/..")
                ):
                    return False
                details = os.lstat(name)
                if not stat.S_ISDIR(details.st_mode) or state != (
                    details.st_dev,
                    details.st_ino,
                    details.st_mtime_ns,
                    details.st_ctime_ns,
                ):
                    return False
        except OSError, ValueError:
            return False
        return True


class AliasDirectoryHints:
    """Prioritize likely peer directories while verifying all evidence afresh.

    Args:
        descriptor (int): Borrowed descriptor for the protected hint storage directory.
        scope (list[str]): Exact workspace and account directories associated with the hints.
    """

    _descriptor: int
    _scope: list[str]
    _filename: str
    _witness_filename: str
    directories: frozenset[str]

    def __init__(self, descriptor: int, scope: list[str]) -> None:
        self._descriptor = descriptor
        self._scope = scope
        # A fixed number of slots retains hints when switching workspaces. The full scope still
        # has to match on read, so a collision only replaces an advisory entry.
        slot = sha256_digest(json.dumps(scope))[0]
        self._filename = f"hardlink-peer-directories-{slot}.json"
        witness_slot = sha256_digest(json.dumps(scope[:1]))[0]
        self._witness_filename = f"hardlink-review-witness-{witness_slot}.json"
        self.directories = frozenset()
        value = self._read(self._filename)
        if (
            isinstance(value, list)
            and len(value) == 2
            and value[0] == scope
            and isinstance(value[1], list)
            and all(isinstance(path, str) for path in value[1])
        ):
            self.directories = frozenset(value[1])

    @classmethod
    @contextmanager
    def open(
        cls,
        workspace: Path,
        sources: tuple[Path, ...],
    ) -> Generator[AliasDirectoryHints | None, None, None]:
        """Use a private per-user runtime cache when Linux supplies that directory.

        Args:
            workspace (Path): Physical workspace used for this command.
            sources (tuple[Path, ...]): Approved account metadata roots.

        Yields:
            AliasDirectoryHints | None: Advisory state bound to the workspace and sources.
        """
        with native_runtime_directory() as descriptor:
            yield (
                None
                if descriptor is None
                else cls(descriptor, [str(workspace), *map(str, sources)])
            )

    def _read(self, filename: str) -> object:
        """Read bounded advisory data without following links or waiting on special files."""
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            descriptor = os.open(filename, flags, dir_fd=self._descriptor)
            try:
                details = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(details.st_mode)
                    or details.st_uid != os.getuid()
                    or details.st_nlink != 1
                    or stat.S_IMODE(details.st_mode) != 0o600
                    or details.st_size > _MAX_BYTES
                ):
                    return None
                data = os.pread(descriptor, _MAX_BYTES + 1, 0)
            finally:
                os.close(descriptor)
            if len(data) <= _MAX_BYTES:
                return json.loads(data)
        except OSError, ValueError, TypeError, RecursionError:
            pass
        return None

    def store(self, directories: frozenset[str]) -> None:
        """Remember a successful search using atomic replacement in the private directory.

        Args:
            directories (frozenset[str]): Directories that supplied matching names and ancestors.
        """
        if not directories or directories == self.directories:
            return
        self._store(self._filename, [self._scope, sorted(directories)])

    def review_witness(self, view: str) -> LinkWitness | None:
        """Read a possible visible witness for optional metadata review.

        Args:
            view (str): Fingerprint of the current data and protection scope.

        Returns:
            LinkWitness | None: Candidate path and device, inode, link count and change time.
                The caller must check them against the live scoped name before offering review.
        """
        value = self._read(self._witness_filename)
        if (
            isinstance(value, list)
            and len(value) in (4, 5)
            and value[0] == view
            and isinstance(value[1], str)
            and isinstance(value[2], list)
            and len(value[2]) == 4
            and all(isinstance(item, int) and not isinstance(item, bool) for item in value[2])
            and isinstance(value[3], int)
            and not isinstance(value[3], bool)
        ):
            device, inode, count, changed = value[2]
            rows = value[4] if len(value) == 5 else []
            if not isinstance(rows, list) or not all(
                isinstance(row, list)
                and len(row) == 2
                and isinstance(row[0], str)
                and isinstance(row[1], list)
                and len(row[1]) == 4
                and all(isinstance(item, int) and not isinstance(item, bool) for item in row[1])
                for row in rows
            ):
                return None
            topology = tuple((name, tuple(state)) for name, state in rows)
            witness = LinkWitness(
                Path(value[1]),
                (device, inode, count, changed),
                value[3],
                topology,
            )
            if witness.fresh:
                return witness
        return None

    def store_review_witness(self, view: str, witness: LinkWitness) -> None:
        """Remember a visible file that previously needed optional metadata review.

        Args:
            view (str): Fingerprint of the checked data and protection scope.
            witness (LinkWitness): Original visible name and its checked physical metadata.
        """
        self._store(
            self._witness_filename,
            [view, str(witness.path), witness.state, witness.observed_ns, witness.topology],
        )

    def update_review_witness(self, view: str, witness: LinkWitness | None) -> None:
        """Reconcile a review hint with a fully closed native view.

        Args:
            view (str): Fingerprint of the currently verified data and protection scope.
            witness (LinkWitness | None): A visible name needing external metadata, or None
                when the verified view is self-contained.
        """
        previous = self.review_witness(view)
        if witness is None:
            if previous is not None:
                with suppress(OSError):
                    os.unlink(self._witness_filename, dir_fd=self._descriptor)
        elif (
            previous is None
            or previous.path != witness.path
            or previous.state != witness.state
            or previous.topology != witness.topology
            or witness.observed_ns - previous.observed_ns >= _REVIEW_WITNESS_LIFETIME_NS // 2
        ):
            self.store_review_witness(view, witness)

    def _store(self, filename: str, value: object) -> None:
        """Atomically replace bounded advisory state in the owner-only directory."""
        data = json.dumps(value, separators=(",", ":")).encode()
        if len(data) > _MAX_BYTES:
            return
        temporary = f".{uuid4().hex}"
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            descriptor = os.open(temporary, flags, 0o600, dir_fd=self._descriptor)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(data)
                os.replace(
                    temporary,
                    filename,
                    src_dir_fd=self._descriptor,
                    dst_dir_fd=self._descriptor,
                )
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(temporary, dir_fd=self._descriptor)
        except OSError:
            pass


def review_scope(request: SandboxRequest) -> str:
    """Identify the data and filename policy relevant to optional native metadata review.

    Args:
        request (SandboxRequest): Approved or proposed command with bound path protections.

    Returns:
        str: Stable scope fingerprint. Host protection outside the data roots has no effect.
    """
    workspace = request.workspace
    roots = frozenset((workspace, *request.read_roots, *request.write_roots))

    def in_view(path: Path) -> bool:
        """Keep protection that can change the visible data roots."""
        return any(path.is_relative_to(root) or root.is_relative_to(path) for root in roots)

    return sha256_digest(
        json.dumps(
            (
                str(workspace),
                sorted(map(str, roots)),
                sorted(str(path) for path in request.hard_denied_paths if in_view(path)),
                sorted(str(path) for path in request.protected_host_roots if in_view(path)),
                request.protected_instruction_names,
                request.git_create,
                workspace / constants.GIT_DIRECTORY in request.write_roots,
            ),
        ),
    )
