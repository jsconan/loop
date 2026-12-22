"""Define protected workspace paths shared by permission and native policy."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import islice
from pathlib import Path
from threading import Event

from .. import constants
from ..utils.hashing import sha256_digest

PRIVATE_READ_COMPONENTS = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".config",
    constants.APP_DIRECTORY.as_posix(),
    "Library",
)
_PRIVATE_READ_FOLDED = frozenset(name.casefold() for name in PRIVATE_READ_COMPONENTS)
ENVIRONMENT_TEMPLATE_SUFFIXES = (".example", ".sample", ".template")
_UNSTABLE_INVENTORY = "Alias inventory did not stabilize before the preparation deadline."
_ALIAS_WALK_OPEN_DEPTH = 16
_DIRECTORY_CHECKPOINTS_IN_MEMORY = 16_384
_PARALLEL_MEMBERSHIP_MINIMUM_DIRECTORIES = 1024
_LINK_BATCH_MINIMUM_GROUPS = 512


def is_environment_value(name: str) -> bool:
    """Identify environment-value names while allowing named public templates.

    Args:
        name (str): One path component, without directory separators.

    Returns:
        bool: Whether the name has the built-in environment-value hard denial.
    """
    return _is_folded_environment_value(name.casefold())


def _is_folded_environment_value(folded: str) -> bool:
    """Classify a basename that has already been casefolded."""
    return folded == ".env" or (
        folded.startswith(".env.") and not folded.endswith(ENVIRONMENT_TEMPLATE_SUFFIXES)
    )


def is_private_component(name: str) -> bool:
    """Check one name for built-in private and environment-value protections.

    Args:
        name (str): One filesystem path component.

    Returns:
        bool: Whether the name has a built-in hard denial in ordinary data roots.
    """
    folded = name.casefold()
    return folded in _PRIVATE_READ_FOLDED or (
        folded.startswith(".") and _is_folded_environment_value(folded)
    )


def protected_environment_suffixes(words: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Partition private environment names by the trailing characters of public suffixes.

    Args:
        words (Iterable[str]): Template suffix words in the consumer's filename encoding.

    Yields:
        tuple[str, str]: A literal tail and excluded preceding characters. An empty
            exclusion denotes an exact tail.
    """
    tree: dict = {}
    for word in words:
        node = tree
        for character in reversed(word):
            node = node.setdefault(character, {})
        node["exact"] = True
        node["."] = {"stop": True}

    def tails(node: dict, suffix: str) -> Iterator[tuple[str, str]]:
        """Visit all endings outside the public-template suffixes."""
        if node.get("stop"):
            return
        if not node.get("exact"):
            yield suffix, ""
        children = sorted(key for key in node if key != "exact")
        yield suffix, "".join(children)
        for character in children:
            yield from tails(node[character], character + suffix)

    yield from tails(tree, "")


def validate_hard_denied_paths(paths: tuple[str, ...]) -> tuple[str, ...]:
    """Validate bounded exact path designations without interpreting glob syntax.

    Args:
        paths (tuple[str, ...]): Absolute file or directory names from trusted policy.

    Returns:
        tuple[str, ...]: Validated designations, including future paths.

    Raises:
        ValueError: A designation is relative, non-normalized, patterned or exceeds the limit.
    """
    if len(paths) > 256 or any(
        not Path(path).is_absolute()
        or Path(path).as_posix() != path
        or ".." in Path(path).parts
        or any(character in path for character in "\x00\n\r*?[]{}\\")
        for path in paths
    ):
        raise ValueError("Hard-denied paths require at most 256 normalized absolute exact paths.")
    return paths


def is_hard_resource(
    path: Path,
    *,
    workspace: Path | None,
    scratch: Path,
    scratch_data: bool = False,
) -> bool:
    """Classify built-in private data relative to the admitted host-data scope.

    Args:
        path (Path): Absolute candidate path.
        workspace (Path | None): Active workspace, or None when no workspace is selected.
        scratch (Path): Root of private session scratch.
        scratch_data (bool): Whether the session owner permits ordinary data at private names.

    Returns:
        bool: Whether a private component or environment-value name protects this resource.
    """
    if path.is_relative_to(scratch):
        if scratch_data:
            return False
        relative = path.relative_to(scratch)
    else:
        relative = (
            path.relative_to(workspace) if workspace and path.is_relative_to(workspace) else path
        )
    return any(is_private_component(part) for part in relative.parts)


type DirectoryTopology = tuple[tuple[str, tuple[int, int, int, int]], ...]


class IncompleteHardlinkAliases(ValueError):
    """Report an inode with names outside the inspected data view.

    Args:
        detail (str): Optional receiver guidance for resolving this refused admission.
        witness (tuple[Path, os.stat_result] | None): A known visible name for advisory
            capability discovery. The path is never part of the diagnostic text.
        topology (DirectoryTopology): Checked data directories needed to reuse the witness.
    """

    witness: tuple[Path, os.stat_result] | None
    topology: DirectoryTopology

    def __init__(
        self,
        detail: str = "",
        *,
        witness: tuple[Path, os.stat_result] | None = None,
        topology: DirectoryTopology = (),
    ) -> None:
        message = "Incomplete hardlink aliases in the permitted data view."
        super().__init__(f"{message} {detail}" if detail else message)
        self.witness = witness
        self.topology = topology


class _AliasInventoryChanged(ValueError):
    """Signal that a new snapshot is required within the same authority and deadline."""


@contextmanager
def open_alias_directory(path: Path, flags: int, parent: int | None = None) -> Iterator[int]:
    """Open a no-follow path from the filesystem root or a pinned admitted root.

    Args:
        path (Path): Approved canonical absolute directory, or normalized path below the parent.
        flags (int): Directory-open flags that include no-follow and close-on-exec.
        parent (int | None): Optional borrowed descriptor for the relative path.

    Yields:
        int: Pinned directory descriptor held for the context's lifetime.

    Raises:
        OSError: A required directory cannot be opened without following links.
    """
    search_flags = flags | getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    if parent is None:
        descriptor = os.open(path.anchor, search_flags)
        components = path.parts[1:]
    else:
        descriptor = os.dup(parent)
        components = path.parts
    try:
        for component in components:
            child = os.open(component, search_flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        directory = os.open(".", flags, dir_fd=descriptor)
        try:
            yield directory
        finally:
            os.close(directory)
    finally:
        os.close(descriptor)


def _inventory_state(details: os.stat_result) -> tuple[int, ...]:
    """Compare identity, authority and change metadata while ignoring access time."""
    return (
        details.st_dev,
        details.st_ino,
        details.st_mode,
        details.st_uid,
        details.st_gid,
        details.st_nlink,
        details.st_mtime_ns,
        details.st_ctime_ns,
    )


def _directory_fingerprint(entries: list[tuple[str, tuple[int, ...]]]) -> str:
    """Digest the policy-relevant membership independently of directory iteration order."""
    return sha256_digest(json.dumps(sorted(entries))) if entries else ""


def _has_unavailable_parent(path: str, unavailable: set[str]) -> bool:
    """Check canonical ancestors without allocating a Path for each ancestor of each entry."""
    while (boundary := path.rfind("/")) >= 0:
        path = path[:boundary]
        if (path or "/") in unavailable:
            return True
    return False


def _walk_alias_directories(visit: Callable[..., Generator], root: tuple) -> None:
    """Drive child visits without recursion or retaining a self-referencing closure."""
    pending = [visit(*root)]
    child_result = None
    try:
        while pending:
            try:
                arguments = pending[-1].send(child_result)
            except StopIteration as finished:
                pending.pop()
                child_result = finished.value
            else:
                pending.append(visit(*arguments))
                child_result = None
    finally:
        for directory in reversed(pending):
            directory.close()


@dataclass
class _LinkGroup:
    """Keep distinct inode names and flag observations that need another local read."""

    details: os.stat_result
    entries: dict[tuple[int, int, str], str]
    visible: int = 0
    mixed: bool = False

    def add(self, key: tuple[int, int, str], path: str) -> None:
        """Record one canonical spelling of a distinct physical entry."""
        if key in self.entries:
            raise ValueError("Alias inventory contains duplicate directory entries.")
        self.entries[key] = path


@dataclass(frozen=True)
class _DirectoryCheckpoint:
    """Record direct membership and its effect on the native path policy."""

    path: Path
    state: tuple[int, ...]
    fingerprint: str | None
    policy: str = ""
    recheck: bool = False
    generation: int = 0
    verified_move: bool = False

    def topology_entry(self) -> tuple[str, tuple[int, int, int, int]]:
        """Return the directory identity and timestamps needed by an advisory witness."""
        state = self.state
        return str(self.path), (state[0], state[1], state[6], state[7])


@dataclass(frozen=True)
class DirectoryOpening:
    """Keep one directory tree's opening evidence for a fresh closing check.

    Args:
        root (Path): Canonical root scanned under the same name guard as the next attempt.
        state (tuple[int, ...]): Directory authority at the opening traversal's root.
        records (tuple[_DirectoryCheckpoint, ...]): Complete directory checkpoints to recheck
            on each admission.
    """

    root: Path
    state: tuple[int, ...]
    records: tuple[_DirectoryCheckpoint, ...]

    def __post_init__(self) -> None:
        """Require fresh membership checks whenever this opening is reused."""
        records = tuple(replace(checkpoint, recheck=True) for checkpoint in self.records)
        object.__setattr__(self, "records", records)


class _DirectoryJournal:
    """Keep bounded checkpoints in memory and spill large inventories."""

    _connection: sqlite3.Connection
    _pending: dict[bytes, _DirectoryCheckpoint] | None
    _SELECT = (
        "SELECT path, state, fingerprint, policy, recheck, generation, "
        "verified_move FROM directories"
    )

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._pending = {}
        connection.execute("""
            CREATE TABLE directories (
                path BLOB PRIMARY KEY, parent BLOB NOT NULL, state TEXT NOT NULL,
                fingerprint TEXT, policy TEXT NOT NULL, recheck INTEGER NOT NULL,
                generation INTEGER NOT NULL, verified_move INTEGER NOT NULL
            )
        """)
        connection.execute("CREATE INDEX directory_parents ON directories(parent)")
        connection.execute("CREATE INDEX directory_generations ON directories(generation)")

    @staticmethod
    def _key(path: Path) -> bytes:
        """Preserve every filesystem spelling and make each subtree a byte-prefix range."""
        return os.fsencode(path).rstrip(b"/") + b"/"

    @staticmethod
    def _decode(row: tuple) -> _DirectoryCheckpoint:
        """Read one checkpoint using the original filesystem filename encoding."""
        path, state, fingerprint, policy, recheck, generation, verified_move = row
        return _DirectoryCheckpoint(
            Path(os.fsdecode(path)),
            tuple(json.loads(state)),
            fingerprint,
            policy,
            bool(recheck),
            generation,
            bool(verified_move),
        )

    def clear(self) -> None:
        """Discard all checkpoints before a complete fresh capture."""
        if self._pending is None:
            self._connection.execute("DELETE FROM directories")
        self._pending = {}

    def save(self, checkpoint: _DirectoryCheckpoint) -> None:
        """Store the latest observation of one directory."""
        if self._pending is not None:
            key = self._key(checkpoint.path)
            if len(self._pending) < _DIRECTORY_CHECKPOINTS_IN_MEMORY or key in self._pending:
                self._pending[key] = checkpoint
                return
        self._spill()
        self._store(checkpoint)

    def _spill(self) -> None:
        """Publish the buffered census to its private, indexed journal."""
        if self._pending is not None:
            for checkpoint in self._pending.values():
                self._store(checkpoint)
            self._pending = None

    def _store(self, checkpoint: _DirectoryCheckpoint) -> None:
        """Write one checkpoint to the indexed journal."""
        self._connection.execute(
            """INSERT INTO directories VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET state=excluded.state,
               fingerprint=excluded.fingerprint, policy=excluded.policy,
               recheck=excluded.recheck, generation=excluded.generation,
               verified_move=excluded.verified_move""",
            (
                self._key(checkpoint.path),
                self._key(checkpoint.path.parent),
                json.dumps(checkpoint.state),
                checkpoint.fingerprint,
                checkpoint.policy,
                checkpoint.recheck,
                checkpoint.generation,
                checkpoint.verified_move,
            ),
        )

    def get(self, path: Path) -> _DirectoryCheckpoint | None:
        """Retrieve the current proof of an exact directory."""
        if self._pending is not None:
            return self._pending.get(self._key(path))
        row = self._connection.execute(
            f"{self._SELECT} WHERE path=?",
            (self._key(path),),
        ).fetchone()
        return self._decode(row) if row is not None else None

    def children(self, path: Path) -> dict[Path, tuple[int, ...]]:
        """Read the witnessed immediate children in the admitted view."""
        key = self._key(path)
        if self._pending is not None:
            return {
                checkpoint.path: checkpoint.state[:5]
                for name, checkpoint in self._pending.items()
                if name.startswith(key)
                and name != key
                and b"/" not in name[len(key) : -1]
                and checkpoint.fingerprint is not None
            }
        rows = self._connection.execute(
            "SELECT path, state FROM directories "
            "WHERE parent=? AND path!=? AND fingerprint IS NOT NULL",
            (key, key),
        )
        return {Path(os.fsdecode(name)): tuple(json.loads(state))[:5] for name, state in rows}

    def records(
        self,
        generation: int | None = None,
        *,
        skip_generation: int | None = None,
        data_first: bool = False,
    ) -> Iterator[_DirectoryCheckpoint]:
        """Replay the current checkpoints that still need this verification pass."""
        if self._pending is not None:
            keys = sorted(self._pending)
            if data_first:
                keys.sort(key=lambda key: self._pending[key].fingerprint is None)
            for key in keys:
                checkpoint = self._pending[key]
                if generation is not None and (
                    checkpoint.generation != generation or checkpoint.verified_move
                ):
                    continue
                if skip_generation is None or checkpoint.generation != skip_generation:
                    yield checkpoint
            return
        order = "fingerprint IS NULL, path" if data_first else "path"
        if generation is not None:
            rows = self._connection.execute(
                f"{self._SELECT} WHERE generation=? AND verified_move=0 ORDER BY {order}",
                (generation,),
            )
        elif skip_generation is not None:
            rows = self._connection.execute(
                f"{self._SELECT} WHERE generation!=? ORDER BY {order}",
                (skip_generation,),
            )
        else:
            rows = self._connection.execute(f"{self._SELECT} ORDER BY {order}")
        for row in rows:
            yield self._decode(row)

    def parallel_records(self) -> tuple[_DirectoryCheckpoint, ...]:
        """Share an already buffered view without materializing the on-disk journal."""
        if self._pending is None or len(self._pending) < _PARALLEL_MEMBERSHIP_MINIMUM_DIRECTORIES:
            return ()
        return tuple(self.records())

    def opening_records(self) -> tuple[_DirectoryCheckpoint, ...] | None:
        """Keep cached opening evidence within the existing in-memory journal budget."""
        return tuple(self._pending.values()) if self._pending is not None else None

    @classmethod
    def _range(cls, path: Path) -> tuple[bytes, bytes]:
        """Bound the directory and all descendants in the bytewise path index."""
        key = cls._key(path)
        # A following ASCII digit bounds all keys starting with this trailing slash.
        return key, key[:-1] + b"0"

    def _has_policy_evidence(self, limits: tuple[bytes, bytes]) -> bool:
        """Keep path-sensitive policy and metadata-only evidence in its original scope."""
        return (
            self._connection.execute(
                "SELECT 1 FROM directories WHERE path>=? AND path<? "
                "AND (policy!='' OR fingerprint IS NULL) LIMIT 1",
                limits,
            ).fetchone()
            is not None
        )

    def descendants(self, path: Path) -> Iterator[_DirectoryCheckpoint]:
        """Read the subtree's stored descendants in parent-first order."""
        if self._pending is not None:
            key = self._key(path)
            for name in sorted(name for name in self._pending if name.startswith(key)):
                if name != key:
                    yield self._pending[name]
            return
        for row in self._connection.execute(
            f"{self._SELECT} WHERE path>? AND path<? ORDER BY path",
            self._range(path),
        ):
            yield self._decode(row)

    def discard(self, path: Path) -> bool:
        """Remove a subtree only when it has no policy or metadata-only evidence."""
        if self._pending is not None:
            keys = self._movable_keys(self._key(path))
            if keys is None:
                return False
            for key in keys:
                del self._pending[key]
            return True
        limits = self._range(path)
        if self._has_policy_evidence(limits):
            return False
        self._connection.execute("DELETE FROM directories WHERE path>=? AND path<?", limits)
        return True

    def relocate(self, path: Path, target: Path, state: tuple[int, ...], generation: int) -> bool:
        """Stage a policy-neutral subtree at a previously unrecorded sibling name."""
        if self._pending is not None:
            origin, destination = self._key(path), self._key(target)
            keys = self._movable_keys(origin)
            if keys is None or any(key.startswith(destination) for key in self._pending):
                return False
            for key in keys:
                checkpoint = self._pending.pop(key)
                moved = key != origin
                self._pending[destination + key[len(origin) :]] = replace(
                    checkpoint,
                    path=target / checkpoint.path.relative_to(path),
                    state=checkpoint.state if moved else state,
                    recheck=checkpoint.recheck or not moved,
                    generation=generation,
                    verified_move=moved,
                )
            return True
        limits = self._range(path)
        if (
            self._has_policy_evidence(limits)
            or self._connection.execute(
                "SELECT 1 FROM directories WHERE path>=? AND path<? LIMIT 1",
                self._range(target),
            ).fetchone()
            is not None
        ):
            return False
        old_key, new_key = limits[0], self._key(target)
        suffix_start = len(old_key) + 1
        self._connection.execute(
            """UPDATE directories SET
                   path=CAST(? || substr(path, ?) AS BLOB),
                   parent=CASE WHEN path=? THEN parent ELSE
                       CAST(? || substr(parent, ?) AS BLOB) END,
                   state=CASE WHEN path=? THEN ? ELSE state END,
                   recheck=recheck OR path=?, verified_move=path!=?, generation=?
               WHERE path>=? AND path<?""",
            (
                new_key,
                suffix_start,
                old_key,
                new_key,
                suffix_start,
                old_key,
                json.dumps(state),
                old_key,
                old_key,
                generation,
                *limits,
            ),
        )
        return True

    def _movable_keys(self, prefix: bytes) -> list[bytes] | None:
        """Find bounded subtree entries only when they have no path-sensitive evidence."""
        keys = []
        for key, checkpoint in self._pending.items():
            if key.startswith(prefix):
                if checkpoint.policy or checkpoint.fingerprint is None:
                    return None
                keys.append(key)
        return keys

    @contextmanager
    def edit(self) -> Iterator[None]:
        """Publish replacement checkpoints only when the repair accepts all evidence."""
        pending = self._pending.copy() if self._pending is not None else None
        self._connection.execute("SAVEPOINT repair")
        try:
            yield
        except BaseException:
            self._connection.execute("ROLLBACK TO repair")
            self._pending = pending
            raise
        finally:
            self._connection.execute("RELEASE repair")


@dataclass
class _DirectoryContents:
    """Pass one directory's checkpoint and child observations to the walker."""

    checkpoint: _DirectoryCheckpoint
    children: dict[Path, os.stat_result]
    missing: bool


@dataclass
class _Census:
    """Collect visible alias and directory evidence for one capture or staged repair."""

    generation: int = 0
    first_link_only: bool = False
    omitted_files: bool = False
    groups: dict[tuple[int, int], _LinkGroup] = field(default_factory=dict)
    unwitnessed: set[Path] = field(default_factory=set)
    refreshed: set[Path] = field(default_factory=set)
    retired: set[Path] = field(default_factory=set)
    renamed: dict[Path, Path] = field(default_factory=dict)
    verified_moves: set[tuple[Path, tuple[int, ...]]] = field(default_factory=set)

    def covers(self, path: Path) -> bool:
        """Check whether an old file observation was replaced by the repair."""
        return path.parent in self.refreshed or any(
            path.is_relative_to(root) for root in self.retired
        )

    def current_path(self, path: Path) -> Path:
        """Translate a path through the staged same-parent relocations."""
        for source, target in self.renamed.items():
            if path.is_relative_to(source):
                path = target / path.relative_to(source)
        return path

    def original_path(self, path: Path) -> Path:
        """Address a retry against the original index after rollback."""
        for source, target in reversed(self.renamed.items()):
            if path.is_relative_to(target):
                path = source / path.relative_to(target)
            elif path.is_relative_to(source):
                # The old name now denotes a replacement with no checkpoint to roll back to.
                path = source.parent
        return path


class _RepairPending(Exception):
    """Defer a repair until the affected directory and alias evidence can be read together."""

    paths: set[Path]

    def __init__(self, paths: set[Path]) -> None:
        super().__init__("Alias inventory requires additional local verification.")
        self.paths = paths


type DirectoryEntries = list[tuple[str, int, bool]]
type DirectoryMembership = list[tuple[str, tuple[int, ...]]]
type DirectoryMembershipReader = Callable[[Path, int, os.stat_result], DirectoryMembership | None]
type LinkWitnessBatch = list[tuple[tuple[int, ...], tuple[str, ...]]]
type LinkBatchVerifier = Callable[[LinkWitnessBatch, float], bool]


class HardlinkInventory:
    """Gather and verify bounded, attempt-local evidence for a permitted filesystem view.

    Args:
        deadline (float): Absolute monotonic deadline for traversal and verification.
        scratch (Path | None): Bound scratch root that must retain its initial identity.
        directories (_DirectoryJournal): Private index of directory checkpoints.
        guarded_entry (Callable[[Path, str], bool] | None): Pure predicate taking a parent and
            entry name that may introduce a native policy boundary.
        reusable_rename (Callable[[Path, Path], bool] | None): Policy approval for relocating
            an ordinary subtree between two sibling names.
        directory_entries (Callable[[int, os.stat_result], DirectoryEntries | None] | None):
            Native reader of names, physical inode numbers and ordinary single-link indicators.
            It must be thread-safe when used with a native closing reader.
        defer_regular_metadata (bool): Read ordinary regular file metadata during the closing
            check first. Repair ordinary topology locally. Alias or changed policy evidence
            requires a complete opening capture.
        closing_membership (DirectoryMembershipReader | None): Complete retained entry evidence
            from a thread-safe native batch reader. None selects the ordinary closing walk.
        closing_links (LinkBatchVerifier | None): Native verifier for large sets of exact link
            names and metadata. An inconclusive batch requires the ordinary closing walk.
    """

    _deadline: float
    _scratch: Path | None
    _scratch_identity: tuple[int, ...] | None
    _directories: _DirectoryJournal
    _guarded_entry: Callable[[Path, str], bool] | None
    _reusable_rename: Callable[[Path, Path], bool] | None
    _directory_entries: Callable[[int, os.stat_result], DirectoryEntries | None] | None
    _defer_regular_metadata: bool
    _closing_membership: DirectoryMembershipReader | None
    _closing_links: LinkBatchVerifier | None
    _roots: dict[Path, tuple[int, ...]]
    _saw_scratch: bool
    _census: _Census
    _generation: int
    _reused_roots: set[Path]

    _FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC

    def __init__(
        self,
        deadline: float,
        scratch: Path | None,
        directories: _DirectoryJournal,
        guarded_entry: Callable[[Path, str], bool] | None,
        reusable_rename: Callable[[Path, Path], bool] | None,
        directory_entries: Callable[[int, os.stat_result], DirectoryEntries | None] | None = None,
        defer_regular_metadata: bool = False,
        closing_membership: DirectoryMembershipReader | None = None,
        closing_links: LinkBatchVerifier | None = None,
    ) -> None:
        self._deadline = deadline
        self._scratch = scratch
        self._scratch_identity = (
            _inventory_state(scratch.lstat())[:5] if scratch is not None else None
        )
        self._directories = directories
        self._guarded_entry = guarded_entry
        self._reusable_rename = reusable_rename
        self._directory_entries = directory_entries
        self._defer_regular_metadata = defer_regular_metadata
        self._closing_membership = closing_membership
        self._closing_links = closing_links
        self._roots = {}
        self._saw_scratch = False
        self._census = _Census()
        self._generation = 0
        self._reused_roots = set()

    @classmethod
    @contextmanager
    def open(
        cls,
        deadline: float,
        scratch: Path | None = None,
        *,
        guarded_entry: Callable[[Path, str], bool] | None = None,
        reusable_rename: Callable[[Path, Path], bool] | None = None,
        directory_entries: Callable[[int, os.stat_result], DirectoryEntries | None] | None = None,
        defer_regular_metadata: bool = False,
        closing_membership: DirectoryMembershipReader | None = None,
        closing_links: LinkBatchVerifier | None = None,
    ) -> Iterator[HardlinkInventory]:
        """Own an inventory and its directory journal for one preparation scope.

        Args:
            deadline (float): Absolute monotonic deadline shared by each capture.
            scratch (Path | None): Bound scratch directory required in the captured view.
            guarded_entry (Callable[[Path, str], bool] | None): Pure predicate taking a parent
                and entry name that may introduce a native policy boundary.
            reusable_rename (Callable[[Path, Path], bool] | None): Policy approval for relocating
                an ordinary subtree between two sibling names. With a name guard and no rename
                predicate, a new spelling requires a fresh walk.
            directory_entries (Callable[[int, os.stat_result], DirectoryEntries | None] | None):
                Reader of physical names and ordinary single-link evidence for the same directory.
                It must be thread-safe when used with a native closing reader.
            defer_regular_metadata (bool): Read ordinary regular files during the closing check
                first. Repair ordinary topology locally, or restart if alias or policy
                evidence differs.
            closing_membership (DirectoryMembershipReader | None): Complete native entry evidence
                from a thread-safe reader, with None requiring the ordinary reader.
            closing_links (LinkBatchVerifier | None): Exact native verification of large link
                sets. The verifier may return False to request ordinary closing and repair.

        Yields:
            HardlinkInventory: A scanner with a private temporary checkpoint index.

        Raises:
            OSError: The bound scratch metadata or checkpoint storage is unavailable.
        """
        try:
            # An empty SQLite filename gives this connection a private, spillable database.
            with closing(sqlite3.connect("", autocommit=False)) as connection:
                yield cls(
                    deadline,
                    scratch,
                    _DirectoryJournal(connection),
                    guarded_entry,
                    reusable_rename,
                    directory_entries,
                    defer_regular_metadata,
                    closing_membership,
                    closing_links,
                )
        except sqlite3.Error as error:
            raise OSError("Alias inventory checkpoint storage is unavailable.") from error

    def _check_deadline(self) -> None:
        """Bound both admitted traversal and metadata-only discovery."""
        if time.monotonic() >= self._deadline:
            raise TimeoutError("Alias inventory deadline expired.")

    def _read_directory(
        self,
        directory: Path,
        descriptor: int,
        before: os.stat_result,
        census: _Census | None = None,
        observe: Callable[[Path, str, os.stat_result], None] | None = None,
    ) -> _DirectoryContents:
        """Observe immediate children, guarded names and regular inodes without following links."""
        children = {}
        retained = []
        policy = []
        singles = missing = False
        guard = self._guarded_entry
        opening = census is not None
        first_link_only = opening and census.first_link_only
        candidate = next(iter(census.groups), None) if first_link_only else None
        only_advisory = candidate is not None
        if only_advisory:
            census.omitted_files = True
        defer = census is not None and not census.generation and self._defer_regular_metadata
        reader = self._directory_entries
        native = reader(descriptor, before) if reader is not None and not defer else None
        prefix = str(directory).rstrip("/") + "/"
        source = os.scandir(descriptor) if native is None else nullcontext(native)
        with source as entries:
            for entry in entries:
                self._check_deadline()
                if native is None:
                    name, inode, single = entry.name, None, False
                else:
                    name, inode, single = entry
                named = guard is not None and guard(directory, name)
                if (
                    candidate is not None
                    and native is None
                    and not named
                    and entry.is_file(follow_symlinks=False)
                    and (before.st_dev, entry.inode()) != candidate
                ):
                    census.omitted_files = True
                    singles = True
                    continue
                if not named and (single or (defer and entry.is_file(follow_symlinks=False))):
                    singles = opening
                    continue
                try:
                    details = (
                        entry.stat(follow_symlinks=False)
                        if native is None
                        else os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    )
                except FileNotFoundError:
                    missing = True
                    continue
                child = stat.S_ISDIR(details.st_mode)
                regular = stat.S_ISREG(details.st_mode)
                guarded = not (child or regular) or named
                linked = regular and details.st_nlink > 1
                if not only_advisory and (child or guarded or details.st_nlink != 1):
                    # A child's contents and timestamps belong to its own checkpoint.
                    entry_state = _inventory_state(details)[: 5 if child else 6]
                    retained.append((name, entry_state))
                    if guarded and opening:
                        policy.append((name, entry_state))
                if child:
                    if opening:
                        children[Path(prefix + name)] = details
                    continue
                if guarded or linked:
                    if observe is not None:
                        observe(directory, name, details)
                    if linked and census is not None:
                        if inode is None:
                            inode = entry.inode()
                        identity = (details.st_dev, details.st_ino)
                        if identity != (before.st_dev, inode):
                            raise ValueError("Alias inventory requires physical directory entries.")
                        if candidate is None or identity == candidate:
                            self._record(census, prefix + name, name, details, before)
                            if first_link_only:
                                candidate = identity
                        else:
                            census.omitted_files = True
                if opening and regular and not linked:
                    singles = True
        checkpoint = _DirectoryCheckpoint(
            directory,
            _inventory_state(before),
            _directory_fingerprint(retained),
            _directory_fingerprint(policy),
            singles or missing,
            census.generation if census is not None else 0,
        )
        return _DirectoryContents(checkpoint, children, missing)

    def capture(
        self,
        snapshot: Callable[[], None],
        *,
        verify_at_binding: Callable[[str], bool] | None = None,
    ) -> None:
        """Retry a full capture and its policy observations within the original deadline.

        Args:
            snapshot (Callable[[], None]): Rebuild the scan and any per-pass classification or
                approved peer lookup. It must not launch commands or commit external effects.
            verify_at_binding (Callable[[str], bool] | None): Select visible file names that
                the caller will verify against the exact captured state when pinning read-only
                mounts. External peer identity and all directory checks remain mandatory here.

        Raises:
            ValueError: A bound directory or physical entry is unsafe or ambiguous.
            TimeoutError: Preparation reaches the original deadline.
            OSError: Required filesystem metadata or the private spool is unavailable.
        """
        changed = False
        try:
            while True:
                self._check_deadline()
                try:
                    snapshot()
                    self.verify(verify_at_binding=verify_at_binding)
                except (
                    _AliasInventoryChanged,
                    FileNotFoundError,
                ):
                    changed = True
                else:
                    return
        except TimeoutError as error:
            if changed:
                raise TimeoutError(_UNSTABLE_INVENTORY) from error
            raise

    def _record(
        self,
        census: _Census,
        path: str,
        name: str,
        details: os.stat_result,
        parent: os.stat_result,
    ) -> None:
        """Record one admitted physical entry against its inode's common evidence."""
        identity = details.st_dev, details.st_ino
        group = census.groups.get(identity)
        if group is None:
            group = census.groups[identity] = _LinkGroup(details, {})
        elif group.details is not details and _inventory_state(group.details) != _inventory_state(
            details,
        ):
            group.mixed = True
        key = parent.st_dev, parent.st_ino, name
        group.add(key, path)
        group.visible += 1

    @contextmanager
    def _open_scan_root(self, root: Path) -> Iterator[int]:
        """Reopen a repair root through its bound admission root without following links."""
        admitted = next((path for path in self._roots if root.is_relative_to(path)), root)
        descriptor = os.open(admitted, self._FLAGS)
        try:
            if admitted == root:
                yield descriptor
            else:
                current = _inventory_state(os.fstat(descriptor))
                self._check_directory_authority(admitted, self._roots[admitted], current)
                with open_alias_directory(
                    root.relative_to(admitted),
                    self._FLAGS,
                    descriptor,
                ) as fd:
                    yield fd
        finally:
            os.close(descriptor)

    def scan(
        self,
        roots: tuple[Path, ...],
        observe: Callable[[Path, Path, str, os.stat_result], None] | None = None,
        *,
        first_link_only: bool = False,
        openings: Mapping[Path, DirectoryOpening] | None = None,
    ) -> bool:
        """Replace the current data view in one no-follow, depth-first walk.

        Args:
            roots (tuple[Path, ...]): Canonical admitted directories. Overlaps are traversed once.
            observe (Callable[[Path, Path, str, os.stat_result], None] | None): Optional observer
                receiving the traversal root, parent, entry name and no-follow stat for each
                directory, guarded name, multiply linked file, and special entry. Guard all names
                that influence policy at open. Use the final groups for hardlink peer decisions.
            first_link_only (bool): For permission advice, observe only aliases of the first
                multiply linked inode once found. Use a full scan for admission.
            openings (Mapping[Path, DirectoryOpening] | None): Previously scanned roots with
                the same name guard. Their complete membership is checked before use.

        Returns:
            bool: Whether the scan observed all files needed by a complete inventory.

        Raises:
            ValueError: A root or physical entry is unsafe or changed.
            TimeoutError: The shared deadline expires.
            OSError: A required directory or entry cannot be inspected.
        """
        selected = []
        for root in sorted(set(roots), key=lambda path: (len(path.parts), str(path))):
            if not root.is_absolute() or root.resolve(strict=True) != root:
                raise ValueError("Alias inventory requires canonical absolute roots.")
            if not any(root.is_relative_to(parent) for parent in selected):
                selected.append(root)
        self._directories.clear()
        self._saw_scratch = False
        self._reused_roots.clear()
        self._census = _Census(first_link_only=first_link_only)
        for root in selected:
            opening = openings.get(root) if openings is not None and not first_link_only else None
            if opening is not None and self._restore_opening(root, opening):
                continue
            self._walk(root, self._census, partial(observe, root) if observe is not None else None)
        return not self._census.omitted_files

    def directory_opening(self, root: Path) -> DirectoryOpening | None:
        """Export only a bounded opening of a root whose file link counts were read.

        Args:
            root (Path): The sole canonical root inspected by this inventory.

        Returns:
            DirectoryOpening | None: Opening evidence without link groups or unsettled entries.
        """
        if (
            self._defer_regular_metadata
            or self._reused_roots
            or self._census.omitted_files
            or self._census.groups
            or self._census.unwitnessed
            or len(self._roots) != 1
            or root not in self._roots
            or (records := self._directories.opening_records()) is None
        ):
            return None
        return DirectoryOpening(root, self._roots[root], records)

    def _restore_opening(self, root: Path, opening: DirectoryOpening) -> bool:
        """Adopt a matching root as a hint and require fresh complete membership."""
        if (
            opening.root != root
            or self._scratch is not None
            and self._scratch.is_relative_to(root)
            or _inventory_state(root.lstat())[:5] != opening.state
            or root in self._roots
            and self._roots[root] != opening.state
        ):
            return False
        self._roots[root] = opening.state
        for checkpoint in opening.records:
            self._directories.save(checkpoint)
        self._reused_roots.add(root)
        return True

    def _walk(
        self,
        root: Path,
        census: _Census,
        observe: Callable[[Path, str, os.stat_result], None] | None = None,
    ) -> None:
        """Walk an admitted root or a staged repair using the same metadata reader."""

        def visit(directory, base, expected=None, parent=None, depth=0):
            """Checkpoint a directory, borrowing a pinned parent while depth is bounded."""
            with ExitStack() as owner:
                try:
                    if expected is None:
                        descriptor = base
                    elif parent is None:
                        descriptor = owner.enter_context(
                            open_alias_directory(directory.relative_to(root), self._FLAGS, base),
                        )
                    else:
                        descriptor = os.open(directory.name, self._FLAGS, dir_fd=parent)
                        owner.callback(os.close, descriptor)
                    before = os.fstat(descriptor)
                    # The pinned parent already witnessed ordinary children by name and inode.
                    # Closing verification still checks their canonical paths after traversal.
                    matched = expected is not None and os.path.samestat(before, expected)
                    if (parent is None or not matched) and not os.path.samestat(
                        before,
                        directory.lstat(),
                    ):
                        raise ValueError("Alias inventory directory changed.")
                except (
                    FileNotFoundError,
                    NotADirectoryError,
                ):
                    if expected is None:
                        raise
                    census.unwitnessed.add(directory.parent)
                    return
                if expected is not None and not matched:
                    census.unwitnessed.add(directory.parent)
                    return
                authority = _inventory_state(before)[:5]
                if directory == self._scratch:
                    if authority != self._scratch_identity:
                        raise ValueError("Alias inventory scratch identity changed.")
                    self._saw_scratch = True
                if directory == root and not census.generation:
                    self._roots.setdefault(root, authority)
                if directory in self._roots and self._roots[directory] != authority:
                    raise ValueError("Alias inventory directory changed.")
                contents = self._read_directory(directory, descriptor, before, census, observe)
                if census.generation:
                    self._retain_children(census, contents, descriptor)
                child_parent = descriptor if depth < _ALIAS_WALK_OPEN_DEPTH else None
                if child_parent is None:
                    owner.close()
                for path, details in contents.children.items():
                    self._check_deadline()
                    if observe is not None:
                        observe(directory, path.name, details)
                    yield path, base, details, child_parent, depth + 1
            self._directories.save(contents.checkpoint)

        self._check_deadline()
        with self._open_scan_root(root) as descriptor:
            _walk_alias_directories(visit, (root, descriptor))

    def _retain_children(
        self,
        census: _Census,
        contents: _DirectoryContents,
        descriptor: int,
    ) -> None:
        """Retain witnessed children and stage new names only for unambiguous directory moves."""
        current = contents.checkpoint
        previous = self._directories.get(current.path)
        if previous is not None and previous.state[:5] != current.state[:5]:
            raise _RepairPending({current.path.parent})
        if (previous.policy if previous is not None else "") != current.policy:
            raise _AliasInventoryChanged("Alias inventory requires fresh path classification.")
        if previous is not None:
            census.refreshed.add(current.path)
        previous_children = self._directories.children(current.path)
        previous_count = Counter(previous_children.values())
        current_count = Counter(
            _inventory_state(details)[:5] for details in contents.children.values()
        )
        destinations = {
            _inventory_state(details)[:5]: path
            for path, details in contents.children.items()
            if path not in previous_children
        }
        for child, authority in previous_children.items():
            self._check_deadline()
            details = contents.children.get(child)
            if details is not None and _inventory_state(details)[:5] == authority:
                del contents.children[child]
                continue
            target = destinations.get(authority)
            if (
                target is not None
                and previous_count[authority] == current_count[authority] == 1
                and self._rename_allowed(child, target)
                and self._verify_moved(census, child, target, descriptor, authority)
                and self._directories.relocate(
                    child,
                    target,
                    _inventory_state(contents.children[target]),
                    census.generation,
                )
            ):
                census.renamed[child] = target
                del contents.children[target]
                continue
            if (
                self._scratch is not None
                and self._scratch.is_relative_to(child)
                or not self._directories.discard(child)
            ):
                raise _AliasInventoryChanged("Alias inventory requires fresh path classification.")
            census.retired.add(child)

    def _verify_moved(
        self,
        census: _Census,
        source: Path,
        target: Path,
        parent: int,
        authority: tuple[int, ...],
    ) -> bool:
        """Verify the descendants through an inode handle while the sibling name can move."""
        witness = census.original_path(source), authority
        if witness in census.verified_moves:
            return True
        try:
            descriptor = os.open(target.name, self._FLAGS, dir_fd=parent)
        except (FileNotFoundError, NotADirectoryError) as error:
            raise _RepairPending({target.parent}) from error
        try:
            if _inventory_state(os.fstat(descriptor))[:5] != authority:
                raise _RepairPending({target.parent})
            if not self._verify_descendants(source, descriptor):
                return False
        finally:
            os.close(descriptor)
        census.verified_moves.add(witness)
        return True

    def _verify_descendants(self, root: Path, descriptor: int) -> bool:
        """Recheck ordinary descendant evidence without reopening the moving root by name."""
        anchor = root, descriptor
        try:
            for checkpoint in self._directories.descendants(root):
                self._check_deadline()
                path, state = checkpoint.path, checkpoint.state
                current = _inventory_state(self._checkpoint_stat(path, anchor))
                if checkpoint.fingerprint is None or checkpoint.policy or state[:5] != current[:5]:
                    return False
                if (state != current or checkpoint.recheck) and not self._verify_directory_entries(
                    path,
                    state,
                    checkpoint.fingerprint,
                    anchor=anchor,
                ):
                    return False
        except (
            FileNotFoundError,
            NotADirectoryError,
            _AliasInventoryChanged,
        ):
            return False
        return True

    def _close_renames(self, census: _Census) -> set[Path]:
        """Recheck relocated evidence after closing unrelated directories in the view."""
        changed = set()
        for target in census.renamed.values():
            self._check_deadline()
            checkpoint = self._directories.get(target)
            assert checkpoint is not None
            try:
                with self._open_scan_root(target) as descriptor:
                    if _inventory_state(os.fstat(descriptor))[:5] != checkpoint.state[:5]:
                        changed.add(target.parent)
                    elif not self._verify_descendants(target, descriptor):
                        raise _AliasInventoryChanged(
                            "Alias inventory requires fresh path classification.",
                        )
            except (
                FileNotFoundError,
                NotADirectoryError,
            ):
                changed.add(target.parent)
        return changed

    def _rename_allowed(self, source: Path, target: Path) -> bool:
        """Keep bound directories fixed and require approval for a different policy spelling."""
        if self._scratch is not None and any(
            self._scratch.is_relative_to(path) for path in (source, target)
        ):
            return False
        return (
            self._reusable_rename(source, target)
            if self._reusable_rename is not None
            else self._guarded_entry is None
        )

    def search(
        self,
        sources: tuple[Path, ...],
        denied_peer: Callable[[str, os.stat_result, bool], bool] | None = None,
        *,
        qualify_directory: Callable[[str, int, os.stat_result], bool] | None = None,
        relevant: Callable[[str], bool] | None = None,
        directories: frozenset[str] | None = None,
    ) -> frozenset[str]:
        """Find missing names by metadata, keeping only matching entries and their ancestry.

        Try directory hints first. If they do not supply all required names, discard their
        tentative metadata and search the approved sources, starting near the admitted view.
        Keep the opening data census for either search. A physical regular-file entry can use
        its visible inode's expected metadata for discovery. Closing verification still checks
        every retained peer name and the directories that supplied it.

        Args:
            sources (tuple[Path, ...]): Approved canonical source directories.
            denied_peer (Callable[[str, os.stat_result, bool], bool] | None): Additional path
                and mount exclusions using the canonical spelling, pinned traversal metadata
                and whether the traversal is starting at an approved source root.
            qualify_directory (Callable[[str, int, os.stat_result], bool] | None): Check the
                canonical spelling and opened directory's authority before reading its entries.
            relevant (Callable[[str], bool] | None): Select visible names that need a complete
                group. Defaults to all visible names.
            directories (frozenset[str] | None): Optional priority directories and their
                ancestors within the approved sources.

        Returns:
            frozenset[str]: Directories that supplied matching names, including their ancestors.

        Raises:
            ValueError: A source or matching entry changes or is ambiguous.
            TimeoutError: The shared deadline expires.
            OSError: A required directory or matching entry cannot be inspected.
        """
        needed = {
            identity: group
            for identity, group in self._census.groups.items()
            if not group.mixed
            and len(group.entries) != group.details.st_nlink
            and (relevant is None or any(relevant(path) for path in group.entries.values()))
        }
        found: set[str] = set()
        admitted = set()
        for checkpoint in self._directories.records():
            self._check_deadline()
            admitted.add(checkpoint.state[:2])
        hints = directories or None
        missing = needed.copy() if hints else needed
        seen = admitted.copy() if hints else admitted
        nearby = {str(parent) for root in self._roots for parent in root.parents}
        tentative_entries = []
        tentative_directories = []

        def visit(root, directory, base, expected, parent=None, depth=0):
            """Walk approved sources using a bounded chain of pinned parents."""
            children = []
            matched = False
            with ExitStack() as owner:
                if directory == root:
                    descriptor = base
                else:
                    try:
                        if parent is None:
                            descriptor = owner.enter_context(
                                open_alias_directory(
                                    Path(directory[len(root.rstrip("/")) + 1 :]),
                                    self._FLAGS,
                                    base,
                                ),
                            )
                        else:
                            descriptor = os.open(
                                directory.rsplit("/", 1)[1],
                                self._FLAGS,
                                dir_fd=parent,
                            )
                            owner.callback(os.close, descriptor)
                    except PermissionError:
                        # Unreadable optional branches supply no names. Every link still
                        # needs a witness before the group can be admitted.
                        return False
                before = os.fstat(descriptor)
                state = _inventory_state(before)
                # The parent's entry establishes directory authority. Contents are observed
                # from the pinned directory and closed against that later observation.
                if state[:5] != _inventory_state(expected)[:5]:
                    raise _AliasInventoryChanged("Alias inventory directory changed.")
                key = before.st_dev, before.st_ino
                if key in seen or (
                    qualify_directory is not None
                    and not qualify_directory(directory, descriptor, before)
                ):
                    return False
                seen.add(key)
                prefix = directory.rstrip("/") + "/"
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        self._check_deadline()
                        identity = before.st_dev, entry.inode()
                        group = missing.get(identity)
                        if group is None and not entry.is_dir(follow_symlinks=False):
                            continue
                        if is_private_component(entry.name):
                            continue
                        path = prefix + entry.name
                        if group is None and hints is not None and path not in hints:
                            continue
                        if group is not None:
                            # The directory entry supplies a physical inode number. Its live
                            # metadata and name must still pass the shared closing check.
                            details = group.details
                            if denied_peer is not None and denied_peer(path, details, False):
                                continue
                            entry_key = (*key, entry.name)
                            group.add(entry_key, path)
                            if hints is not None:
                                tentative_entries.append((group, entry_key))
                            matched = True
                            if len(group.entries) == details.st_nlink:
                                del missing[identity]
                        else:
                            details = entry.stat(follow_symlinks=False)
                            if (details.st_dev, details.st_ino) == identity and stat.S_ISDIR(
                                details.st_mode,
                            ):
                                children.append((path, details))
                        if not missing:
                            break
                child_parent = descriptor if depth < _ALIAS_WALK_OPEN_DEPTH else None
                if child_parent is None:
                    owner.close()
                if hints is None and directory in nearby:
                    children.sort(key=lambda child: child[0] not in nearby)
                for path, details in children:
                    self._check_deadline()
                    if not missing:
                        break
                    if denied_peer is None or not denied_peer(path, details, False):
                        matched |= yield root, path, base, details, child_parent, depth + 1
            if matched:
                checkpoint = _DirectoryCheckpoint(Path(directory), state, None)
                if hints is None:
                    self._directories.save(checkpoint)
                else:
                    tentative_directories.append(checkpoint)
                found.add(directory)
            else:
                seen.remove(key)
            return matched

        def search_sources() -> None:
            """Walk current account roots without reopening the admitted data roots."""
            for directory in sources:
                if not missing:
                    break
                self._check_deadline()
                if not directory.is_absolute() or ".." in directory.parts:
                    raise ValueError("Alias inventory requires canonical absolute sources.")
                if any(is_private_component(part) for part in directory.parts):
                    continue
                with open_alias_directory(directory, self._FLAGS) as descriptor:
                    details = os.fstat(descriptor)
                    spelling = str(directory)
                    if denied_peer is None or not denied_peer(spelling, details, True):
                        _walk_alias_directories(visit, (spelling, spelling, descriptor, details))

        search_sources()
        if hints is not None:
            if missing:
                for group, key in tentative_entries:
                    self._check_deadline()
                    del group.entries[key]
                found.clear()
                hints, missing, seen = None, needed, admitted
                search_sources()
            else:
                for checkpoint in tentative_directories:
                    self._check_deadline()
                    self._directories.save(checkpoint)
        return frozenset(found)

    def _check_directory_authority(
        self,
        path: Path,
        state: tuple[int, ...],
        current: tuple[int, ...],
    ) -> None:
        """Keep bound identities fixed and rebuild observations for changed nested authority."""
        if path == self._scratch and current[:5] != self._scratch_identity:
            raise ValueError("Alias inventory scratch identity changed.")
        if state[:5] != current[:5]:
            if path in self._roots:
                raise ValueError("Alias inventory directory changed.")
            raise _AliasInventoryChanged("Alias inventory directory changed.")

    def _verify_directory_entries(
        self,
        path: Path,
        state: tuple[int, ...],
        fingerprint: str,
        *,
        anchor: tuple[Path, int] | None = None,
    ) -> bool:
        """Compare relevant membership once the directory can be read locally without drift."""
        while time.monotonic() < self._deadline:
            with ExitStack() as owner:
                if anchor is None:
                    descriptor = os.open(path, self._FLAGS)
                    owner.callback(os.close, descriptor)
                else:
                    origin, parent = anchor
                    descriptor = owner.enter_context(
                        open_alias_directory(path.relative_to(origin), self._FLAGS, parent),
                    )
                details = os.fstat(descriptor)
                if (details.st_dev, details.st_ino) != state[:2]:
                    # Repair a changed name using its current authority. An inconsistent
                    # descriptor with an unchanged name remains an integrity failure.
                    current = _inventory_state(self._checkpoint_stat(path, anchor))
                    self._check_directory_authority(path, state, current)
                    raise ValueError("Alias inventory directory changed.")
                before = _inventory_state(details)
                self._check_directory_authority(path, state, before)
                membership = (
                    self._closing_membership(path, descriptor, details)
                    if self._closing_membership is not None
                    else None
                )
                if membership is None:
                    cursor = descriptor
                    if self._closing_membership is not None:
                        # The native reader may already have consumed part of this cursor.
                        cursor = os.open(".", self._FLAGS, dir_fd=descriptor)
                        owner.callback(os.close, cursor)
                    contents = self._read_directory(path, cursor, details)
                    if contents.missing:
                        continue
                    observed = contents.checkpoint.fingerprint
                else:
                    observed = _directory_fingerprint(membership)
                after = _inventory_state(self._checkpoint_stat(path, anchor))
                self._check_directory_authority(path, state, after)
                if before == after:
                    self._check_deadline()
                    return observed == fingerprint
        raise TimeoutError(_UNSTABLE_INVENTORY)

    @staticmethod
    def _checkpoint_stat(path: Path, anchor: tuple[Path, int] | None) -> os.stat_result:
        """Read pathname metadata relative to a held subtree during rename verification."""
        if anchor is None:
            return path.lstat()
        origin, descriptor = anchor
        return os.stat(path.relative_to(origin), dir_fd=descriptor, follow_symlinks=False)

    def _changed_directories(
        self,
        checkpoints: Iterable[_DirectoryCheckpoint],
        *,
        unavailable: set[Path] | None = None,
        stop: Event | None = None,
    ) -> set[Path]:
        """Find stale directory names and membership within the supplied evidence."""
        changed = set()
        unavailable = set() if unavailable is None else unavailable
        unavailable_names = {str(path) for path in unavailable}
        for checkpoint in checkpoints:
            if stop is not None and stop.is_set():
                break
            self._check_deadline()
            path, state, fingerprint = checkpoint.path, checkpoint.state, checkpoint.fingerprint
            if unavailable_names and _has_unavailable_parent(str(path), unavailable_names):
                continue
            try:
                if fingerprint is not None and checkpoint.recheck:
                    # The pinned stream checks authority before and after the membership read.
                    if not self._verify_directory_entries(path, state, fingerprint):
                        changed.add(path)
                else:
                    after = _inventory_state(path.lstat())
                    self._check_directory_authority(path, state, after)
                    if fingerprint is not None and state != after:
                        if not self._verify_directory_entries(path, state, fingerprint):
                            changed.add(path)
                    elif state != after:
                        raise _AliasInventoryChanged("Alias inventory entry changed.")
            except (
                _AliasInventoryChanged,
                FileNotFoundError,
                NotADirectoryError,
            ):
                if fingerprint is None or path in self._roots or path == self._scratch:
                    raise
                unavailable.add(path)
                unavailable_names.add(str(path))
                changed.add(path.parent)
            if stop is not None and changed:
                stop.set()
        return changed

    def _verify_directories(
        self,
        unavailable: set[Path],
        *,
        stop_on_change: bool = False,
    ) -> set[Path]:
        """Close independent native directory evidence and join any scoped repair candidates."""
        buffered = (
            self._directories.parallel_records() if self._closing_membership is not None else ()
        )
        if buffered:
            try:
                stop = Event() if stop_on_change else None
                with ThreadPoolExecutor(max_workers=1) as worker:
                    other_unavailable: set[Path] = set()
                    pending = worker.submit(
                        self._changed_directories,
                        buffered[1::2],
                        unavailable=other_unavailable,
                        stop=stop,
                    )
                    current_unavailable: set[Path] = set()
                    changed = self._changed_directories(
                        buffered[::2],
                        unavailable=current_unavailable,
                        stop=stop,
                    )
                    changed.update(pending.result())
                unavailable.update(current_unavailable | other_unavailable)
                names = {str(path) for path in unavailable}
                return {
                    path
                    for path in changed
                    if path not in unavailable and not _has_unavailable_parent(str(path), names)
                }
            except (
                OSError,
                RuntimeError,
                ValueError,
            ):
                # The ordered pass owns errors, parent invalidation and repair.
                pass
        return self._changed_directories(
            buffered or self._directories.records(data_first=stop_on_change),
            unavailable=unavailable,
            stop=Event() if stop_on_change else None,
        )

    def _changed_links(
        self,
        groups: Collection[_LinkGroup],
        unavailable: set[Path] | None = None,
        *,
        verify_at_binding: Callable[[str], bool] | None = None,
    ) -> set[Path]:
        """Check every known name of the given inodes and report their affected parents."""
        if (
            self._closing_links is not None
            and len(groups) >= _LINK_BATCH_MINIMUM_GROUPS
            and not unavailable
            and not any(group.mixed for group in groups)
        ):
            batch = []
            for group in groups:
                self._check_deadline()
                names = tuple(group.entries.values())
                if verify_at_binding is not None:
                    names = (
                        *(name for name in names[: group.visible] if not verify_at_binding(name)),
                        *names[group.visible :],
                    )
                if names:
                    batch.append((_inventory_state(group.details), names))
            if self._closing_links(batch, self._deadline):
                self._check_deadline()
                return set()
        changed = set()
        unavailable_names = {str(path) for path in unavailable} if unavailable else set()
        for group in groups:
            self._check_deadline()
            names = group.entries.values()
            if unavailable_names:
                names = tuple(
                    path for path in names if not _has_unavailable_parent(path, unavailable_names)
                )
            if group.mixed:
                changed.update(Path(name).parent for name in names)
                continue
            state = _inventory_state(group.details)
            for index, path in enumerate(names):
                self._check_deadline()
                if (
                    verify_at_binding is not None
                    and index < group.visible
                    and verify_at_binding(path)
                ):
                    continue
                try:
                    if state == _inventory_state(os.lstat(path)):
                        continue
                except (
                    FileNotFoundError,
                    NotADirectoryError,
                ):
                    pass
                changed.update(Path(name).parent for name in names)
                break
        return changed

    def _merge_groups(self, census: _Census) -> dict[tuple[int, int], _LinkGroup]:
        """Replace covered names and require a common state for every retained inode peer."""
        retained = {}
        pending = set()
        # Inventory names are canonical. Keep unrelated groups intact without allocating
        # paths for every visible and external name in a large writable checkout.
        refreshed = {str(path).rstrip("/") for path in census.refreshed}
        moved_or_removed = {str(path) for path in (*census.renamed, *census.retired)}
        changed_prefixes = tuple(path.rstrip("/") + "/" for path in moved_or_removed)

        def needs_replacement(path: str) -> bool:
            """Check whether a repair covers an original name or moves its ancestry."""
            return (
                path in moved_or_removed
                or path.startswith(changed_prefixes)
                or path.rpartition("/")[0] in refreshed
            )

        for identity, group in self._census.groups.items():
            self._check_deadline()
            # A local repair operates inside the admitted roots. External names are still
            # checked during closing, and a change to an admitted name needs fresh peer lookup.
            if not any(
                needs_replacement(path) for path in islice(group.entries.values(), group.visible)
            ):
                retained[identity] = group
                continue
            if group.visible != len(group.entries):
                raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
            remaining = {}
            for key, path in group.entries.items():
                if not needs_replacement(path):
                    remaining[key] = path
                    continue
                current = census.current_path(Path(path))
                if not census.covers(current):
                    remaining[key] = str(current)
            if remaining:
                retained[identity] = _LinkGroup(
                    group.details,
                    remaining,
                    len(remaining),
                    group.mixed,
                )
                if len(remaining) != len(group.entries) and identity not in census.groups:
                    pending.update(Path(path).parent for path in remaining.values())
        for identity, group in census.groups.items():
            self._check_deadline()
            previous = retained.get(identity)
            if previous is not None:
                if previous.visible != len(
                    previous.entries,
                ) or not previous.entries.keys().isdisjoint(group.entries):
                    raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
                if _inventory_state(previous.details) != _inventory_state(group.details):
                    pending.update(Path(path).parent for path in previous.entries.values())
                    continue
                group.entries.update(previous.entries)
                group.visible += previous.visible
            if len(group.entries) != group.details.st_nlink:
                raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
            retained[identity] = group
        if pending:
            raise _RepairPending(pending)
        return retained

    def _stage_repair(self, census: _Census, changed: set[Path]) -> None:
        """Read changed directories and only descend into new or replaced child branches."""
        guard = self._guarded_entry
        for original in sorted(changed, key=lambda path: (len(path.parts), path)):
            self._check_deadline()
            path = census.current_path(original)
            if any(path.is_relative_to(retired) for retired in census.retired):
                continue
            if (
                not any(path.is_relative_to(root) for root in self._roots)
                or self._scratch is not None
                and path.is_relative_to(self._scratch)
                or guard is not None
                and any(guard(entry.parent, entry.name) for entry in (path, *path.parents))
            ):
                raise _AliasInventoryChanged("Alias inventory requires fresh path classification.")
            previous = self._directories.get(path)
            if previous is None:
                # A rolled-back generation may leave a hint for a child that has since gone.
                parent = self._directories.get(path.parent)
                if parent is None or parent.generation != census.generation:
                    raise _RepairPending({path.parent})
                census.retired.add(path)
                continue
            if previous.generation == census.generation and (
                path == original or path in census.refreshed
            ):
                continue
            try:
                self._walk(path, census)
            except (FileNotFoundError, NotADirectoryError) as error:
                if path in self._roots:
                    raise
                raise _RepairPending({path.parent}) from error

    def _repair(self, changed: set[Path]) -> tuple[_Census, tuple[_LinkGroup, ...]]:
        """Close a local repair before making its directory and inode evidence available."""
        try:
            verified_moves: set[tuple[Path, tuple[int, ...]]] = set()
            while True:
                self._check_deadline()
                self._generation += 1
                census = _Census(generation=self._generation, verified_moves=verified_moves)
                try:
                    with self._directories.edit():
                        self._stage_repair(census, changed)
                        if self._defer_regular_metadata and census.groups:
                            raise _AliasInventoryChanged(
                                "Alias inventory requires complete opening peer observations.",
                            )
                        unavailable: set[Path] = set()
                        stale = (
                            census.unwitnessed
                            | self._changed_directories(
                                self._directories.records(census.generation),
                                unavailable=unavailable,
                            )
                            | self._changed_links(census.groups.values(), unavailable)
                        )
                        if stale:
                            raise _RepairPending(stale)
                        groups = self._merge_groups(census)
                        affected = tuple(
                            group
                            for identity, group in groups.items()
                            if group is not self._census.groups.get(identity)
                        )
                        if census.renamed and (stale := self._changed_links(affected)):
                            raise _RepairPending(stale)
                except _RepairPending as retry:
                    pending = {census.original_path(path) for path in retry.paths}
                    verified_moves.difference_update(
                        (source, authority)
                        for source, authority in verified_moves.copy()
                        if any(path.is_relative_to(source) for path in pending)
                    )
                    changed.update(pending)
                    continue
                self._census.groups = groups
                self._census.unwitnessed.clear()
                return census, affected
        except TimeoutError as error:
            raise TimeoutError(_UNSTABLE_INVENTORY) from error

    def _repair_deferred_topology(self, changed: set[Path]) -> None:
        """Close repaired and retained membership after ordinary topology changes."""
        try:
            if self._closing_membership is None or self._census.groups:
                raise _AliasInventoryChanged("Alias inventory requires a complete opening walk.")
            census, _ = self._repair(changed)
            # A peer added during repair can change a retained singleton without changing
            # its parent. Close the resulting view with membership evidence once again.
            stale = self._close_renames(census) | self._verify_directories(
                set(),
                stop_on_change=True,
            )
            if stale:
                raise _AliasInventoryChanged("Alias inventory directory changed.")
        except _AliasInventoryChanged:
            self._defer_regular_metadata = False
            raise

    def verify(self, *, verify_at_binding: Callable[[str], bool] | None = None) -> None:
        """Verify or repair a complete scan before exposing its groups to the caller.

        Args:
            verify_at_binding (Callable[[str], bool] | None): Visible names whose exact inode
                state will be rechecked by the caller when binding a read-only mount. A scan
                that needs repair still verifies every name here.

        Raises:
            ValueError: Bound authority changes or the scan must be rebuilt with its policy.
            TimeoutError: The shared deadline expires.
            OSError: A retained directory or linked entry cannot be inspected.
        """
        if self._census.omitted_files:
            raise ValueError("Advisory alias evidence cannot verify a complete inventory.")
        unavailable: set[Path] = set()
        # A repair closes the entire resulting view. With native batches, find mutable data
        # directory changes before spending time closing unrelated external metadata.
        early_repair = self._closing_links is not None or (
            self._defer_regular_metadata and self._closing_membership is not None
        )
        changed = self._census.unwitnessed.copy()
        if not changed or not early_repair:
            changed |= self._verify_directories(unavailable, stop_on_change=early_repair)
        # A directory repair closes every retained alias against the repaired view. Avoid
        # checking those same names first against a view that is already known to be stale.
        if not changed:
            changed = self._changed_links(
                self._census.groups.values(),
                unavailable,
                verify_at_binding=verify_at_binding,
            )
        if self._scratch is not None and not self._saw_scratch:
            raise ValueError("Alias inventory did not traverse the bound scratch directory.")
        if changed:
            if any(
                path.is_relative_to(root) or root.is_relative_to(path)
                for path in changed
                for root in self._reused_roots
            ):
                raise _AliasInventoryChanged("Cached alias inventory membership changed.")
            if self._defer_regular_metadata:
                self._repair_deferred_topology(changed)
                return
            census, _ = self._repair(changed)
            # Close retained evidence once more after the repair. Further repairs touch only
            # the subtrees and alias groups whose closing checks actually found a change.
            unavailable.clear()
            changed = (
                self._changed_directories(
                    self._directories.records(skip_generation=census.generation),
                    unavailable=unavailable,
                )
                | self._close_renames(census)
                | self._changed_directories(
                    self._directories.records(census.generation),
                    unavailable=unavailable,
                )
                | self._changed_links(self._census.groups.values(), unavailable)
            )
            while changed:
                _, affected = self._repair(changed)
                changed = self._changed_links(affected)

    def groups(self) -> Iterator[tuple[Collection[str], int, bool, os.stat_result]]:
        """Iterate sparse inode groups for the admission policy.

        Yields:
            tuple[Collection[str], int, bool, os.stat_result]: Absolute names in capture order, the
                number of leading names in the admitted view, whether all names were accounted
                for and the common inode metadata.
        """
        for group in self._census.groups.values():
            self._check_deadline()
            yield (
                group.entries.values(),
                group.visible,
                not group.mixed and len(group.entries) == (group.details.st_nlink),
                group.details,
            )

    def child_directories(self, parent: Path) -> tuple[Path, ...]:
        """Return the observed immediate directories in a verified census.

        Args:
            parent (Path): Canonical directory within the captured view.

        Returns:
            tuple[Path, ...]: Physical child directory paths at admission, without symlinks.
        """
        return tuple(sorted(self._directories.children(parent)))

    def confirm_advisory_group(self, details: os.stat_result) -> DirectoryTopology | None:
        """Close one candidate inode and directory topology for permission advice only.

        Args:
            details (os.stat_result): Inode observed in the opening census.

        Returns:
            DirectoryTopology | None: Verified reusable directory evidence, excluding temporary
                scratch and metadata-only directories, or None when the witness changed. The
                receiver still verifies every alias before command entry.

        Raises:
            TimeoutError: The shared deadline expires.
            OSError: A required directory or linked entry cannot be inspected.
        """
        if self._census.unwitnessed or (self._scratch is not None and not self._saw_scratch):
            return None
        scratch_parts = self._scratch.parts if self._scratch is not None else ()
        topology = []
        try:
            for record in self._directories.records():
                self._check_deadline()
                if _inventory_state(record.path.lstat()) != record.state:
                    return None
                if record.fingerprint is not None and (
                    not scratch_parts or record.path.parts[: len(scratch_parts)] != scratch_parts
                ):
                    topology.append(record.topology_entry())
        except (
            FileNotFoundError,
            NotADirectoryError,
        ):
            return None
        group = self._census.groups[details.st_dev, details.st_ino]
        return None if self._changed_links((group,)) else tuple(topology)

    def directory_authorities(self) -> dict[Path, tuple[int, ...]]:
        """Return captured data directory identities for callers binding the verified view.

        Returns:
            dict[Path, tuple[int, ...]]: Device, inode, mode, owner and group by canonical path.
                Metadata-only peer directories are excluded.
        """
        return {
            record.path: record.state[:5]
            for record in self._directories.records()
            if record.fingerprint is not None
        }

    def directory_topology(self, scratch: Path) -> DirectoryTopology:
        """Return the directory change witnesses for reuse of an advisory result.

        Args:
            scratch (Path): Session-owned directory outside the reusable data scope.

        Returns:
            DirectoryTopology: Canonical data paths with device, inode, mtime and ctime.
                Metadata-only peer directories and session scratch are excluded.
        """
        scratch_parts = scratch.parts
        return tuple(
            record.topology_entry()
            for record in self._directories.records()
            if record.fingerprint is not None
            and record.path.parts[: len(scratch_parts)] != scratch_parts
        )


def inspect_hardlink_aliases(
    roots: tuple[Path, ...],
    deadline: float,
    *,
    scratch: Path | None = None,
) -> dict[Path, tuple[Path, ...]]:
    """Account for regular-file links within a bounded, stable no-follow root inventory.

    This snapshot does not prevent later topology changes. Native callers must enforce link
    and relocation rules; direct callers must bind the selected identity again at opening.

    Args:
        roots (tuple[Path, ...]): Canonical directories constituting the permitted data view.
        deadline (float): Absolute monotonic time at which inspection must stop.
        scratch (Path | None): Bound private scratch directory which must retain its identity.

    Returns:
        dict[Path, tuple[Path, ...]]: Each accounted multiply linked name mapped to its group.

    Raises:
        ValueError: A bound root changes or hardlink aliases are incomplete.
        TimeoutError: The inspection deadline expires.
        OSError: A required directory or entry cannot be inspected without following a link.
    """
    with HardlinkInventory.open(deadline, scratch) as inventory:
        inventory.capture(lambda: inventory.scan(roots))
        aliases = {}
        for names, _, complete, _ in inventory.groups():
            if not complete:
                raise IncompleteHardlinkAliases()
            group = tuple(sorted(map(Path, names)))
            aliases.update(dict.fromkeys(group, group))
    return aliases


def is_protected_external_read(path: Path) -> bool:
    """Check whether an external read root contains protected private data.

    Args:
        path (Path): Canonical candidate read root.

    Returns:
        bool: Whether the root includes a protected path component.
    """
    return any(part.casefold() in _PRIVATE_READ_FOLDED for part in path.parts)


def write_file_state(path: Path) -> tuple[int, int] | None:
    """Inspect a literal output slot without following an existing leaf link.

    Args:
        path (Path): Exact absolute file path with an existing real parent.

    Returns:
        tuple[int, int] | None: The device and inode of a single-link file, or None if absent.

    Raises:
        OSError: The parent or the current entry cannot be inspected.
        ValueError: The path, parent, or existing entry is unsafe for an exact write grant.
    """
    parent = path.parent
    if (
        not path.is_absolute()
        or not path.name
        or ".." in path.parts
        or parent.resolve(strict=True) != parent
        or not parent.is_dir()
    ):
        raise ValueError("A write-file grant requires an exact path with an existing real parent.")
    try:
        details = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
        raise ValueError(
            "A write-file grant requires an absent path or a single-link regular file.",
        )
    return details.st_dev, details.st_ino


@dataclass(frozen=True)
class ProtectedWorkspacePaths:
    """Bind instruction filenames and control paths for command write protection.

    Args:
        instruction_names (tuple[str, ...]): Protected basenames at every workspace depth.
        directories (tuple[str, ...]): Protected workspace-relative directory paths.
        files (tuple[str, ...]): Protected workspace-relative file paths.
    """

    instruction_names: tuple[str, ...]
    directories: tuple[str, ...]
    files: tuple[str, ...]

    def named_entry_guard(self, workspace: Path) -> Callable[[Path, str], bool]:
        """Compile a matcher for individual control entries at any workspace depth.

        Args:
            workspace (Path): Absolute root containing the protected names.

        Returns:
            Callable[[Path, str], bool]: A predicate taking the parent and entry name that
                matches control names beneath the workspace.
        """
        files = frozenset((*self.instruction_names, *self.files))
        directories = tuple(Path(name).parts for name in self.directories)
        directory_names = {parts[-1] for parts in directories}

        def guards(parent: Path, name: str) -> bool:
            """Check whether this entry introduces a workspace control path."""
            if name not in files and name not in directory_names:
                return False
            if not parent.is_relative_to(workspace):
                return False
            relative = (*parent.parts[len(workspace.parts) :], name)
            return name in files or any(relative[-len(parts) :] == parts for parts in directories)

        return guards

    def protects_write_file(self, relative: Path) -> bool:
        """Check a workspace file against native control-path protections.

        Args:
            relative (Path): File path relative to the workspace.

        Returns:
            bool: Whether the exact file must remain read-only.
        """
        return self.protects_directory(relative) or relative.name in (
            *self.instruction_names,
            *self.files,
        )

    def protects_directory(self, relative: Path) -> bool:
        """Check whether a workspace-relative path lies in a protected directory.

        Args:
            relative (Path): Path relative to the selected workspace.

        Returns:
            bool: Whether a protected directory occurs at an applicable scope.
        """
        parts = relative.parts
        for directory in self.directories:
            protected = Path(directory).parts
            if len(protected) == 1:
                if protected[0] in parts:
                    return True
            elif any(
                parts[index : index + len(protected)] == protected
                for index in range(len(parts) - len(protected) + 1)
            ):
                return True
        return False

    def ends_with_directory_prefix(self, relative: Path) -> bool:
        """Check whether a protected directory pattern could continue below this path.

        Args:
            relative (Path): Path relative to the selected workspace.

        Returns:
            bool: Whether the path ends with a proper prefix of a protected directory pattern.
        """
        parts = relative.parts
        for directory in self.directories:
            protected = Path(directory).parts
            if any(parts[-length:] == protected[:length] for length in range(1, len(protected))):
                return True
        return False


def protected_workspace_paths(configured: Iterable[str] = ()) -> ProtectedWorkspacePaths:
    """Build the active protected-path specification from trusted configuration.

    Args:
        configured (Iterable[str]): Active project instruction basenames.

    Returns:
        ProtectedWorkspacePaths: Names and relative paths denied to ordinary commands.

    Raises:
        ValueError: If an instruction name is not a plain filename.
    """
    names = tuple(
        dict.fromkeys(
            (constants.DEFAULT_AGENTS_FILENAME, constants.DEFAULT_SKILL_FILENAME, *configured),
        ),
    )
    if any(
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or "\x00" in name
        for name in names
    ):
        raise ValueError("Protected instruction names must be plain filenames.")
    return ProtectedWorkspacePaths(
        instruction_names=names,
        directories=(
            constants.GIT_DIRECTORY.as_posix(),
            constants.APP_DIRECTORY.as_posix(),
            constants.DEFAULT_SKILLS_DIRECTORY.as_posix(),
        ),
        files=(constants.GIT_IGNORE_FILENAME, constants.AGENT_IGNORE_FILENAME),
    )
