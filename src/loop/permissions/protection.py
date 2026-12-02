"""Define protected workspace paths shared by permission and native policy."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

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


def is_environment_value(name: str) -> bool:
    """Identify environment-value names while allowing named public templates.

    Args:
        name (str): One path component, without directory separators.

    Returns:
        bool: Whether the name has the built-in environment-value hard denial.
    """
    folded = name.casefold()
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
    return name.casefold() in _PRIVATE_READ_FOLDED or is_environment_value(name)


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


class IncompleteHardlinkAliases(ValueError):
    """Report an inode with names outside the inspected data view.

    Args:
        detail (str): Optional receiver guidance for resolving this refused admission.
    """

    def __init__(self, detail: str = "") -> None:
        message = "Incomplete hardlink aliases in the permitted data view."
        super().__init__(f"{message} {detail}" if detail else message)


class _AliasInventoryChanged(ValueError):
    """Signal that a new snapshot is required within the same authority and deadline."""


@contextmanager
def _open_alias_directory(
    path: Path, flags: int, parent: int | None = None
) -> Generator[int, None, None]:
    """Open a no-follow path from the filesystem root or a pinned admitted root."""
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


def _walk_alias_directories(first: Generator) -> None:
    """Drive depth-first directory iterators without using Python call stack depth."""
    pending = [first]
    child_result = None
    try:
        while pending:
            try:
                child = pending[-1].send(child_result)
            except StopIteration as finished:
                pending.pop()
                child_result = finished.value
            else:
                pending.append(child)
                child_result = None
    finally:
        for directory in reversed(pending):
            directory.close()


@dataclass
class _LinkGroup:
    """Keep distinct inode names and flag observations that need another local read."""

    details: os.stat_result
    entries: dict[tuple[int, int, str], Path]
    visible: int = 0
    mixed: bool = False


@dataclass(frozen=True)
class _DirectoryCheckpoint:
    """Record direct membership and its effect on the native path policy."""

    path: Path
    state: tuple[int, ...]
    fingerprint: str | None
    policy: str = ""
    recheck: bool = False
    generation: int = 0


class _DirectoryJournal:
    """Keep stable checkpoints in memory and spill large or changing inventories."""

    _connection: sqlite3.Connection
    _pending: list[_DirectoryCheckpoint] | None
    _SELECT = "SELECT path, state, fingerprint, policy, recheck, generation FROM directories"

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._pending = []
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
        path, state, fingerprint, policy, recheck, generation = row
        return _DirectoryCheckpoint(
            Path(os.fsdecode(path)),
            tuple(json.loads(state)),
            fingerprint,
            policy,
            bool(recheck),
            generation,
        )

    def clear(self) -> None:
        """Discard all checkpoints before a complete fresh capture."""
        if self._pending is None:
            self._connection.execute("DELETE FROM directories")
        self._pending = []

    def save(self, checkpoint: _DirectoryCheckpoint) -> None:
        """Store the latest observation of one directory."""
        if self._pending is not None and len(self._pending) < _DIRECTORY_CHECKPOINTS_IN_MEMORY:
            self._pending.append(checkpoint)
            return
        self._spill()
        self._store(checkpoint)

    def _spill(self) -> None:
        """Publish the buffered census to its private, indexed journal."""
        if self._pending is not None:
            for checkpoint in self._pending:
                self._store(checkpoint)
            self._pending = None

    def _store(self, checkpoint: _DirectoryCheckpoint) -> None:
        """Write one checkpoint to the indexed journal."""
        self._connection.execute(
            """INSERT INTO directories VALUES (?, ?, ?, ?, ?, ?, ?, 0)
               ON CONFLICT(path) DO UPDATE SET state=excluded.state,
               fingerprint=excluded.fingerprint, policy=excluded.policy,
               recheck=excluded.recheck, generation=excluded.generation, verified_move=0""",
            (
                self._key(checkpoint.path),
                self._key(checkpoint.path.parent),
                json.dumps(checkpoint.state),
                checkpoint.fingerprint,
                checkpoint.policy,
                checkpoint.recheck,
                checkpoint.generation,
            ),
        )

    def get(self, path: Path) -> _DirectoryCheckpoint | None:
        """Retrieve the current proof of an exact directory."""
        row = self._connection.execute(
            f"{self._SELECT} WHERE path=?",
            (self._key(path),),
        ).fetchone()
        return self._decode(row) if row is not None else None

    def children(self, path: Path) -> dict[Path, tuple[int, ...]]:
        """Read the witnessed immediate children in the admitted view."""
        key = self._key(path)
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
    ) -> Iterator[_DirectoryCheckpoint]:
        """Replay the current checkpoints that still need this verification pass."""
        if self._pending is not None:
            # The first full verification requires parents before any child can be skipped.
            yield from sorted(self._pending, key=lambda checkpoint: os.fsencode(checkpoint.path))
            return
        if generation is not None:
            rows = self._connection.execute(
                f"{self._SELECT} WHERE generation=? AND verified_move=0 ORDER BY path",
                (generation,),
            )
        elif skip_generation is not None:
            rows = self._connection.execute(
                f"{self._SELECT} WHERE generation!=? ORDER BY path", (skip_generation,)
            )
        else:
            rows = self._connection.execute(f"{self._SELECT} ORDER BY path")
        for row in rows:
            yield self._decode(row)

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
        for row in self._connection.execute(
            f"{self._SELECT} WHERE path>? AND path<? ORDER BY path", self._range(path)
        ):
            yield self._decode(row)

    def discard(self, path: Path) -> bool:
        """Remove a subtree only when it has no policy or metadata-only evidence."""
        limits = self._range(path)
        if self._has_policy_evidence(limits):
            return False
        self._connection.execute("DELETE FROM directories WHERE path>=? AND path<?", limits)
        return True

    def relocate(self, path: Path, target: Path, state: tuple[int, ...], generation: int) -> bool:
        """Stage a policy-neutral subtree at a previously unrecorded sibling name."""
        limits = self._range(path)
        if (
            self._has_policy_evidence(limits)
            or self._connection.execute(
                "SELECT 1 FROM directories WHERE path>=? AND path<? LIMIT 1", self._range(target)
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

    @contextmanager
    def edit(self) -> Generator[None, None, None]:
        """Publish replacement checkpoints only when the repair accepts all evidence."""
        self._spill()
        self._connection.execute("SAVEPOINT repair")
        try:
            yield
        except BaseException:
            self._connection.execute("ROLLBACK TO repair")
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
    """

    _deadline: float
    _scratch: Path | None
    _scratch_identity: tuple[int, ...] | None
    _directories: _DirectoryJournal
    _guarded_entry: Callable[[Path, str], bool] | None
    _reusable_rename: Callable[[Path, Path], bool] | None
    _roots: dict[Path, tuple[int, ...]]
    _saw_scratch: bool
    _census: _Census
    _generation: int

    _FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC

    def __init__(
        self,
        deadline: float,
        scratch: Path | None,
        directories: _DirectoryJournal,
        guarded_entry: Callable[[Path, str], bool] | None,
        reusable_rename: Callable[[Path, Path], bool] | None,
    ) -> None:
        self._deadline = deadline
        self._scratch = scratch
        self._scratch_identity = (
            _inventory_state(scratch.lstat())[:5] if scratch is not None else None
        )
        self._directories = directories
        self._guarded_entry = guarded_entry
        self._reusable_rename = reusable_rename
        self._roots = {}
        self._saw_scratch = False
        self._census = _Census()
        self._generation = 0

    @classmethod
    @contextmanager
    def open(
        cls,
        deadline: float,
        scratch: Path | None = None,
        *,
        guarded_entry: Callable[[Path, str], bool] | None = None,
        reusable_rename: Callable[[Path, Path], bool] | None = None,
    ) -> Generator[HardlinkInventory, None, None]:
        """Own an inventory and its directory journal for one preparation scope.

        Args:
            deadline (float): Absolute monotonic deadline shared by each capture.
            scratch (Path | None): Bound scratch directory required in the captured view.
            guarded_entry (Callable[[Path, str], bool] | None): Pure predicate taking a parent
                and entry name that may introduce a native policy boundary.
            reusable_rename (Callable[[Path, Path], bool] | None): Policy approval for relocating
                an ordinary subtree between two sibling names. With a name guard and no rename
                predicate, a new spelling requires a fresh walk.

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
        observe: Callable[[Path, os.stat_result], None] | None = None,
    ) -> _DirectoryContents:
        """Observe immediate children, guarded names and regular inodes without following links."""
        children = {}
        retained = []
        policy = []
        singles = missing = False
        guard = self._guarded_entry
        with os.scandir(descriptor) as entries:
            for entry in entries:
                self._check_deadline()
                try:
                    details = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    missing = True
                    continue
                name = entry.name
                named = guard is not None and guard(directory, name)
                child = stat.S_ISDIR(details.st_mode)
                regular = stat.S_ISREG(details.st_mode)
                guarded = not (child or regular) or named
                linked = regular and details.st_nlink > 1
                if child or guarded or details.st_nlink != 1:
                    # A child's contents and timestamps belong to its own checkpoint.
                    entry_state = _inventory_state(details)[: 5 if child else 6]
                    retained.append((name, entry_state))
                    if guarded:
                        policy.append((name, entry_state))
                if child:
                    children[directory / name] = details
                    continue
                if guarded or linked:
                    path = directory / name
                    if observe is not None:
                        observe(path, details)
                    if linked and census is not None:
                        if (details.st_dev, details.st_ino) != (before.st_dev, entry.inode()):
                            raise ValueError("Alias inventory requires physical directory entries.")
                        self._record(census, path, details, before, visible=True)
                if regular and not linked:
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

    def capture(self, snapshot: Callable[[], None]) -> None:
        """Retry a full capture and its policy observations within the original deadline.

        Args:
            snapshot (Callable[[], None]): Rebuild the scan and any per-pass classification or
                approved peer lookup. It must not launch commands or commit external effects.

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
                    self.verify()
                except (_AliasInventoryChanged, FileNotFoundError):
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
        path: Path,
        details: os.stat_result,
        parent: os.stat_result,
        *,
        visible: bool,
    ) -> _LinkGroup:
        """Record one physical entry against its inode's common evidence."""
        identity = details.st_dev, details.st_ino
        group = census.groups.get(identity)
        if group is None:
            group = census.groups[identity] = _LinkGroup(details, {})
        elif _inventory_state(group.details) != _inventory_state(details):
            if not visible:
                raise _AliasInventoryChanged("Alias inventory entry changed.")
            group.mixed = True
        key = parent.st_dev, parent.st_ino, path.name
        if key in group.entries:
            raise ValueError("Alias inventory contains duplicate directory entries.")
        group.entries[key] = path
        group.visible += visible
        return group

    @contextmanager
    def _open_scan_root(self, root: Path) -> Generator[int, None, None]:
        """Reopen a repair root through its bound admission root without following links."""
        admitted = next((path for path in self._roots if root.is_relative_to(path)), root)
        descriptor = os.open(admitted, self._FLAGS)
        try:
            if admitted == root:
                yield descriptor
            else:
                current = _inventory_state(os.fstat(descriptor))
                self._check_directory_authority(admitted, self._roots[admitted], current)
                with _open_alias_directory(
                    root.relative_to(admitted), self._FLAGS, descriptor
                ) as fd:
                    yield fd
        finally:
            os.close(descriptor)

    def scan(
        self,
        roots: tuple[Path, ...],
        observe: Callable[[Path, Path, os.stat_result], None] | None = None,
    ) -> None:
        """Replace the current data view in one no-follow, depth-first walk.

        Args:
            roots (tuple[Path, ...]): Canonical admitted directories. Overlaps are traversed once.
            observe (Callable[[Path, Path, os.stat_result], None] | None): Optional observer
                receiving the traversal root, path and no-follow stat for each directory, guarded
                name, multiply linked file, and special entry. Guard all names that influence
                policy at open. Use the final groups for decisions about hardlink peers.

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
        self._census = _Census()
        for root in selected:
            self._walk(root, self._census, partial(observe, root) if observe is not None else None)

    def _walk(
        self,
        root: Path,
        census: _Census,
        observe: Callable[[Path, os.stat_result], None] | None = None,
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
                            _open_alias_directory(directory.relative_to(root), self._FLAGS, base)
                        )
                    else:
                        descriptor = os.open(directory.name, self._FLAGS, dir_fd=parent)
                        owner.callback(os.close, descriptor)
                    before = os.fstat(descriptor)
                    current = directory.lstat()
                except (FileNotFoundError, NotADirectoryError):
                    if expected is None:
                        raise
                    census.unwitnessed.add(directory.parent)
                    return
                if not os.path.samestat(before, current):
                    raise ValueError("Alias inventory directory changed.")
                if expected is not None and not os.path.samestat(before, expected):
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
                        observe(path, details)
                    yield visit(path, base, details, child_parent, depth + 1)
            self._directories.save(contents.checkpoint)

        self._check_deadline()
        with self._open_scan_root(root) as descriptor:
            _walk_alias_directories(visit(root, descriptor))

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
                    child, target, _inventory_state(contents.children[target]), census.generation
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
                    path, state, checkpoint.fingerprint, anchor=anchor
                ):
                    return False
        except (FileNotFoundError, NotADirectoryError, _AliasInventoryChanged):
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
                            "Alias inventory requires fresh path classification."
                        )
            except (FileNotFoundError, NotADirectoryError):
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
        denied_peer: Callable[[Path, os.stat_result], bool] | None = None,
        *,
        relevant: Callable[[Path], bool] | None = None,
    ) -> None:
        """Find missing names by metadata, keeping only matching entries and their ancestry.

        Args:
            sources (tuple[Path, ...]): Approved canonical source directories.
            denied_peer (Callable[[Path, os.stat_result], bool] | None): Additional path
                and mount exclusions using the pinned traversal metadata.
            relevant (Callable[[Path], bool] | None): Select visible names that need a complete
                group. Defaults to all visible names.

        Raises:
            ValueError: A source or matching entry changes or is ambiguous.
            TimeoutError: The shared deadline expires.
            OSError: A required directory or matching entry cannot be inspected.
        """
        missing = {
            identity
            for identity, group in self._census.groups.items()
            if not group.mixed
            and len(group.entries) != group.details.st_nlink
            and (relevant is None or any(relevant(path) for path in group.entries.values()))
        }
        seen = set()
        for checkpoint in self._directories.records():
            self._check_deadline()
            seen.add(checkpoint.state[:2])

        def visit(root, directory, base, expected):
            """Walk approved source directories using a fixed number of open handles."""
            children = []
            matched = False
            opened = (
                nullcontext(base)
                if directory == root
                else _open_alias_directory(directory.relative_to(root), self._FLAGS, base)
            )
            with opened as descriptor:
                before = os.fstat(descriptor)
                state = _inventory_state(before)
                if state != _inventory_state(expected):
                    raise _AliasInventoryChanged("Alias inventory directory changed.")
                key = before.st_dev, before.st_ino
                if key in seen:
                    return False
                seen.add(key)
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        self._check_deadline()
                        identity = before.st_dev, entry.inode()
                        candidate = identity in missing
                        if not candidate and not entry.is_dir(follow_symlinks=False):
                            continue
                        path = directory / entry.name
                        if is_private_component(entry.name):
                            continue
                        details = entry.stat(follow_symlinks=False)
                        if (details.st_dev, details.st_ino) != identity:
                            continue
                        if stat.S_ISDIR(details.st_mode):
                            children.append((path, details))
                        elif candidate and (denied_peer is None or not denied_peer(path, details)):
                            group = self._record(self._census, path, details, before, visible=False)
                            matched = True
                            if len(group.entries) == group.details.st_nlink:
                                missing.remove(identity)
                        if not missing:
                            break
            for path, details in children:
                self._check_deadline()
                if not missing:
                    break
                if denied_peer is None or not denied_peer(path, details):
                    matched |= yield visit(root, path, base, details)
            if matched:
                self._directories.save(_DirectoryCheckpoint(directory, state, None))
            else:
                seen.remove(key)
            return matched

        for directory in sources:
            if not missing:
                break
            self._check_deadline()
            if not directory.is_absolute() or ".." in directory.parts:
                raise ValueError("Alias inventory requires canonical absolute sources.")
            if any(is_private_component(part) for part in directory.parts):
                continue
            with _open_alias_directory(directory, self._FLAGS) as descriptor:
                details = os.fstat(descriptor)
                if denied_peer is None or not denied_peer(directory, details):
                    _walk_alias_directories(visit(directory, directory, descriptor, details))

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
                        _open_alias_directory(path.relative_to(origin), self._FLAGS, parent)
                    )
                details = os.fstat(descriptor)
                if (details.st_dev, details.st_ino) != state[:2]:
                    raise ValueError("Alias inventory directory changed.")
                before = _inventory_state(details)
                self._check_directory_authority(path, state, before)
                contents = self._read_directory(path, descriptor, details)
                if not contents.missing:
                    after = _inventory_state(self._checkpoint_stat(path, anchor))
                    self._check_directory_authority(path, state, after)
                    if before == after:
                        self._check_deadline()
                        return contents.checkpoint.fingerprint == fingerprint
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
    ) -> set[Path]:
        """Find stale directory names and membership within the supplied evidence."""
        changed = set()
        unavailable = set() if unavailable is None else unavailable
        for checkpoint in checkpoints:
            self._check_deadline()
            path, state, fingerprint = checkpoint.path, checkpoint.state, checkpoint.fingerprint
            if unavailable and not unavailable.isdisjoint(path.parents):
                continue
            try:
                after = _inventory_state(path.lstat())
                self._check_directory_authority(path, state, after)
                if fingerprint is not None and (state != after or checkpoint.recheck):
                    # A peer can add a link without updating this directory's timestamps.
                    if not self._verify_directory_entries(path, state, fingerprint):
                        changed.add(path)
                elif state != after:
                    raise _AliasInventoryChanged("Alias inventory entry changed.")
            except (_AliasInventoryChanged, FileNotFoundError, NotADirectoryError):
                if fingerprint is None or path in self._roots or path == self._scratch:
                    raise
                unavailable.add(path)
                changed.add(path.parent)
        return changed

    def _changed_links(
        self,
        groups: Iterable[_LinkGroup],
        unavailable: set[Path] | None = None,
    ) -> set[Path]:
        """Check every known name of the given inodes and report their affected parents."""
        changed = set()
        unavailable = set() if unavailable is None else unavailable
        for group in groups:
            self._check_deadline()
            names = tuple(
                path
                for path in group.entries.values()
                if not unavailable or unavailable.isdisjoint(path.parents)
            )
            if group.mixed:
                changed.update(name.parent for name in names)
                continue
            state = _inventory_state(group.details)
            for path in names:
                self._check_deadline()
                try:
                    if state == _inventory_state(path.lstat()):
                        continue
                except (FileNotFoundError, NotADirectoryError):
                    pass
                changed.update(name.parent for name in names)
                break
        return changed

    def _merge_groups(self, census: _Census) -> dict[tuple[int, int], _LinkGroup]:
        """Replace covered names and require a common state for every retained inode peer."""
        retained = {}
        pending = set()
        for identity, group in self._census.groups.items():
            self._check_deadline()
            remaining = {}
            for key, path in group.entries.items():
                current = census.current_path(path)
                if not census.covers(current):
                    remaining[key] = current
            if remaining == group.entries:
                retained[identity] = group
            elif remaining:
                if group.visible != len(group.entries):
                    raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
                retained[identity] = _LinkGroup(
                    group.details, remaining, len(remaining), group.mixed
                )
                if len(remaining) != len(group.entries) and identity not in census.groups:
                    pending.update(path.parent for path in remaining.values())
        for identity, group in census.groups.items():
            self._check_deadline()
            previous = retained.get(identity)
            if previous is not None:
                if previous.visible != len(
                    previous.entries
                ) or not previous.entries.keys().isdisjoint(group.entries):
                    raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
                if _inventory_state(previous.details) != _inventory_state(group.details):
                    pending.update(path.parent for path in previous.entries.values())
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

    def verify(self) -> None:
        """Verify or repair a complete scan before exposing its groups to the caller.

        Raises:
            ValueError: Bound authority changes or the scan must be rebuilt with its policy.
            TimeoutError: The shared deadline expires.
            OSError: A retained directory or linked entry cannot be inspected.
        """
        unavailable: set[Path] = set()
        changed = (
            self._census.unwitnessed
            | self._changed_directories(self._directories.records(), unavailable=unavailable)
            | self._changed_links(self._census.groups.values(), unavailable)
        )
        if self._scratch is not None and not self._saw_scratch:
            raise ValueError("Alias inventory did not traverse the bound scratch directory.")
        if changed:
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
                    self._directories.records(census.generation), unavailable=unavailable
                )
                | self._changed_links(self._census.groups.values(), unavailable)
            )
            while changed:
                _, affected = self._repair(changed)
                changed = self._changed_links(affected)

    def groups(self) -> Iterator[tuple[Collection[Path], int, bool]]:
        """Iterate sparse inode groups for the admission policy.

        Yields:
            tuple[Collection[Path], int, bool]: A view of observed names in order, the number
                of leading names in the admitted view, and whether all names were accounted for.
        """
        for group in self._census.groups.values():
            self._check_deadline()
            yield (
                group.entries.values(),
                group.visible,
                not group.mixed and len(group.entries) == (group.details.st_nlink),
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
        for names, _, complete in inventory.groups():
            if not complete:
                raise IncompleteHardlinkAliases()
            group = tuple(sorted(names))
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
            "A write-file grant requires an absent path or a single-link regular file."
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
            (constants.DEFAULT_AGENTS_FILENAME, constants.DEFAULT_SKILL_FILENAME, *configured)
        )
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
