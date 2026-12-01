"""Define protected workspace paths shared by permission and native policy."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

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
_DIRECTORY_SPOOL_MEMORY_BYTES = 1024 * 1024
_UNSTABLE_INVENTORY = "Alias inventory did not stabilize before the preparation deadline."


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


class HardlinkInventory:
    """Gather and verify bounded, attempt-local evidence for a permitted filesystem view.

    Args:
        deadline (float): Absolute monotonic deadline for traversal and verification.
        scratch (Path | None): Bound scratch root that must retain its initial identity.
        directories (BinaryIO): Private, seekable storage for directory checkpoints.
        guarded_entry (Callable[[Path], bool] | None): Pure predicate for names that introduce
            native policy boundaries for an entry or its descendants.
    """

    _deadline: float
    _scratch: Path | None
    _scratch_identity: tuple[int, ...] | None
    _directories: BinaryIO
    _guarded_entry: Callable[[Path], bool] | None
    _roots: dict[Path, tuple[int, ...]]
    _saw_scratch: bool
    _groups: dict[tuple[int, int], _LinkGroup]
    _policy_directories: set[Path]
    _unwitnessed_parents: set[Path]

    _FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC

    def __init__(
        self,
        deadline: float,
        scratch: Path | None,
        directories: BinaryIO,
        guarded_entry: Callable[[Path], bool] | None,
    ) -> None:
        self._deadline = deadline
        self._scratch = scratch
        self._scratch_identity = (
            _inventory_state(scratch.lstat())[:5] if scratch is not None else None
        )
        self._directories = directories
        self._guarded_entry = guarded_entry
        self._roots = {}
        self._saw_scratch = False
        self._groups = {}
        self._policy_directories = set()
        self._unwitnessed_parents = set()

    @classmethod
    @contextmanager
    def open(
        cls,
        deadline: float,
        scratch: Path | None = None,
        *,
        guarded_entry: Callable[[Path], bool] | None = None,
    ) -> Generator[HardlinkInventory, None, None]:
        """Own an inventory and its directory journal for one preparation scope.

        Args:
            deadline (float): Absolute monotonic deadline shared by each capture.
            scratch (Path | None): Bound scratch directory required in the captured view.
            guarded_entry (Callable[[Path], bool] | None): Pure predicate for names that introduce
                native policy boundaries for an entry or its descendants.

        Yields:
            HardlinkInventory: A scanner with a private, spillable checkpoint store.

        Raises:
            OSError: The bound scratch metadata or checkpoint storage is unavailable.
        """
        with tempfile.SpooledTemporaryFile(max_size=_DIRECTORY_SPOOL_MEMORY_BYTES) as directories:
            yield cls(deadline, scratch, directories, guarded_entry)

    def _check_deadline(self) -> None:
        """Bound both admitted traversal and metadata-only discovery."""
        if time.monotonic() >= self._deadline:
            raise TimeoutError("Alias inventory deadline expired.")

    def _tracks_entry(self, path: Path, details: os.stat_result) -> bool:
        """Keep topology, linked inodes and single-link names that influence policy."""
        return (
            not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or self._guarded_entry is not None
            and self._guarded_entry(path)
        )

    def _affects_policy(self, path: Path, details: os.stat_result) -> bool:
        """Detect entries that need the caller's policy observer during a replacement scan."""
        return (
            not (stat.S_ISDIR(details.st_mode) or stat.S_ISREG(details.st_mode))
            or self._guarded_entry is not None
            and self._guarded_entry(path)
        )

    def _record_directory(
        self, path: Path, state: tuple[int, ...], fingerprint: str | None, recheck: bool
    ) -> None:
        """Append one checkpoint, with no reconciliation fingerprint for external peers."""
        record = str(path), state, fingerprint, recheck
        self._directories.write(json.dumps(record).encode("ascii") + b"\n")

    def _directory_records(self) -> Iterator[tuple[Path, tuple[int, ...], str | None, bool]]:
        """Replay a checkpoint stream, preserving any names representable by the filesystem."""
        self._directories.seek(0)
        for line in self._directories:
            self._check_deadline()
            name, state, fingerprint, recheck = json.loads(line)
            yield Path(name), tuple(state), fingerprint, recheck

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
        path: Path,
        details: os.stat_result,
        parent: os.stat_result,
        *,
        visible: bool,
    ) -> _LinkGroup:
        """Record one physical entry against its inode's common evidence."""
        identity = details.st_dev, details.st_ino
        group = self._groups.get(identity)
        if group is None:
            group = self._groups[identity] = _LinkGroup(details, {})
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
                receiving the traversal root, entry path and same no-follow stat used for proof.
                Names influencing policy must be guarded at open, and checks depending on the
                names of ordinary hardlinks must use the final groups.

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
        self._directories.seek(0)
        self._directories.truncate()
        self._saw_scratch = False
        self._groups.clear()
        self._policy_directories.clear()
        self._unwitnessed_parents.clear()

        def visit(root, directory, base, expected=None):
            """Checkpoint one directory and close its handle before visiting children."""
            children = []
            retained = []
            recheck = False
            opened = (
                nullcontext(base)
                if expected is None
                else _open_alias_directory(directory.relative_to(root), self._FLAGS, base)
            )
            with ExitStack() as owner:
                try:
                    descriptor = owner.enter_context(opened)
                    before = os.fstat(descriptor)
                    current = directory.lstat()
                except (FileNotFoundError, NotADirectoryError):
                    if expected is None:
                        raise
                    self._unwitnessed_parents.add(directory.parent)
                    return
                if not os.path.samestat(before, current):
                    raise ValueError("Alias inventory directory changed.")
                if expected is not None and not os.path.samestat(before, expected):
                    self._unwitnessed_parents.add(directory.parent)
                    return
                state = _inventory_state(before)
                if directory == self._scratch:
                    if state[:5] != self._scratch_identity:
                        raise ValueError("Alias inventory scratch identity changed.")
                    self._saw_scratch = True
                if directory == root and self._roots.setdefault(root, state[:5]) != state[:5]:
                    raise ValueError("Alias inventory directory changed.")
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        self._check_deadline()
                        try:
                            details = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            recheck = True
                            continue
                        path = directory / entry.name
                        guarded = self._affects_policy(path, details)
                        if guarded:
                            self._policy_directories.add(directory)
                        if guarded or stat.S_ISDIR(details.st_mode) or details.st_nlink != 1:
                            retained.append((entry.name, _inventory_state(details)[:6]))
                        if stat.S_ISDIR(details.st_mode):
                            children.append((path, details))
                            continue
                        if observe is not None:
                            observe(root, path, details)
                        if stat.S_ISREG(details.st_mode):
                            if details.st_nlink > 1:
                                if (details.st_dev, details.st_ino) != (
                                    before.st_dev,
                                    entry.inode(),
                                ):
                                    raise ValueError(
                                        "Alias inventory requires physical directory entries."
                                    )
                                self._record(path, details, before, visible=True)
                            else:
                                recheck = True
            fingerprint = _directory_fingerprint(retained)
            del retained
            for path, details in children:
                self._check_deadline()
                if observe is not None:
                    observe(root, path, details)
                yield visit(root, path, base, details)
            self._record_directory(directory, state, fingerprint, recheck)

        for root in selected:
            self._check_deadline()
            with self._open_scan_root(root) as descriptor:
                _walk_alias_directories(visit(root, root, descriptor))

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
            for identity, group in self._groups.items()
            if not group.mixed
            and len(group.entries) != group.details.st_nlink
            and (relevant is None or any(relevant(path) for path in group.entries.values()))
        }
        seen = {state[:2] for _, state, _, _ in self._directory_records()}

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
                            group = self._record(path, details, before, visible=False)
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
                self._record_directory(directory, state, None, False)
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
        self, path: Path, state: tuple[int, ...], current: tuple[int, ...]
    ) -> None:
        """Keep bound identities fixed and rebuild observations for changed nested authority."""
        if path == self._scratch and current[:5] != self._scratch_identity:
            raise ValueError("Alias inventory scratch identity changed.")
        if state[:5] != current[:5]:
            if path in self._roots:
                raise ValueError("Alias inventory directory changed.")
            raise _AliasInventoryChanged("Alias inventory directory changed.")

    def _verify_directory_entries(
        self, path: Path, state: tuple[int, ...], fingerprint: str
    ) -> bool:
        """Compare relevant membership once the directory can be read locally without drift."""
        while time.monotonic() < self._deadline:
            descriptor = os.open(path, self._FLAGS)
            try:
                details = os.fstat(descriptor)
                if (details.st_dev, details.st_ino) != state[:2]:
                    raise ValueError("Alias inventory directory changed.")
                before = _inventory_state(details)
                self._check_directory_authority(path, state, before)
                retained = []
                complete = False
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        self._check_deadline()
                        try:
                            details = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            break
                        if self._tracks_entry(path / entry.name, details):
                            retained.append((entry.name, _inventory_state(details)[:6]))
                    else:
                        complete = True
                if complete:
                    after = _inventory_state(path.lstat())
                    self._check_directory_authority(path, state, after)
                    if before == after:
                        self._check_deadline()
                        return _directory_fingerprint(retained) == fingerprint
            finally:
                os.close(descriptor)
        raise TimeoutError(_UNSTABLE_INVENTORY)

    def _changed_directories(self, *, outside: tuple[Path, ...] = ()) -> set[Path]:
        """Find stale directory evidence outside any already replaced subtrees."""
        changed = {
            path
            for path in self._unwitnessed_parents
            if not any(path.is_relative_to(root) for root in outside)
        }
        for path, state, fingerprint, recheck in self._directory_records():
            if any(path.is_relative_to(root) for root in outside):
                continue
            try:
                after = _inventory_state(path.lstat())
                self._check_directory_authority(path, state, after)
                if fingerprint is not None and (state != after or recheck):
                    # A peer can add a link without updating this directory's timestamps.
                    if not self._verify_directory_entries(path, state, fingerprint):
                        changed.add(path)
                elif state != after:
                    raise _AliasInventoryChanged("Alias inventory entry changed.")
            except (_AliasInventoryChanged, FileNotFoundError, NotADirectoryError):
                if fingerprint is None or path in self._roots or path == self._scratch:
                    raise
                changed.add(path.parent)
        return changed

    def _changed_links(self, groups: Iterable[_LinkGroup]) -> set[Path]:
        """Check every known name of the given inodes and report their affected parents."""
        changed = set()
        for group in groups:
            self._check_deadline()
            if group.mixed:
                changed.update(name.parent for name in group.entries.values())
                continue
            state = _inventory_state(group.details)
            for path in group.entries.values():
                self._check_deadline()
                try:
                    if state == _inventory_state(path.lstat()):
                        continue
                except (FileNotFoundError, NotADirectoryError):
                    pass
                changed.update(name.parent for name in group.entries.values())
                break
        return changed

    def _repair(self, changed: set[Path]) -> tuple[tuple[Path, ...], tuple[_LinkGroup, ...]]:
        """Replace stale subtrees when their proofs can be composed without policy replay."""
        roots = tuple(sorted(path for path in changed if changed.isdisjoint(path.parents)))
        for root in roots:
            self._check_deadline()
            if (
                not any(root.is_relative_to(admitted) for admitted in self._roots)
                or self._scratch is not None
                and (root.is_relative_to(self._scratch) or self._scratch.is_relative_to(root))
                or self._guarded_entry is not None
                and any(self._guarded_entry(path) for path in (root, *root.parents))
                or any(path.is_relative_to(root) for path in self._policy_directories)
            ):
                raise _AliasInventoryChanged("Alias inventory requires fresh path classification.")

        retained = {}
        split = set()
        for identity, group in self._groups.items():
            self._check_deadline()
            remaining = {
                key: path
                for key, path in group.entries.items()
                if not any(path.is_relative_to(root) for root in roots)
            }
            if len(remaining) == len(group.entries):
                retained[identity] = group
            elif remaining:
                if group.visible != len(group.entries):
                    raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
                retained[identity] = _LinkGroup(group.details, remaining, len(remaining))
                split.add(identity)

        with self.open(self._deadline, guarded_entry=self._guarded_entry) as update:
            update._roots.update(self._roots)
            try:
                update._rescan(roots)
            except TimeoutError as error:
                raise TimeoutError(_UNSTABLE_INVENTORY) from error
            if update._policy_directories:
                raise _AliasInventoryChanged("Alias inventory requires fresh path classification.")
            if not split.issubset(update._groups):
                raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
            for identity, group in update._groups.items():
                self._check_deadline()
                previous = retained.get(identity)
                if previous is not None:
                    if (
                        previous.visible != len(previous.entries)
                        or _inventory_state(previous.details) != _inventory_state(group.details)
                        or not previous.entries.keys().isdisjoint(group.entries)
                    ):
                        raise _AliasInventoryChanged(
                            "Alias inventory requires fresh peer evidence."
                        )
                    group.entries.update(previous.entries)
                    group.visible += previous.visible
                if len(group.entries) != group.details.st_nlink:
                    raise _AliasInventoryChanged("Alias inventory requires fresh peer evidence.")
                retained[identity] = group
            self._groups = retained
            return roots, tuple(update._groups.values())

    def _rescan(self, roots: tuple[Path, ...]) -> None:
        """Repeat only the selected repair scans until they can close their local evidence."""
        while True:
            self._check_deadline()
            self.scan(roots)
            if not (self._changed_directories() or self._changed_links(self._groups.values())):
                return

    def verify(self) -> None:
        """Verify or repair a complete scan before exposing its groups to the caller.

        Raises:
            ValueError: Bound authority changes or the scan must be rebuilt with its policy.
            TimeoutError: The shared deadline expires.
            OSError: A retained directory or linked entry cannot be inspected.
        """
        changed = self._changed_directories() | self._changed_links(self._groups.values())
        if self._scratch is not None and not self._saw_scratch:
            raise ValueError("Alias inventory did not traverse the bound scratch directory.")
        if changed:
            repaired, _ = self._repair(changed)
            # Close retained evidence once more after the repair. Further repairs touch only
            # the subtrees and alias groups whose closing checks actually found a change.
            changed = self._changed_directories(outside=repaired) | self._changed_links(
                self._groups.values()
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
        for group in self._groups.values():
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

    def named_entry_guard(self, workspace: Path) -> Callable[[Path], bool]:
        """Compile a matcher for individual control entries at any workspace depth.

        Args:
            workspace (Path): Absolute root containing the protected names.

        Returns:
            Callable[[Path], bool]: A predicate matching control names and the final
                component of control directory paths within that workspace.
        """
        files = frozenset((*self.instruction_names, *self.files))
        directories = tuple(Path(name).parts for name in self.directories)
        directory_names = {parts[-1] for parts in directories}

        def guards(path: Path) -> bool:
            """Check whether this entry introduces a workspace control path."""
            name = path.name
            if name not in files and name not in directory_names:
                return False
            if not path.is_relative_to(workspace):
                return False
            relative = path.relative_to(workspace).parts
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
