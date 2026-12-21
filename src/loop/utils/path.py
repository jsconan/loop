"""Provide private directory preparation and repository-aware path utilities."""

import ctypes
import errno
import os
import stat
import struct
import sys
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from functools import cache
from importlib import import_module
from pathlib import Path

from pathspec import GitIgnoreSpec

from .. import constants
from .models import IgnoreRule, IgnoreRules

_DARWIN_EXTENDED_ACL_TYPE = 0x100
_DARWIN_FIRST_ACL_ENTRY = 0
_DARWIN_NEXT_ACL_ENTRY = -1
_DARWIN_ACL_DENY = 2
_DARWIN_RETURNED_ATTRIBUTES = 0x80000000
_DARWIN_VOLUME_INFO = 0x80000000
_DARWIN_VOLUME_UUID = 0x00040000
_DARWIN_VOLUME_REQUEST = struct.pack(
    "=HH5I",
    5,
    0,
    _DARWIN_RETURNED_ATTRIBUTES,
    _DARWIN_VOLUME_INFO | _DARWIN_VOLUME_UUID,
    0,
    0,
    0,
)
_DARWIN_VOLUME_RESULT = struct.Struct("=6I16s")
_DARWIN_COPYFILE_XATTR = 1 << 2
_DARWIN_COPYFILE_DATA = 1 << 3


class PathIdentityChangedError(RuntimeError):
    """Report that an opened filesystem object lost its expected path identity."""


def walk_tree(root: Path) -> Generator[Path]:
    """Yield paths as they are found without descending into symbolic links.

    Close the generator after an early stop to release the active directory scan.

    Args:
        root (Path): File or directory to walk.

    Yields:
        Path: The root and each discovered directory entry.

    Raises:
        OSError: A path or directory could not be inspected.
    """
    yield root
    pending = [root]
    while pending:
        directory = pending.pop()
        if not stat.S_ISDIR(directory.lstat().st_mode):
            continue
        with os.scandir(directory) as entries:
            for entry in entries:
                child = directory / entry.name
                yield child
                if entry.is_dir(follow_symlinks=False):
                    pending.append(child)


def find_posix_mount_within(root: Path) -> Path | None:
    """Find a visible filesystem boundary using POSIX directory identity.

    Args:
        root (Path): Canonical directory to inspect, including the root itself.

    Returns:
        Path | None: A mount point or entry on another device, if found.

    Raises:
        OSError: The tree could not be inspected.
    """
    device = root.lstat().st_dev
    with closing(walk_tree(root)) as entries:
        for path in entries:
            details = path.lstat()
            if details.st_dev != device or (stat.S_ISDIR(details.st_mode) and path.is_mount()):
                return path
    return None


def path_entry_exists(path: Path, *, dir_fd: int) -> bool:
    """Check whether a directory entry exists without following its final symlink.

    Args:
        path (Path): Entry name relative to the selected directory.
        dir_fd (int): Selected directory descriptor.

    Returns:
        bool: Whether the entry exists, including a dangling symbolic link.

    Raises:
        OSError: An error other than a missing entry prevents the check.
    """
    try:
        os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def open_selected_file(root: Path, path: Path, identity: tuple[int, int]) -> int:
    """Open an identity-bound file through no-follow directory descriptors.

    Args:
        root (Path): Absolute real directory authorizing the selected file.
        path (Path): Absolute file path strictly below that directory.
        identity (tuple[int, int]): Expected file device and inode.

    Returns:
        int: Open read descriptor owned by the caller.

    Raises:
        ValueError: The selected path is not strictly inside the absolute root.
        OSError: A directory or file is unavailable, aliased, or changed during opening.
    """
    if not root.is_absolute() or not path.is_absolute():
        raise ValueError("Selected file requires absolute paths.")
    relative = path.relative_to(root)
    if not relative.parts or ".." in relative.parts:
        raise ValueError("Selected file must be inside its root.")
    access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    flags = access | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    before = root.lstat()
    with ExitStack() as stack:
        directory = os.open(root, flags)
        stack.callback(os.close, directory)
        bound = os.fstat(directory)
        if not stat.S_ISDIR(before.st_mode) or (before.st_dev, before.st_ino) != (
            bound.st_dev,
            bound.st_ino,
        ):
            raise OSError("Selected file root changed before opening.")
        for part in relative.parts[:-1]:
            directory = os.open(part, flags, dir_fd=directory)
            stack.callback(os.close, directory)
        descriptor = os.open(
            relative.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=directory,
        )
        try:
            details = os.fstat(descriptor)
            if (details.st_dev, details.st_ino) != identity:
                raise OSError("Selected file changed before opening.")
        except BaseException:
            os.close(descriptor)
            raise
        return descriptor


@contextmanager
def open_selected_parent(path: Path, identity: tuple[int, int] | None = None) -> Generator[int]:
    """Pin a real parent directory for a descriptor-relative filesystem operation.

    Args:
        path (Path): Absolute normalized destination below the filesystem root.
        identity (tuple[int, int] | None): Authorized parent device/inode, when already bound.

    Yields:
        int: Parent descriptor valid only inside the context.

    Raises:
        ValueError: The path is relative, root-only or contains parent traversal.
        OSError: An ancestor is a symlink or cannot be opened.
        PathIdentityChangedError: The selected parent no longer has its authorized identity.
    """
    if not path.is_absolute() or path == Path(path.anchor) or ".." in path.parts:
        raise ValueError("Selected mutation requires an absolute normalized file path.")
    access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    flags = access | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    with ExitStack() as stack:
        directory = os.open(path.anchor, flags)
        stack.callback(os.close, directory)
        for part in path.parent.parts[1:]:
            directory = os.open(part, flags, dir_fd=directory)
            stack.callback(os.close, directory)
        bound = os.fstat(directory)
        current = path.parent.lstat()
        if (bound.st_dev, bound.st_ino) != (current.st_dev, current.st_ino) or (
            identity is not None and (bound.st_dev, bound.st_ino) != identity
        ):
            raise PathIdentityChangedError(
                "The target parent changed after approval; mutation was cancelled.",
            )
        yield directory


def ensure_private_directory(
    path: Path,
    *,
    create: bool = True,
    anchor: tuple[Path, int] | None = None,
) -> None:
    """Create or validate a private directory without following symbolic path components.

    Create missing parents with mode ``0700`` using no-follow, directory-relative operations.
    Use search-only directory descriptors when available so traversal does not require permission
    to list ancestor directories. On Linux, open the final directory for reading so its access
    list can be inspected by descriptor.
    Require the selected directory to have mode ``0700`` and belong to the current user.
    Refuse unsafe existing directories without changing them, and verify the final path still
    names the opened directory.

    Args:
        path (Path): Absolute canonical directory path to create or validate.
        create (bool): Create missing components when true; otherwise require existing storage.
        anchor (tuple[Path, int] | None): Approved directory pathname and open descriptor used
            instead of traversing from ``/``. The caller retains ownership of the descriptor.

    Raises:
        ValueError: The path is relative, aliased, not a directory, not private, or owned by
            another user.
        OSError: Directory creation or inspection fails.
    """
    with open_private_directory(path, create=create, anchor=anchor):
        pass


@contextmanager
def open_private_directory(
    path: Path,
    *,
    create: bool = False,
    anchor: tuple[Path, int] | None = None,
    readable: bool = False,
) -> Generator[int]:
    """Open and hold a validated private directory without following aliases.

    Args:
        path (Path): Absolute canonical path to validate.
        create (bool): Create missing private directories when true.
        anchor (tuple[Path, int] | None): Approved containing directory and its held descriptor.
        readable (bool): Open the final directory for reads as well as traversal.

    Yields:
        int: Validated directory descriptor, closed when the context exits.

    Raises:
        ValueError: The directory is aliased, accessible to other users, or otherwise unsafe.
        OSError: The path cannot be opened, created, or inspected.
    """
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Path must be a private real directory.")
    search_access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    common_flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    search_flags = search_access | common_flags
    final_flags = (
        os.O_RDONLY if readable or search_access == getattr(os, "O_PATH", None) else search_access
    ) | common_flags
    components = path.parts[1:]
    if anchor is None:
        descriptor = os.open(path.anchor, search_flags if components else final_flags)
    else:
        root, approved = anchor
        current = root.lstat()
        bound = os.fstat(approved)
        if (
            not root.is_absolute()
            or root.resolve(strict=True) != root
            or not path.is_relative_to(root)
            or not stat.S_ISDIR(bound.st_mode)
            or (bound.st_dev, bound.st_ino) != (current.st_dev, current.st_ino)
        ):
            raise ValueError("Approved directory authority changed.")
        components = path.relative_to(root).parts
        descriptor = os.dup(approved)
    try:
        for index, component in enumerate(components):
            flags = final_flags if index == len(components) - 1 else search_flags
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, mode=constants.PRIVATE_DIRECTORY_MODE, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        bound = os.fstat(descriptor)
        details = path.lstat()
        if (
            path.resolve(strict=True) != path
            or not stat.S_ISDIR(details.st_mode)
            or details.st_uid != os.getuid()
            or stat.S_IMODE(details.st_mode) != constants.PRIVATE_DIRECTORY_MODE
            or (details.st_dev, details.st_ino) != (bound.st_dev, bound.st_ino)
            or has_extended_access_acl(descriptor)
        ):
            raise ValueError("Path must be a private real directory.")
        yield descriptor
    finally:
        os.close(descriptor)


def filesystem_uuid(descriptor: int) -> str | None:
    """Read the persistent filesystem UUID for an open directory where supported.

    Args:
        descriptor (int): Open descriptor referring to the directory whose volume is queried.

    Returns:
        str | None: Volume UUID as hexadecimal digits, or None when unavailable.
    """
    if sys.platform != "darwin":
        return None
    reader = getattr(ctypes.CDLL(None), "fgetattrlist", None)
    if reader is None:
        return None
    reader.argtypes = (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    )
    reader.restype = ctypes.c_int
    response = ctypes.create_string_buffer(_DARWIN_VOLUME_RESULT.size)
    if reader(descriptor, _DARWIN_VOLUME_REQUEST, response, len(response), 0):
        return None
    length, _, volume, _, _, _, identifier = _DARWIN_VOLUME_RESULT.unpack(response.raw)
    if length != len(response) or not volume & _DARWIN_VOLUME_UUID or not any(identifier):
        return None
    return identifier.hex()


@cache
def _darwin_file_copier() -> Callable[[int, int, None, int], int]:
    """Load the descriptor-based macOS file copy API once per process."""
    copier = ctypes.CDLL(None, use_errno=True).fcopyfile
    copier.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    copier.restype = ctypes.c_int
    return copier


def copy_darwin_file_data(source: int, destination: int, *, directory: bool) -> None:
    """Copy macOS file data and extended attributes through already-open descriptors.

    Copy extended attributes, including file resource forks, without transferring ACLs,
    ownership, or mode bits. Copy only extended attributes for directory descriptors.

    Args:
        source (int): Open descriptor referring to the selected source.
        destination (int): Open descriptor referring to the fresh destination.
        directory (bool): Whether the descriptors refer to directories.

    Raises:
        OSError: macOS could not complete the copy.
    """
    flags = _DARWIN_COPYFILE_XATTR | (0 if directory else _DARWIN_COPYFILE_DATA)
    if _darwin_file_copier()(source, destination, None, flags):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def has_extended_access_acl(descriptor: int, *, ignore_darwin_denies: bool = False) -> bool:
    """Inspect an open file or directory for an extended access control list.

    Args:
        descriptor (int): Open descriptor referring to the file or directory to inspect.
        ignore_darwin_denies (bool): Ignore Darwin entries that only remove access rights.

    Returns:
        bool: Whether an extended access control list is present, excluding Linux default ACLs.

    Raises:
        OSError: The access control list cannot be inspected safely.
    """
    if sys.platform == "darwin":
        native = ctypes.CDLL(None, use_errno=True)
        native.acl_get_fd_np.argtypes = [ctypes.c_int, ctypes.c_int]
        native.acl_get_fd_np.restype = ctypes.c_void_p
        native.acl_get_entry.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        native.acl_free.argtypes = [ctypes.c_void_p]
        acl = native.acl_get_fd_np(descriptor, _DARWIN_EXTENDED_ACL_TYPE)
        if not acl:
            if ctypes.get_errno() == errno.ENOENT:
                return False
            raise OSError(ctypes.get_errno(), "Cannot validate private directory access list.")
        try:
            entry = ctypes.c_void_p()
            index = _DARWIN_FIRST_ACL_ENTRY
            while True:
                result = native.acl_get_entry(acl, index, ctypes.byref(entry))
                if result < 0:
                    error = ctypes.get_errno()
                    if error != errno.EINVAL:
                        raise OSError(error, "Cannot inspect private directory access list.")
                    return False
                if not ignore_darwin_denies:
                    return True
                native.acl_get_tag_type.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                native.acl_get_tag_type.restype = ctypes.c_int
                tag = ctypes.c_int()
                if native.acl_get_tag_type(entry, ctypes.byref(tag)) < 0:
                    raise OSError(ctypes.get_errno(), "Cannot classify directory access list.")
                if tag.value != _DARWIN_ACL_DENY:
                    return True
                index = _DARWIN_NEXT_ACL_ENTRY
        finally:
            native.acl_free(acl)
    try:
        return bool(os.getxattr(descriptor, "system.posix_acl_access"))
    except OSError as error:
        if error.errno == errno.EBADF:
            # Linux O_PATH descriptors need their held inode's procfs magic link.
            link = f"/proc/self/fd/{descriptor}"
            held = os.fstat(descriptor)
            linked = os.stat(link)
            identity = (held.st_dev, held.st_ino, stat.S_IFMT(held.st_mode))
            if (linked.st_dev, linked.st_ino, stat.S_IFMT(linked.st_mode)) != identity:
                raise OSError(errno.ESTALE, "Access-list descriptor target changed.")
            try:
                acl = os.getxattr(link, "system.posix_acl_access")
            except OSError as fallback:
                if fallback.errno not in (errno.ENODATA, errno.ENOTSUP):
                    raise
                acl = b""
            linked = os.stat(link)
            if (linked.st_dev, linked.st_ino, stat.S_IFMT(linked.st_mode)) != identity:
                raise OSError(errno.ESTALE, "Access-list descriptor target changed.")
            return bool(acl)
        if error.errno not in (errno.ENODATA, errno.ENOTSUP):
            raise
        return False


@contextmanager
def private_directory_lock(directory: Path, name: str) -> Generator[int]:
    """Hold a nonblocking native advisory lock outside an untrusted writable leaf.

    Args:
        directory (Path): Existing harness-owned private lock directory.
        name (str): Single lock filename controlled by the harness.

    Yields:
        int: Close-on-exec lock descriptor, retained until the context settles.

    Raises:
        BlockingIOError: Another cooperating owner holds this lock.
        ValueError: The directory, filename, or existing lock is unsafe.
        OSError: Native inspection or locking fails.
    """
    try:
        locking = import_module("fcntl")
    except ModuleNotFoundError as error:
        raise OSError(errno.ENOTSUP, "Native session ownership requires macOS or Linux.") from error
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Invalid ownership lock name.")
    ensure_private_directory(directory, create=False)
    parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        descriptor = os.open(
            name,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
            constants.PRIVATE_FILE_MODE,
            dir_fd=parent,
        )
        try:
            bound = os.fstat(descriptor)
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if (
                not stat.S_ISREG(bound.st_mode)
                or bound.st_uid != os.getuid()
                or stat.S_IMODE(bound.st_mode) != constants.PRIVATE_FILE_MODE
                or bound.st_nlink != 1
                or (bound.st_dev, bound.st_ino) != (current.st_dev, current.st_ino)
            ):
                raise ValueError("Unsafe ownership lock.")
            locking.flock(descriptor, locking.LOCK_EX | locking.LOCK_NB)
            yield descriptor
        finally:
            os.close(descriptor)
    finally:
        os.close(parent)


def canonical_path(path: Path | str) -> str:
    """Return an absolute normalized path without requiring it to exist.

    Args:
        path (Path | str): Filesystem path to normalize.

    Returns:
        str: Absolute canonical representation.
    """
    candidate = Path(path)
    if candidate.exists() or candidate.is_symlink():
        return str(candidate.resolve())
    return str(candidate.parent.resolve() / candidate.name)


def find_project_root(working_directory: Path | str) -> Path | None:
    """Return the closest Git project root containing the working directory.

    Args:
        working_directory (Path | str): Directory from which to search upward.

    Returns:
        Path | None: The closest directory containing a ``.git`` marker, or ``None`` when no
        project root is found.
    """
    working_directory = Path(working_directory)
    for directory in (working_directory, *working_directory.parents):
        if (directory / constants.GIT_DIRECTORY).exists():
            return directory
    return None


def _read_ignore_file(path: Path) -> str | None:
    """Read an existing ignore file for a caller with its own filesystem authority."""
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _load_ignore_rules(
    directory: Path,
    rules: IgnoreRules,
    read_ignore: Callable[[Path], str | None],
) -> None:
    """Add ignore files in a directory to their active hierarchical rule sets."""
    for filename in constants.IGNORE_FILENAMES:
        ignore_file = directory / filename
        if (content := read_ignore(ignore_file)) is not None:
            rules[filename].append(
                (
                    directory,
                    GitIgnoreSpec.from_lines(content.splitlines()),
                ),
            )


def _ignore_decision(path: Path, is_directory: bool, rules: list[IgnoreRule]) -> bool | None:
    """Return the last matching decision from one hierarchical ignore source."""
    decision = None
    for base, spec in rules:
        relative_path = path.relative_to(base).as_posix()
        if is_directory:
            relative_path += "/"
        result = spec.check_file(relative_path)
        if result.include is not None:
            decision = result.include
    return decision


def _is_ignored(path: Path, is_directory: bool, rules: IgnoreRules) -> bool:
    """Evaluate a path against already-loaded Git and agent ignore rules."""
    if is_directory and path.name in {
        constants.GIT_DIRECTORY.name,
        constants.APP_DIRECTORY.name,
    }:
        return True

    agent_decision = _ignore_decision(path, is_directory, rules[constants.AGENT_IGNORE_FILENAME])
    if agent_decision is not None:
        return agent_decision
    return _ignore_decision(path, is_directory, rules[constants.GIT_IGNORE_FILENAME]) is True


def _ignore_scope(
    path: Path,
    root: Path,
    read_ignore: Callable[[Path], str | None],
) -> tuple[Path | None, IgnoreRules]:
    """Collect parent rules until the target or its first ignored ancestor."""
    relative = path.relative_to(root)
    rules = {filename: [] for filename in constants.IGNORE_FILENAMES}
    directory = root
    _load_ignore_rules(directory, rules, read_ignore)
    for index, part in enumerate(relative.parts):
        candidate = directory / part
        is_directory = candidate.is_dir()
        if _is_ignored(candidate, is_directory, rules):
            return candidate, rules
        directory = candidate
        if index < len(relative.parts) - 1 and is_directory:
            _load_ignore_rules(directory, rules, read_ignore)
    return None, rules


def is_path_ignored(
    path: Path | str,
    root: Path | str | None = None,
    *,
    read_ignore: Callable[[Path], str | None] = _read_ignore_file,
) -> bool:
    """Return whether an explicit path is excluded by scoped ignore files.

    Rules are loaded from the supplied root through the path's parent. When no
    root is supplied, the closest Git project root is used, falling back to the
    path's parent directory outside a repository. Ignored parent directories
    stop rule discovery, matching recursive traversal behavior.

    Args:
        path (Path | str): File or directory to evaluate.
        root (Path | str | None): Optional boundary for hierarchical ignore-file discovery.
        read_ignore (Callable[[Path], str | None]): Read one allowed ignore file or skip it.
            By default, read existing files under the caller's filesystem authority.

    Returns:
        bool: Whether ``.gitignore``, higher-priority ``.agentignore``, or Git metadata
        exclusion hides the path.

    Raises:
        ValueError: If the path is outside the supplied root.
    """
    return first_ignored_path(path, root, read_ignore=read_ignore) is not None


def first_ignored_path(
    path: Path | str,
    root: Path | str | None = None,
    *,
    read_ignore: Callable[[Path], str | None] = _read_ignore_file,
) -> Path | None:
    """Return the first ignored component between the scope root and a selected path.

    Args:
        path (Path | str): File or directory to evaluate.
        root (Path | str | None): Ignore-rule scope, or None to use the nearest project.
        read_ignore (Callable[[Path], str | None]): Reader that limits ignore-file access.

    Returns:
        Path | None: First excluded path, if any, before consulting its rules or descendants.

    Raises:
        ValueError: The path lies outside the supplied root.
    """
    path = Path(path).resolve()
    root = Path(root).resolve() if root is not None else find_project_root(path.parent)
    ignored, _ = _ignore_scope(path, root or path.parent, read_ignore)
    return ignored


def _iter_visible_paths(
    folder: Path,
    recursive: bool,
    rules: IgnoreRules,
    read_ignore: Callable[[Path], str | None],
    allowed: Callable[[Path], bool] | None,
) -> Iterator[Path]:
    """Yield visible child paths, pruning ignored directories during recursion."""
    for entry in folder.iterdir():
        if allowed is not None and not allowed(entry):
            continue
        is_directory = entry.is_dir()
        if _is_ignored(entry, is_directory, rules):
            continue
        yield entry
        if recursive and is_directory and not entry.is_symlink():
            nested_rules = {name: active.copy() for name, active in rules.items()}
            _load_ignore_rules(entry, nested_rules, read_ignore)
            yield from _iter_visible_paths(entry, True, nested_rules, read_ignore, allowed)


def iter_visible_paths(
    folder: Path | str,
    recursive: bool = False,
    *,
    root: Path | None = None,
    read_ignore: Callable[[Path], str | None] = _read_ignore_file,
    allowed: Callable[[Path], bool] | None = None,
) -> Iterator[Path]:
    """Yield non-ignored paths immediately below a folder or throughout its tree.

    Hierarchical ``.gitignore`` and ``.agentignore`` files use Git pattern syntax,
    with agent-specific decisions taking precedence. Git metadata directories are
    always omitted, ignored directories are not traversed, and symbolic-link
    directories are listed without being followed.

    Args:
        folder (Path | str): Directory whose visible children should be discovered.
        recursive (bool): Whether to traverse visible child directories recursively.
        root (Path | None): Bound ignore scope for the folder. None selects the nearest
            Git project or the folder itself outside a project.
        read_ignore (Callable[[Path], str | None]): Read one allowed ignore file or skip it.
            By default, read existing files under the caller's filesystem authority.
        allowed (Callable[[Path], bool] | None): Limit the entries inspected and directories
            traversed. None uses the caller's existing filesystem authority.

    Yields:
        Path: Visible files and directories as absolute paths.

    Raises:
        ValueError: The folder lies outside the supplied root.
    """
    folder = Path(folder).resolve()
    root = root.resolve() if root is not None else find_project_root(folder) or folder
    ignored, rules = _ignore_scope(folder, root, read_ignore)
    if ignored is None:
        if folder != root:
            _load_ignore_rules(folder, rules, read_ignore)
        yield from _iter_visible_paths(folder, recursive, rules, read_ignore, allowed)


def filter_paths_by_globs(
    paths: Iterable[Path],
    root: Path | str,
    patterns: Sequence[str] | None,
) -> Iterator[Path]:
    """Yield entries whose root-relative spellings match a supplied Git-style glob.

    Args:
        paths (Iterable[Path]): Discovered absolute paths under the canonical root.
        root (Path | str): Canonical root used to derive portable relative names.
        patterns (Sequence[str] | None): Inclusive Git-style globs, or ``None`` to include all.

    Yields:
        Path: Candidate paths selected by at least one pattern, or every path without patterns.
    """
    if not patterns:
        yield from paths
        return
    spec = GitIgnoreSpec.from_lines(patterns)
    root = Path(root)
    for path in paths:
        if spec.match_file(path.relative_to(root).as_posix()):
            yield path
