"""Read ordinary file link counts in batches through Darwin's descriptor API."""

import ctypes
import os
import stat
import struct
import tempfile
import threading
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from .... import constants
from ....permissions.protection import (
    PRIVATE_READ_COMPONENTS,
    DirectoryEntries,
    DirectoryMembership,
    DirectoryMembershipReader,
)
from ....utils.path import ensure_private_directory, has_extended_access_acl
from .compat import prepare_census_library

_COMMON_ATTRIBUTES = 0xA204000B  # Returned, error, file ID, flags, type, device and name.
_FILE_LINK_COUNT = 1
_PACK_INVALID_ATTRIBUTES = 8
_REGULAR_NODE = 1
_DIRECTORY_NODE = 2
_SYMLINK_NODE = 5
_FIRMLINK = 0x00800000
_BULK_DIRECTORY_BYTES = 4096
_MEMBERSHIP_DIRECTORY_BYTES = 128
_DIRECTORY_MOUNT_STATUS = 4
_MOUNT_POINT = 1
_MAX_BULK_ENTRIES = 32_768
_BULK_BUFFER_BYTES = 64 * 1024
_ENTRY = struct.Struct("=7Ii4IQI")
_MEMBERSHIP_ATTRIBUTES = _COMMON_ATTRIBUTES | 0x00038000  # Owner, group and mode.
_MEMBERSHIP_ENTRY = struct.Struct("=7Ii7IQI")
_NAME_REFERENCE = struct.calcsize("=7I")
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_MEMBERSHIP_BYTES = 2 * 1024 * 1024
_WITNESS = struct.Struct("=Qi5I")
_NATIVE_TIMEOUT = -2
_DYLD_IMAGE_OVERRIDES = frozenset(
    {
        "DYLD_IMAGE_SUFFIX",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "DYLD_ROOT_PATH",
        "DYLD_VERSIONED_LIBRARY_PATH",
    }
)
_OVERRIDES_AT_IMPORT = not _DYLD_IMAGE_OVERRIDES.isdisjoint(os.environ)


@lru_cache(maxsize=1)
def _bulk_reader():
    """Resolve the native descriptor API without loading it on other backends."""
    try:
        read = ctypes.CDLL(None).getattrlistbulk
    except AttributeError:
        return None
    read.argtypes = (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
    )
    read.restype = ctypes.c_int
    return read


def _bulk_entry(
    buffer: ctypes.Array,
    layout: struct.Struct,
    common_mask: int,
    offset: int,
) -> tuple[str, tuple[int, ...], int] | None:
    """Decode one complete record without interpreting names as paths."""
    if offset + layout.size > len(buffer):
        return None
    fields = layout.unpack_from(buffer, offset)
    length, common, _, _, _, _, error, reference, name_size = fields[:9]
    end = offset + length
    start = offset + _NAME_REFERENCE + reference
    if (
        error
        or common & common_mask != common_mask
        or length < layout.size
        or end > len(buffer)
        or name_size <= 1
        or not offset + layout.size <= start <= end - name_size
        or buffer[start + name_size - 1] != b"\0"
    ):
        return None
    name = buffer[start : start + name_size - 1]
    if b"\0" in name or b"/" in name or name in (b".", b".."):
        return None
    return os.fsdecode(name), fields, end


def directory_inventory(
    deadline: float,
    monotonic: Callable[[], float],
) -> Callable[[int, os.stat_result], DirectoryEntries | None]:
    """Enumerate a pinned directory with same-volume single-link evidence for ordinary files.

    Args:
        deadline (float): Absolute monotonic limit shared by the alias inventory.
        monotonic (Callable[[], float]): The inventory's clock.

    Returns:
        Callable[[int, os.stat_result], DirectoryEntries | None]: Physical entry reader.
            Small directories and entries without sufficient native attributes use ordinary stat.
    """
    attributes = ctypes.create_string_buffer(
        struct.pack("=HH5I", 5, 0, _COMMON_ATTRIBUTES, 0, 0, _FILE_LINK_COUNT, 0)
    )
    buffers = threading.local()

    def entries(descriptor: int, details: os.stat_result) -> DirectoryEntries | None:
        """Read on a separate directory cursor so fallback can still start from its beginning."""
        if details.st_size < _BULK_DIRECTORY_BYTES:
            return None
        read = _bulk_reader()
        if read is None:
            return None
        buffer = getattr(buffers, "directory", None)
        if buffer is None:
            buffers.directory = buffer = ctypes.create_string_buffer(_BULK_BUFFER_BYTES)
        cursor = os.open(".", _DIRECTORY_FLAGS, dir_fd=descriptor)
        files = []
        try:
            device = details.st_dev & 0xFFFFFFFF
            while monotonic() < deadline:
                count = read(cursor, attributes, buffer, len(buffer), _PACK_INVALID_ATTRIBUTES)
                if count == 0:
                    return files
                if count < 0 or len(files) + count > _MAX_BULK_ENTRIES:
                    return None
                offset = 0
                for _ in range(count):
                    record = _bulk_entry(buffer, _ENTRY, _COMMON_ATTRIBUTES, offset)
                    if record is None:
                        return None
                    name, fields, offset = record
                    entry_device, kind, flags, inode, links = fields[9:]
                    single = bool(
                        fields[4] & _FILE_LINK_COUNT
                        and entry_device == device
                        and kind == _REGULAR_NODE
                        and not flags & _FIRMLINK
                        and links == 1
                    )
                    files.append((name, inode, single))
            raise TimeoutError("Alias inventory deadline expired.")
        finally:
            os.close(cursor)

    return entries


def _retain_stat(
    retained: DirectoryMembership,
    path: Path,
    name: str,
    info: os.stat_result,
    guard: Callable[[Path, str], bool],
) -> None:
    """Keep directory authority and every other entry relevant to aliases or named policy."""
    state = (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)
    if stat.S_ISDIR(info.st_mode):
        retained.append((name, state))
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or guard(path, name):
        retained.append((name, (*state, info.st_nlink)))


def _ordinary_membership(
    path: Path,
    descriptor: int,
    deadline: float,
    monotonic: Callable[[], float],
    guard: Callable[[Path, str], bool],
) -> DirectoryMembership | None:
    """Project small directories directly from stats without creating another cursor."""
    retained = []
    try:
        with os.scandir(descriptor) as entries:
            for entry in entries:
                if monotonic() >= deadline:
                    raise TimeoutError("Alias inventory deadline expired.")
                _retain_stat(retained, path, entry.name, entry.stat(follow_symlinks=False), guard)
    except FileNotFoundError:
        return None
    return retained


def _system_membership(
    deadline: float,
    monotonic: Callable[[], float],
    guard: Callable[[Path, str], bool],
) -> DirectoryMembershipReader | None:
    """Project closing metadata through the system API when the packaged reader cannot load."""
    read = _bulk_reader()
    if read is None:
        return None
    attributes = ctypes.create_string_buffer(
        struct.pack(
            "=HH5I",
            5,
            0,
            _MEMBERSHIP_ATTRIBUTES,
            0,
            _DIRECTORY_MOUNT_STATUS,
            _FILE_LINK_COUNT,
            0,
        )
    )
    buffers = threading.local()

    def membership(
        path: Path,
        descriptor: int,
        details: os.stat_result,
    ) -> DirectoryMembership | None:
        """Retain complete native attributes or request an ordinary recheck."""
        if details.st_size < _MEMBERSHIP_DIRECTORY_BYTES:
            return _ordinary_membership(path, descriptor, deadline, monotonic, guard)
        buffer = getattr(buffers, "membership", None)
        if buffer is None:
            buffers.membership = buffer = ctypes.create_string_buffer(_BULK_BUFFER_BYTES)
        retained = []
        seen = 0
        device = details.st_dev & 0xFFFFFFFF
        while monotonic() < deadline:
            count = read(descriptor, attributes, buffer, len(buffer), _PACK_INVALID_ATTRIBUTES)
            if count == 0:
                return retained
            seen += count
            if count < 0 or seen > _MAX_BULK_ENTRIES:
                return None
            offset = 0
            for _ in range(count):
                record = _bulk_entry(buffer, _MEMBERSHIP_ENTRY, _MEMBERSHIP_ATTRIBUTES, offset)
                if record is None:
                    return None
                name, fields, offset = record
                source, kind, owner, group, mode, flags, inode, links = fields[9:]
                if source == device and not flags & _FIRMLINK:
                    state = (details.st_dev, inode, mode, owner, group)
                    if (
                        kind == _DIRECTORY_NODE
                        and stat.S_ISDIR(mode)
                        and fields[3] & _DIRECTORY_MOUNT_STATUS
                        and not links & _MOUNT_POINT
                    ):
                        retained.append((name, state))
                        continue
                    if (
                        (
                            (kind == _REGULAR_NODE and stat.S_ISREG(mode))
                            or (kind == _SYMLINK_NODE and stat.S_ISLNK(mode))
                        )
                        and fields[4] & _FILE_LINK_COUNT
                        and links == 1
                    ):
                        if kind != _REGULAR_NODE or guard(path, name):
                            retained.append((name, (*state, links)))
                        continue
                # Darwin does not always return the physical identity of a hardlink or mount.
                try:
                    info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                except FileNotFoundError:
                    return None
                _retain_stat(retained, path, name, info, guard)
        raise TimeoutError("Alias inventory deadline expired.")

    return membership


@contextmanager
def _library_parent(directory: Path) -> Generator[int, None, None]:
    """Pin the parent and exclude untrusted pathname replacement throughout its ancestry."""
    if not directory.is_absolute() or ".." in directory.parts or directory == directory.parent:
        raise ValueError("Native inventory needs an absolute, dedicated library directory.")
    owners = {0, os.getuid()}
    descriptor = os.open(directory.anchor, _DIRECTORY_FLAGS)
    try:
        for component in (*directory.parts[1:-1], None):
            details = os.fstat(descriptor)
            if (
                details.st_uid not in owners
                or details.st_mode & constants.GROUP_AND_OTHER_WRITE_MODE_MASK
                or has_extended_access_acl(descriptor, ignore_darwin_denies=True)
            ):
                raise ValueError("Native inventory library ancestry is writable by other users.")
            if component is not None:
                child = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


@lru_cache(maxsize=1)
def _membership_reader(directory: Path):
    """Map only a checked package image beneath the protected home storage root."""
    if _OVERRIDES_AT_IMPORT or not _DYLD_IMAGE_OVERRIDES.isdisjoint(os.environ):
        raise OSError("Native inventory cannot use active loader overrides.")
    with _library_parent(directory) as parent:
        ensure_private_directory(directory, anchor=(directory.parent, parent))
        with tempfile.TemporaryDirectory(prefix="census-", dir=directory) as name:
            library = prepare_census_library(Path(name))
            read = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL).loop_directory_membership
    read.argtypes = (
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
    )
    read.restype = ctypes.c_int
    return read


def closing_inventory(
    deadline: float,
    monotonic: Callable[[], float],
    guard: Callable[[Path, str], bool],
    control_names: Collection[str],
    library_directory: Path,
) -> DirectoryMembershipReader | None:
    """Provide complete retained membership in batches for one combined closing check.

    Args:
        deadline (float): Absolute limit shared with the opening proof.
        monotonic (Callable[[], float]): The inventory's clock.
        guard (Callable[[Path, str], bool]): Exact policy for named special entries.
        control_names (Collection[str]): All candidate policy-controlled basenames.
        library_directory (Path): Protected, backend-owned home storage for the verified image.

    Returns:
        DirectoryMembershipReader | None: Thread-safe evidence reader from the reviewed image or
            the built-in system API. Incomplete evidence uses the ordinary descriptor-based walk.
    """
    try:
        read = _membership_reader(library_directory)
    except (AttributeError, OSError, ValueError):
        return _system_membership(deadline, monotonic, guard)
    names = {os.fsencode(name.casefold()) for name in (*PRIVATE_READ_COMPONENTS, *control_names)}
    candidates = (ctypes.c_char_p * len(names))(*names)
    buffers = threading.local()

    def membership(
        path: Path,
        descriptor: int,
        details: os.stat_result,
    ) -> DirectoryMembership | None:
        """Consume the fresh cursor and apply the exact guard to possible matches."""
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Alias inventory deadline expired.")
        buffer = getattr(buffers, "membership", None)
        if buffer is None:
            buffers.membership = buffer = ctypes.create_string_buffer(_MEMBERSHIP_BYTES)
        used = read(
            descriptor,
            details.st_dev,
            candidates,
            len(candidates),
            buffer,
            len(buffer),
            _MAX_BULK_ENTRIES,
            remaining,
        )
        if used == _NATIVE_TIMEOUT or monotonic() >= deadline:
            raise TimeoutError("Alias inventory deadline expired.")
        if not 0 <= used <= len(buffer):
            return None
        retained = []
        offset = 0
        while offset < used:
            if used - offset < _WITNESS.size:
                return None
            inode, device, mode, owner, group, links, length = _WITNESS.unpack_from(buffer, offset)
            offset += _WITNESS.size
            end = offset + length
            if not length or end > used:
                return None
            name = os.fsdecode(buffer[offset:end])
            offset = end
            if stat.S_ISDIR(mode):
                retained.append((name, (device, inode, mode, owner, group)))
            elif not stat.S_ISREG(mode) or links != 1 or guard(path, name):
                retained.append((name, (device, inode, mode, owner, group, links)))
        return retained

    return membership
