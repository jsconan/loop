"""Authenticate persisted Linux generation records and their complete original inventory."""

import os
import re
import stat
import time
from pathlib import Path

from .... import constants
from ....constants import MAX_NATIVE_INSTALLATION_ENTRIES
from ....utils.json import load_unique_json
from .admission import GenerationAdmission
from .audit import AUDIT_ARTIFACT
from .constants import (
    INITIAL_USER_NAMESPACE_UID_MAP,
    MANAGEMENT_RECORD_NAME,
    OUTPUT_VIEW_FILENAME,
    PROC_BOOT_ID_PATH,
    PROC_UID_MAP_PATH,
    SYSTEM_RUNTIME_DIRECTORY,
)
from .host import HostFile, bind_host_file, verify_host_files
from .installation import _UNIT_DIRECTORY, GenerationLifecycle
from .receiver_python import PYTHON_LAUNCHER_FILENAME

MAX_MANAGEMENT_RECORD_BYTES = 65_536
_MAX_BOOT_RECORD_BYTES = 4_096


def _boot_authority(generation: str, record: HostFile) -> tuple[HostFile, dict] | None:
    """Bind optional root-owned current-boot identities to the durable record."""
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,127}", generation) is None:
        raise ValueError("Invalid native boot generation.")
    marker = SYSTEM_RUNTIME_DIRECTORY / f"{constants.NATIVE_UNIT_PREFIX}{generation}.boot"
    if not marker.exists() and not marker.is_symlink():
        return None
    authority = bind_host_file(marker)
    if (
        authority.path != marker
        or stat.S_IMODE(authority.identity[2]) != constants.READ_ONLY_FILE_MODE
        or authority.identity[4] > _MAX_BOOT_RECORD_BYTES
    ):
        raise ValueError("Invalid native boot authority.")
    with authority.open_verified() as descriptor:
        data = os.pread(descriptor, _MAX_BOOT_RECORD_BYTES + 1, 0)
    value = load_unique_json(data, duplicate_message="Duplicate native boot field.")
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "generation", "record", "boot", "namespace", "files"}
        or not isinstance(value["schema"], int)
        or isinstance(value["schema"], bool)
        or value["schema"] != 1
        or value["generation"] != generation
        or value["record"] != record.digest
        or value["boot"] != PROC_BOOT_ID_PATH.read_text(encoding="ascii").strip()
        or not isinstance(value["namespace"], list)
        or len(value["namespace"]) != 2
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item <= 0
            for item in value["namespace"]
        )
        or not isinstance(value["files"], dict)
        or set(value["files"]) != {"slice_unit", "socket_unit", "service_unit"}
    ):
        raise ValueError("Native boot authority differs from this installation or boot.")
    with authority.open_verified(), record.open_verified():
        return authority, value


def _check_deadline(deadline: float | None) -> None:
    """Stop record reconstruction when its optional deadline expires."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Native installation record deadline expired.")


def _validate_private_inventory(
    record: Path,
    installed: GenerationLifecycle,
    deadline: float | None,
) -> None:
    """Reject unexpected names below the protected generation record."""
    root = record.parent
    expected = {root, record, *(bound.path for bound in installed.artifacts.values())}
    expected.update(
        bound.path
        for bound in (installed.lock, installed.compiler_lock, installed.config.reservation)
        if bound.path.is_relative_to(root)
    )
    for path in tuple(expected):
        parent = path.parent
        if parent not in expected and parent.is_relative_to(root):
            while parent not in expected:
                expected.add(parent)
                parent = parent.parent
    for count, path in enumerate(root.rglob("*"), 1):
        _check_deadline(deadline)
        if count > MAX_NATIVE_INSTALLATION_ENTRIES or path not in expected:
            raise ValueError("Unknown private management inventory; authority retained.")


def revalidate_admitted_generation(
    installed: GenerationLifecycle,
    authority: HostFile,
    deadline: float,
) -> None:
    """Keep the same authenticated generation across one receive and dispatch.

    Revalidate each protected parent once and use the original inode and digest for every file.
    The caller still verifies launch artifacts when pinning them through the setup boundary.

    Args:
        installed (GenerationLifecycle): The original fully authenticated inventory.
        authority (HostFile): Exact protected management record authenticated at admission.
        deadline (float): Original preparation deadline.

    Raises:
        ValueError: The record, an admitted file, or its protected ancestry changed.
        OSError: Earlier authority is no longer available.
        TimeoutError: Verification exceeds the preparation deadline.
    """
    bindings = (
        *installed.artifacts.values(),
        *installed.files.values(),
        installed.config.slice_unit,
        installed.config.reservation,
        installed.compiler_lock,
        installed.lock,
        installed.helper,
    )
    verify_host_files((*bindings, authority), deadline=deadline)
    _validate_private_inventory(authority.path, installed, deadline)
    with authority.open_verified(deadline=deadline):
        pass


def read_generation(
    record: Path,
    *,
    partial: bool = False,
    boot_recovery: bool = False,
    deadline: float | None = None,
) -> tuple[GenerationLifecycle, HostFile]:
    """Authenticate a persisted generation record and every original artifact binding.

    Partial mode is reserved for checked teardown: missing owned files remain represented by
    their original bindings, while every surviving file and shared management authority must
    still match. Checked teardown and root-only boot recovery can recognize recreated volatile
    unit files by their protected paths and exact bytes. Runtime admission requires the
    authenticated current-boot binding. The optional deadline bounds hashing and traversal.

    Args:
        record (Path): Protected original management record for one fixed generation.
        partial (bool): Allow missing owned artifacts only for checked teardown; defaults to
            False.
        boot_recovery (bool): Permit root to validate recreated volatile units for boot activation;
            requires partial mode and initial-host administrator authority.
        deadline (float | None): Optional absolute monotonic bound for authority verification.

    Returns:
        tuple[GenerationLifecycle, HostFile]: Reconstructed original lifecycle and its bound
            management record.

    Raises:
        ValueError: Record schema, inventory or saved authority is invalid or has changed.
        TimeoutError: The optional authority-verification deadline expires.
        OSError: Required record or original filesystem authority cannot be inspected.
    """
    _check_deadline(deadline)
    if boot_recovery and (
        not partial
        or os.getuid() != 0
        or tuple(PROC_UID_MAP_PATH.read_text(encoding="ascii").split())
        != INITIAL_USER_NAMESPACE_UID_MAP
    ):
        raise PermissionError(
            "Boot recovery requires partial initial-host administrator authority.",
        )
    authority = bind_host_file(record, deadline=deadline)
    with authority.open_verified(deadline=deadline) as descriptor:
        data = os.pread(descriptor, MAX_MANAGEMENT_RECORD_BYTES + 1, 0)
    if (
        record.name != MANAGEMENT_RECORD_NAME
        or authority.identity[4] > MAX_MANAGEMENT_RECORD_BYTES
        or authority.identity[2] & constants.WRITE_MODE_MASK
    ):
        raise ValueError("Invalid protected installation management record.")
    value = load_unique_json(data, duplicate_message="Duplicate installation management field.")
    if (
        not isinstance(value, dict)
        or set(value)
        != {
            "schema",
            "config",
            "files",
            "lock",
            "compiler_lock",
            "artifacts",
            "namespace",
            "policies",
            "helper",
            "compiled",
            "source",
        }
        or not isinstance(value["schema"], int)
        or isinstance(value["schema"], bool)
        or value["schema"] != 1
        or not isinstance(value["config"], dict)
        or set(value["config"]) != {"generation", "uid", "gid", "receiver", "slice", "reservation"}
        or not isinstance(value["files"], dict)
        or set(value["files"]) != {"receiver", "socket_unit", "service_unit"}
        or not isinstance(value["artifacts"], dict)
        or not 1 <= len(value["artifacts"]) <= MAX_NATIVE_INSTALLATION_ENTRIES
        or not isinstance(value["namespace"], list)
        or len(value["namespace"]) != 2
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item <= 0
            for item in value["namespace"]
        )
        or not isinstance(value["policies"], dict)
    ):
        raise ValueError("Invalid installation management schema.")
    config_value = value["config"]
    if (
        not isinstance(config_value["generation"], str)
        or not isinstance(config_value["uid"], int)
        or isinstance(config_value["uid"], bool)
        or not isinstance(config_value["gid"], int)
        or isinstance(config_value["gid"], bool)
    ):
        # A malformed persisted record is a value error even when a field's type is wrong.
        raise ValueError("Invalid saved generation identity.")  # noqa: TRY004
    boot_marker, boot = _boot_authority(config_value["generation"], authority) or (None, None)
    volatile = {
        "slice_unit": HostFile.from_record(config_value["slice"]),
        "socket_unit": HostFile.from_record(value["files"]["socket_unit"]),
        "service_unit": HostFile.from_record(value["files"]["service_unit"]),
    }
    rebound = {}
    for role, original in volatile.items():
        if boot is not None:
            current = HostFile.from_record(boot["files"][role])
        elif (
            partial
            and (boot_recovery or original.path.parent == _UNIT_DIRECTORY)
            and (original.path.exists() or original.path.is_symlink())
        ):
            current = bind_host_file(original.path, deadline=deadline)
        else:
            current = original
        if (
            current.path != original.path
            or current.digest != original.digest
            or current.identity[2:4] != original.identity[2:4]
        ):
            raise ValueError("Boot unit differs from durable installation authority.")
        rebound[original.path] = current

    def bound_record(saved):
        """Recover the original binding or its authenticated boot replacement."""
        original = HostFile.from_record(saved)
        return rebound.get(original.path, original)

    receiver = bound_record(config_value["receiver"])
    slice_unit = bound_record(config_value["slice"])
    files = {role: bound_record(saved) for role, saved in value["files"].items()}
    config = GenerationAdmission(
        config_value["generation"],
        config_value["uid"],
        config_value["gid"],
        receiver.path,
        slice_unit,
        bound_record(config_value["reservation"]),
        output_view=OUTPUT_VIEW_FILENAME in value["artifacts"],
        recorded_units=(slice_unit, files["socket_unit"], files["service_unit"])
        if partial and not boot_recovery
        else None,
        python_launcher=PYTHON_LAUNCHER_FILENAME in value["artifacts"],
        denial_audit=AUDIT_ARTIFACT in value["artifacts"],
    )
    config.unit_sources()
    if receiver.path.parent != record.parent:
        raise ValueError("Management record differs from its private generation directory.")
    artifacts = {name: bound_record(saved) for name, saved in value["artifacts"].items()}
    if any(
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or name == MANAGEMENT_RECORD_NAME
        or artifacts[name].path != record.parent / name
        for name in artifacts
    ):
        raise ValueError("Management artifact inventory differs from its private directory.")

    def contents(name: object) -> bytes:
        """Read only an originally bound artifact named by this protected record."""
        _check_deadline(deadline)
        if not isinstance(name, str) or name not in artifacts:
            raise ValueError("Management policy lacks its original artifact authority.")
        original = artifacts[name]
        if partial and not original.path.exists() and not original.path.is_symlink():
            return b""
        with original.open_verified(deadline=deadline) as descriptor:
            return os.pread(descriptor, original.identity[4] + 1, 0)

    if any(not isinstance(profiles, dict) for profiles in value["policies"].values()):
        raise ValueError("Invalid saved namespace policy inventory.")
    lock = bound_record(value["lock"])
    compiler = bound_record(value["compiler_lock"])
    helper = bound_record(value["helper"])
    if not partial:
        try:
            verify_host_files(
                (
                    receiver,
                    config.slice_unit,
                    config.reservation,
                    *artifacts.values(),
                    *files.values(),
                    lock,
                    compiler,
                    helper,
                ),
                deadline=deadline,
            )
        except ValueError as error:
            raise ValueError("Saved installation authority changed; management refused.") from error
    result = GenerationLifecycle(
        config,
        files,
        lock,
        compiler,
        artifacts,
        tuple(boot["namespace"]) if boot is not None else tuple(value["namespace"]),
        {
            namespace: {profile: contents(name) for profile, name in profiles.items()}
            for namespace, profiles in value["policies"].items()
        },
        helper,
        contents(value["compiled"]),
        contents(value["source"]),
        boot_marker=boot_marker,
    )
    _validate_private_inventory(record, result, deadline)
    if partial:
        for bound in (result.lock, result.compiler_lock):
            if bind_host_file(bound.path, deadline=deadline) != bound:
                raise ValueError("Shared management authority changed during partial retirement.")
        for bound in (
            *result.artifacts.values(),
            *result.files.values(),
            result.config.slice_unit,
            result.config.reservation,
        ):
            _check_deadline(deadline)
            if not bound.path.exists() and not bound.path.is_symlink():
                continue
            current_bound = bind_host_file(bound.path, deadline=deadline)
            if (
                bound.path == result.helper.path
                and current_bound != bound
                and current_bound.identity[:2] == bound.identity[:2]
                and current_bound.identity[3:6] == bound.identity[3:6]
                and current_bound.digest == bound.digest
                and current_bound.identity[2] & constants.FILE_MODE_PERMISSION_MASK
                == constants.READ_ONLY_FILE_MODE
                and current_bound.identity[6] >= bound.identity[6]
            ):
                continue
            if current_bound != bound:
                raise ValueError(
                    f"Saved partial installation authority changed: {bound.path.name}.",
                )
    with authority.open_verified(deadline=deadline):
        pass
    return result, authority
