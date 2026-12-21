"""Define the session persistence adapter contract."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from re import fullmatch
from typing import Protocol

from ..models import SessionInfo
from ..session import Session


@dataclass(frozen=True)
class WorkingDirectoryBinding:
    """Retain an opaque working generation and its original filesystem identity.

    Args:
        generation (str): Relative legacy generation or bound path in the approved scratch root.
        device (int): Original filesystem device.
        inode (int): Original directory inode.
        retired (bool): Whether this generation has been permanently retired.
        ordinary_names (bool): Whether a fresh generation contains only agent-owned data.
            Defaults to false for retained generations created under private-name restrictions.
        volume_uuid (str | None): Persistent volume identity when the filesystem provides one.
    """

    generation: str
    device: int
    inode: int
    retired: bool = False
    ordinary_names: bool = False
    volume_uuid: str | None = None

    def external_root(self, roots: tuple[Path, ...]) -> Path | None:
        """Identify the approved namespace of an absolute scratch generation.

        Args:
            roots (tuple[Path, ...]): Approved external scratch namespaces.

        Returns:
            Path | None: Matching namespace for a valid generation path.
        """
        return self.namespace_for(Path(self.generation), roots)

    @staticmethod
    def namespace_for(path: Path, roots: tuple[Path, ...]) -> Path | None:
        """Check the path shape of external scratch independently of a binding.

        Args:
            path (Path): Candidate working directory.
            roots (tuple[Path, ...]): Approved external scratch namespaces.

        Returns:
            Path | None: Matching namespace for a valid generation path.
        """
        root = path.parent.parent
        if (
            path.is_absolute()
            and root in roots
            and path.name == "files"
            and fullmatch(r"[0-9a-f]{32}", path.parent.name)
        ):
            return root
        return None

    def has_legacy_device_mismatch(
        self,
        device: int,
        inode: int,
        volume_uuid: str | None,
    ) -> bool:
        """Recognize a device-number change that may be eligible for a reviewed copy.

        Args:
            device (int): Observed device number.
            inode (int): Observed directory inode.
            volume_uuid (str | None): Observed persistent volume identifier, when available.

        Returns:
            bool: Whether an active binding lacks its original volume and matches only the inode.
        """
        return (
            not self.retired
            and self.volume_uuid is None
            and volume_uuid is not None
            and self.inode == inode
            and self.device != device
        )

    def matches(self, device: int, inode: int, volume_uuid: str | None) -> bool:
        """Check storage identity using the strongest recorded volume evidence.

        Args:
            device (int): Directory device number under the current mount.
            inode (int): Directory inode under the current mount.
            volume_uuid (str | None): Persistent identity of the current volume, if available.

        Returns:
            bool: Whether the directory matches the original inode and bound volume.
        """
        if self.inode != inode:
            return False
        if self.volume_uuid is None:
            return self.device == device
        return self.volume_uuid == volume_uuid


class SessionStore(Protocol):
    """Persist and retrieve sessions by their identifier."""

    def working_binding(self, session_id: str) -> WorkingDirectoryBinding | None:
        """Read durable working storage identity independently of conversation snapshots.

        Args:
            session_id (str): Opaque session identifier.

        Returns:
            WorkingDirectoryBinding | None: Existing binding, including retirement, if present.
        """

    def bind_working_directory(self, session_id: str, binding: WorkingDirectoryBinding) -> None:
        """Commit a working generation before admitting filesystem operations.

        Args:
            session_id (str): Opaque session identifier.
            binding (WorkingDirectoryBinding): Validated generation or retirement tombstone.
        """

    @property
    def temporary_root(self) -> Path:
        """Return the store-owned root for working locks and legacy directories.

        Returns:
            Path: Canonical root whose lifetime matches this store's persistence.
        """

    @property
    def scratch_roots(self) -> tuple[Path, ...]:
        """Return the eligible namespaces for working generations, preferred first.

        Returns:
            tuple[Path, ...]: Dedicated namespaces or an empty tuple to use the store's own root.
        """

    def save(
        self,
        session: Session,
        *,
        validate: Callable[[], None] | None = None,
        preserve_updated_at: bool = False,
    ) -> str:
        """Persist a session under its stable identifier.

        Fresh sessions without history stay in memory. Unchanged snapshots retain their date.

        Successful saves of durable snapshots refresh the session's store-managed timestamps.

        Args:
            session (Session): Session to persist.
            validate (Callable[[], None] | None): Guard invoked before completing the save.
                An exception from the guard aborts the operation.
            preserve_updated_at (bool): Keep the previously recorded update time for bookkeeping.

        Returns:
            str: The session's stable identifier.

        Raises:
            SessionRevisionConflictError: If the snapshot is based on a stale revision.
            ValueError: If an artifact is invalid or the session references missing content.
        """

    def load(self, session_id: str, *, migrate: bool = True) -> Session:
        """Load a persisted session with its stored creation and activity timestamps.

        Args:
            session_id (str): Identifier of the session to load.
            migrate (bool): Persist required storage updates for legacy snapshots. Defaults to
                true. Read-only callers can validate and inspect the in-memory snapshot.

        Returns:
            Session: Reconstructed session state.

        Raises:
            SessionNotFoundError: If the requested session does not exist.
            UnsupportedConversationItemError: If a serialized conversation item type is not
                supported.
            ValueError: If its persisted format is invalid or unsupported.
        """

    def list(self) -> list[SessionInfo]:
        """List persisted session history from most to least recently updated.

        Returns:
            list[SessionInfo]: Lightweight persisted-session descriptions.
        """

    def load_reference(self, digest: str) -> bytes | None:
        """Load immutable referenced content.

        Args:
            digest (str): Algorithm-qualified full content digest.

        Returns:
            bytes | None: Complete immutable content, or ``None`` when unavailable.
        """

    def store_reference(self, content: bytes, *, handle: str, digest: str) -> None:
        """Persist one verified immutable reference without changing a session snapshot.

        Args:
            content (bytes): Complete immutable reference content.
            handle (str): Opaque content-read capability associated with the reference.
            digest (str): Algorithm-qualified digest of ``content``.

        Raises:
            ValueError: If the supplied identity does not match the content or conflicts with an
                existing artifact.
        """

    def collect_unreferenced(self) -> int:
        """Delete artifacts not owned by any persisted session.

        Returns:
            int: Number of artifacts deleted.
        """
