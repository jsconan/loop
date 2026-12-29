"""Discover and progressively load Agent Skills."""

from __future__ import annotations

import builtins
import re
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from html import escape
from pathlib import Path
from threading import RLock
from typing import Literal, Self
from urllib.parse import unquote
from uuid import uuid4

from .. import constants
from ..permissions.protection import is_private_component
from ..utils import (
    YAMLError,
    base64_encode,
    find_project_root,
    is_path_ignored,
    open_selected_parent,
    parse_local_markdown_link,
    path_entry_exists,
    read_bounded_text,
    sha256_digest,
)
from .models import (
    Skill,
    SkillActivationResponse,
    SkillActivationResult,
    SkillDeactivationResponse,
    SkillDeactivationResult,
    SkillListResult,
    SkillOperationError,
    SkillResource,
    SkillResourceContentResponse,
    SkillResourceContentResult,
    SkillResourceListResponse,
    SkillResourceListResult,
    SkillSummary,
)
from .utils import get_skill_directories, read_instruction_body, read_instruction_frontmatter


def _skill_definitions(
    directory: Path,
    workspace: Path,
    diagnostics: list[str] | None = None,
    *,
    explicitly_selected: bool = False,
) -> Iterator[Path]:
    """Resolve visible definitions before either discovery or fingerprinting reads them."""
    user_scope = (
        explicitly_selected or directory == Path.home() / constants.DEFAULT_SKILLS_DIRECTORY
    )
    for location in sorted(directory.glob(f"*/{constants.DEFAULT_SKILL_FILENAME}")):
        try:
            target = location.resolve()
        except (OSError, RuntimeError) as error:
            if diagnostics is not None:
                diagnostics.append(f"Skipped '{location}': {error}")
            continue
        project_target = target.is_relative_to(workspace)
        private_path = target.relative_to(workspace) if project_target else target
        if (project_target or not user_scope) and any(
            is_private_component(part) for part in private_path.parts
        ):
            continue
        if project_target:
            scope = next(
                (
                    parent.parent.parent
                    for parent in target.parents
                    if parent.parent.parent.is_relative_to(workspace)
                    and parent.match(f"*/{constants.DEFAULT_SKILLS_DIRECTORY}")
                ),
                target,
            )
            if is_path_ignored(scope, root=workspace):
                continue
        yield target


def _read_skill_instructions(location: Path) -> str:
    """Read and validate one complete skill instruction body."""
    return read_instruction_body(
        location.read_text(encoding="utf-8"),
        location.name,
        require_frontmatter=True,
    )


def _catalog_entry(skill: Skill) -> str:
    """Render the visible metadata for one unloaded skill."""
    return (
        "<skill>\n"
        f"<name>{escape(skill.name)}</name>\n"
        f"<description>{escape(skill.description)}</description>\n"
        "</skill>\n"
    )


def _is_resource_path(root: Path, path: Path) -> bool:
    """Check whether a canonical path is inside a skill's resource directories."""
    return any(
        path.is_relative_to(root / directory) for directory in constants.RESOURCE_DIRECTORIES
    )


def _resource_file(root: Path, resource_path: str) -> Path | None:
    """Resolve only files inside the skill's resource directories."""
    candidate = (root / resource_path).resolve()
    if _is_resource_path(root, candidate) and candidate.is_file():
        return candidate
    return None


def _literal_resource_absent(root: Path, requested: Path) -> bool:
    """Require literal absence within the skill's resource directories before link fallback."""
    parent = requested.parent.resolve()
    name = Path(requested.name)
    if not _is_resource_path(root, parent):
        # A percent-escaped resource directory can be absent directly under the skill root.
        if not requested.is_relative_to(root):
            return False
        spelling = next(iter(requested.relative_to(root).parts), "")
        if "%" not in spelling or unquote(spelling) not in constants.RESOURCE_DIRECTORIES:
            return False
        parent, name = root, Path(spelling)
    try:
        with open_selected_parent(parent / name) as directory:
            return not path_entry_exists(name, dir_fd=directory)
    except FileNotFoundError:
        return True


class SkillManager:
    """Discover unique skill metadata and load complete instructions on activation.

    Args:
        skills (list[Skill] | None): Skill metadata in descending precedence order. The first
            definition of each name wins. Defaults to an empty list.
        diagnostics (list[str] | None): Non-fatal discovery errors suitable for inspection.
            Defaults to an empty list.
    """

    _skills: list[Skill]
    _skills_by_name: dict[str, Skill]
    _diagnostics: list[str]
    _lifecycle_diagnostics: list[str]
    _activated: dict[Path, str]
    _activation_tokens: dict[Path, str]
    _activation_revisions: dict[Path, int]
    _lock: RLock

    def __init__(
        self,
        skills: list[Skill] | None = None,
        diagnostics: list[str] | None = None,
    ) -> None:
        self._skills = []
        self._skills_by_name = {}
        self._diagnostics = list(diagnostics or [])
        self._lifecycle_diagnostics = []
        for skill in skills or []:
            winner = self._skills_by_name.get(skill.name)
            if winner is not None:
                self._diagnostics.append(
                    f"Ignored '{skill.location}': skill '{skill.name}' "
                    f"is overridden by '{winner.location}'.",
                )
                continue
            self._skills.append(skill)
            self._skills_by_name[skill.name] = skill
        self._activated = {}
        self._activation_tokens = {}
        self._activation_revisions = {}
        self._lock = RLock()

    @property
    def skills(self) -> list[Skill]:
        """Return winning skill metadata sorted alphabetically.

        Returns:
            list[Skill]: Unique skill metadata after precedence resolution, sorted alphabetically.
        """
        return sorted(self._skills, key=lambda skill: skill.name.casefold())

    @property
    def names(self) -> list[str]:
        """Return winning skill names sorted alphabetically.

        Returns:
            list[str]: Unique skill names after precedence resolution, sorted alphabetically.
        """
        return sorted(skill.name for skill in self._skills)

    @property
    def diagnostics(self) -> tuple[str, ...]:
        """Return non-fatal errors encountered during discovery.

        Returns:
            tuple[str, ...]: An immutable snapshot of discovery diagnostics.
        """
        return tuple(self._diagnostics)

    @property
    def lifecycle_diagnostics(self) -> tuple[str, ...]:
        """Return non-fatal activation restoration diagnostics.

        Returns:
            tuple[str, ...]: Immutable lifecycle diagnostics in occurrence order.
        """
        return tuple(self._lifecycle_diagnostics)

    @property
    def activated_skills(self) -> tuple[Skill, ...]:
        """Return activated skills in discovery order.

        Returns:
            tuple[Skill, ...]: An immutable snapshot of the activated skills.
        """
        with self._lock:
            return tuple(skill for skill in self._skills if skill.location in self._activated)

    @property
    def activated_locations(self) -> dict[str, Path]:
        """Return the canonical locations of all activated skills.

        Returns:
            dict[str, Path]: Mapping of skill name to its canonical location in discovery order.
        """
        with self._lock:
            return {
                skill.name: skill.location.parent
                for skill in self._skills
                if skill.location in self._activated
            }

    @property
    def activated_instructions(self) -> tuple[tuple[Skill, str], ...]:
        """Return activated skill bodies in discovery order.

        Returns:
            tuple[tuple[Skill, str], ...]: Immutable skill and instruction pairs for every
                activated skill.
        """
        with self._lock:
            return tuple(
                (skill, self._activated[skill.location])
                for skill in self._skills
                if skill.location in self._activated
            )

    @property
    def count(self) -> int:
        """Return the number of available skills.

        Returns:
            int: The number of discovered skills.
        """
        return len(self._skills)

    @property
    def activated(self) -> int:
        """Return the number of activated skills.

        Returns:
            int: The number of skills whose instructions are loaded.
        """
        with self._lock:
            return len(self._activated)

    @property
    def active_identities(self) -> tuple[tuple[str, str], ...]:
        """Return persistent identities for all activated skills.

        Returns:
            tuple[tuple[str, str], ...]: Skill names paired with canonical instruction locations
                in discovery order.
        """
        with self._lock:
            return tuple((skill.name, str(skill.location)) for skill in self.activated_skills)

    @classmethod
    def discover(
        cls,
        working_directory: Path | str,
        skill_directories: list[Path] | None = None,
        *,
        workspace_root: Path | None = None,
    ) -> Self:
        """Discover available skills while reading only their YAML metadata.

        Args:
            working_directory (Path | str): Directory whose repository-scoped skills should apply.
            skill_directories (list[Path] | None): Explicit skill roots in descending precedence
                order. When omitted, repository scopes are searched from the working directory
                outward, followed by the user root from the Agent Skills convention.
            workspace_root (Path | None): Bound outer workspace for checking resolved definitions.

        Returns:
            SkillManager: A manager containing valid skill metadata and discovery diagnostics.
        """
        working_directory = Path(working_directory).resolve()
        workspace = workspace_root or find_project_root(working_directory) or working_directory
        if skill_directories is not None:
            directories = skill_directories
        else:
            directories = get_skill_directories(working_directory)
        skills = []
        diagnostics = []

        for directory in directories:
            if not directory.is_dir():
                continue
            for location in _skill_definitions(
                directory,
                workspace,
                diagnostics,
                explicitly_selected=skill_directories is not None,
            ):
                try:
                    metadata = read_instruction_frontmatter(
                        location,
                        required_fields=("name", "description"),
                    )
                    skills.append(Skill(metadata["name"], metadata["description"], location))
                except (OSError, UnicodeError, ValueError, YAMLError) as exc:
                    diagnostics.append(f"Skipped '{location}': {exc}")

        return cls(skills, diagnostics)

    @staticmethod
    def discovery_signature(
        working_directory: Path | str,
        *,
        workspace_root: Path | None = None,
    ) -> tuple:
        """Return a content-aware fingerprint of discoverable skill definitions.

        Args:
            working_directory (Path | str): Directory whose skill scopes should be fingerprinted.
            workspace_root (Path | None): Bound outer workspace for checking resolved definitions.

        Returns:
            tuple: Stable fingerprint of skill roots and instruction files.
        """
        starting_point = Path(working_directory).resolve()
        workspace = workspace_root or find_project_root(starting_point) or starting_point
        paths = []
        for directory in get_skill_directories(starting_point):
            paths.append(directory)
            if directory.is_dir():
                paths.extend(_skill_definitions(directory, workspace))
        fingerprints = []
        for path in paths:
            try:
                stat = path.stat()
                digest = sha256_digest(path.read_bytes()) if path.is_file() else None
                fingerprints.append(
                    (str(path.resolve()), stat.st_ino, stat.st_mtime_ns, stat.st_size, digest),
                )
            except FileNotFoundError:
                fingerprints.append((str(path.resolve()), None))
        return tuple(fingerprints)

    @classmethod
    def rediscover(
        cls,
        working_directory: Path | str,
        active_identities: Iterable[tuple[str, str]],
        *,
        workspace_root: Path | None = None,
    ) -> Self:
        """Rediscover skills and restore only unchanged active definitions.

        Args:
            working_directory (Path | str): Directory whose skill scopes should apply.
            active_identities (Iterable[tuple[str, str]]): Previously active names paired with
                canonical instruction locations.
            workspace_root (Path | None): Bound outer workspace for checking resolved definitions.

        Returns:
            SkillManager: Refreshed manager with matching definitions reactivated and lifecycle
                diagnostics retained.
        """
        manager = cls.discover(working_directory, workspace_root=workspace_root)
        manager.restore(active_identities, refresh=True)
        return manager

    def list(self) -> SkillListResult:
        """Return available skills, activation state, and discovery diagnostics.

        Returns:
            SkillListResult: Model-readable skill summaries and discovery diagnostics.
        """
        return SkillListResult(
            skills=[self._summary(skill) for skill in self._skills],
            diagnostics=list(self._diagnostics),
        )

    @contextmanager
    def activation_transaction(self) -> Generator[None]:
        """Restore the previous activations if a caller cannot commit its change.

        Yields:
            None: Exclusive access to provisional changes to active skills.
        """
        with self._lock:
            previous = (
                self._activated.copy(),
                self._activation_tokens.copy(),
                self._activation_revisions.copy(),
            )
            try:
                yield
            except BaseException:
                self._activated, self._activation_tokens, self._activation_revisions = previous
                raise

    def activate(
        self,
        name: str,
        *,
        content: str | None = None,
    ) -> SkillActivationResponse:
        """Load one skill's complete instructions into managed state.

        Args:
            name (str): Exact skill name to activate.
            content (str | None): Previously read and parsed instruction body. ``None`` reads the
                skill file synchronously.

        Returns:
            SkillActivationResponse: Activation metadata or a structured missing result.

        Raises:
            OSError: The skill instruction file cannot be read.
            UnicodeError: The skill instruction file is not valid UTF-8.
            ValueError: The skill instruction file has malformed required frontmatter.
        """
        with self._lock:
            skill = self._skills_by_name.get(name)
            if skill is None:
                return SkillOperationError(
                    code="skill.unknown",
                    title="Skill unavailable",
                    detail=f"Skill '{name}' is not available.",
                    operation="activate_skill",
                )
            if skill.location in self._activated:
                return SkillActivationResult(
                    **self._summary(skill),
                    skill_root=str(skill.location.parent),
                    status="activated",
                    instructions_updated=False,
                )
            revision = self._activation_revisions.get(skill.location, 0)
        instructions = _read_skill_instructions(skill.location) if content is None else content
        with self._lock:
            instructions_updated = skill.location not in self._activated
            if (
                instructions_updated
                and self._activation_revisions.get(skill.location, 0) != revision
            ):
                return SkillOperationError(
                    code="skill.activation_stale",
                    title="Skill activation interrupted",
                    detail=f"Skill '{name}' changed while its instructions were loading.",
                    operation="activate_skill",
                )
            if instructions_updated:
                self._activated[skill.location] = instructions
                self._activation_tokens[skill.location] = uuid4().hex
                self._activation_revisions[skill.location] = revision + 1
            return SkillActivationResult(
                **self._summary(skill),
                skill_root=str(skill.location.parent),
                status="activated",
                instructions_updated=instructions_updated,
            )

    def read_instructions(self, name: str) -> str | SkillOperationError:
        """Read and validate one skill body without changing activation state.

        Args:
            name (str): Exact skill name whose instruction file should be read.

        Returns:
            str | SkillOperationError: Parsed body or a structured missing-skill result.

        Raises:
            OSError: The skill instruction file cannot be read.
            UnicodeError: The skill instruction file is not valid UTF-8.
            ValueError: The skill instruction file has malformed required frontmatter.
        """
        skill = self._skills_by_name.get(name)
        if skill is None:
            return SkillOperationError(
                code="skill.unknown",
                title="Skill unavailable",
                detail=f"Skill '{name}' is not available.",
                operation="activate_skill",
            )
        return _read_skill_instructions(skill.location)

    def deactivate(self, name: str) -> SkillDeactivationResponse:
        """Deactivate one skill and release its instructions.

        Args:
            name (str): Exact skill name to deactivate.

        Returns:
            SkillDeactivationResponse: Deactivated skill metadata or a structured missing result.
        """
        with self._lock:
            skill = self._skills_by_name.get(name)
            if skill is None:
                return SkillOperationError(
                    code="skill.unknown",
                    title="Skill unavailable",
                    detail=f"Skill '{name}' is not available.",
                    operation="deactivate_skill",
                )
            instructions_updated = skill.location in self._activated
            self._activated.pop(skill.location, None)
            self._activation_tokens.pop(skill.location, None)
            self._activation_revisions[skill.location] = (
                self._activation_revisions.get(skill.location, 0) + 1
            )
            return SkillDeactivationResult(
                **self._summary(skill),
                status="deactivated",
                instructions_updated=instructions_updated,
            )

    def deactivate_all(self) -> int:
        """Deactivate all skills and release their instructions.

        Returns:
            int: Number of skills that were active.
        """
        with self._lock:
            count = len(self._activated)
            self._activated.clear()
            self._activation_tokens.clear()
            for skill in self._skills:
                self._activation_revisions[skill.location] = (
                    self._activation_revisions.get(skill.location, 0) + 1
                )
            return count

    def is_active(self, name: str) -> bool:
        """Return whether an available skill is active.

        Args:
            name (str): Exact available skill name.

        Returns:
            bool: Whether the named skill has loaded instructions.
        """
        with self._lock:
            skill = self._skills_by_name.get(name)
            return skill is not None and skill.location in self._activated

    def command_skill_snapshot(
        self,
        expected: tuple[tuple[str, Path], ...],
    ) -> tuple[tuple[str, Path, str], ...] | None:
        """Capture the active identities used by a command without granting new skills.

        Args:
            expected (tuple[tuple[str, Path], ...]): Skill names and roots used by the command.

        Returns:
            tuple[tuple[str, Path, str], ...] | None: Activation tokens, or None when a
                referenced skill is no longer active at its expected root.
        """
        with self._lock:
            snapshot = []
            for name, root in expected:
                skill = self._skills_by_name.get(name)
                if (
                    skill is None
                    or skill.location.parent.absolute() != root.absolute()
                    or skill.location not in self._activation_tokens
                ):
                    return None
                snapshot.append((name, root, self._activation_tokens[skill.location]))
            return tuple(snapshot)

    @contextmanager
    def transfer_command_skill_tokens(
        self,
        target: SkillManager,
        captured: tuple[tuple[str, str], ...],
    ) -> Generator[None]:
        """Keep unchanged skill activations stable while a refreshed manager is published.

        Args:
            target (SkillManager): Refreshed candidate to receive still-current tokens.
            captured (tuple[tuple[str, str], ...]): Active skill identities used to build it.

        Yields:
            None: Control while both activation sets remain locked for publication.
        """
        with self._lock, target._lock:
            for skill in target.activated_skills:
                previous = self._skills_by_name.get(skill.name)
                token = self._activation_tokens.get(skill.location)
                if previous is None or previous.location != skill.location or token is None:
                    target.deactivate(skill.name)
            for skill in self.activated_skills:
                candidate = target._skills_by_name.get(skill.name)
                if candidate is None or candidate.location != skill.location:
                    continue
                if not target.is_active(skill.name):
                    if (skill.name, str(skill.location)) in captured:
                        continue
                    target.activate(skill.name, content=self._activated[skill.location])
                if target._activated[skill.location] == self._activated[skill.location]:
                    target._activation_tokens[skill.location] = self._activation_tokens[
                        skill.location
                    ]
            yield

    def admit_command_skills(
        self,
        snapshot: tuple[tuple[str, Path, str], ...],
        on_admitted: Callable[[], None],
    ) -> bool:
        """Admit one command only while its captured skill activations remain current.

        Args:
            snapshot (tuple[tuple[str, Path, str], ...]): Previously captured activations.
            on_admitted (Callable[[], None]): Short callback committing command admission.

        Returns:
            bool: True if all captured activations remain current and admission was committed.
        """
        with self._lock:
            for name, root, token in snapshot:
                skill = self._skills_by_name.get(name)
                if (
                    skill is None
                    or skill.location.parent.absolute() != root.absolute()
                    or self._activation_tokens.get(skill.location) != token
                ):
                    return False
            on_admitted()
            return True

    def restore(
        self,
        identities: Iterable[tuple[str, str]],
        *,
        refresh: bool = False,
    ) -> builtins.list[SkillActivationResult]:
        """Activate definitions that exactly match persisted identities.

        Args:
            identities (Iterable[tuple[str, str]]): Skill names paired with canonical persisted
                instruction locations.
            refresh (bool): Whether diagnostics should describe an in-process refresh rather than
                session restoration.

        Returns:
            list[SkillActivationResult]: Activation results for definitions that still match.
        """
        results = []
        for name, location in identities:
            skill = self._skills_by_name.get(name)
            if skill is None or str(skill.location) != location:
                if refresh:
                    self._lifecycle_diagnostics.append(
                        f"Deactivated '{name}' during refresh: its definition was removed or "
                        "shadowed.",
                    )
                else:
                    self._lifecycle_diagnostics.append(
                        f"Could not restore '{name}': its definition was removed or shadowed.",
                    )
                continue
            try:
                results.append(self.activate(name))
            except (OSError, UnicodeError, ValueError) as exc:
                if refresh:
                    self._lifecycle_diagnostics.append(
                        f"Deactivated '{name}' during refresh: {exc}",
                    )
                else:
                    raise
        return results

    def list_resources(self, name: str) -> SkillResourceListResponse:
        """List bounded on-demand resources belonging to an active skill.

        Args:
            name (str): Exact active skill name.

        Returns:
            SkillResourceListResponse: Resource paths and sizes, or a structured error.
        """
        skill = self._skills_by_name.get(name)
        if skill is None:
            return SkillOperationError(
                code="skill.unknown",
                title="Skill unavailable",
                detail=f"Skill '{name}' is not available.",
                operation="list_skill_resources",
            )
        if skill.location not in self._activated:
            return SkillOperationError(
                code="skill.not_active",
                title="Skill is not active",
                detail=f"Skill '{name}' must be activated before loading its resources.",
                operation="list_skill_resources",
            )
        root = skill.location.parent.resolve()
        resources = []
        for directory_name in constants.RESOURCE_DIRECTORIES:
            directory = root / directory_name
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                resolved = path.resolve()
                if path.is_file() and resolved.is_relative_to(root):
                    resources.append(
                        SkillResource(
                            path=str(resolved.relative_to(root)),
                            size_bytes=path.stat().st_size,
                        ),
                    )
        return SkillResourceListResult(name=name, skill_root=str(root), resources=resources)

    def read_resource(
        self,
        name: str,
        resource_path: str,
        *,
        start_byte: int | None = None,
        start_line: int | None = 1,
        end_byte: int | Literal["end"] | None = None,
        max_lines: int | None = None,
        max_bytes: int = constants.MAX_TOOL_CONTENT_BYTES,
        section: str | None = None,
    ) -> SkillResourceContentResponse:
        """Read one active skill resource without adding it to persistent instructions.

        Args:
            name (str): Exact active skill name.
            resource_path (str): Relative path beneath references, scripts, or assets. A link
                may include a ``#heading`` fragment. An exact filename has precedence.
            start_byte (int | None): Zero-based byte offset, mutually exclusive with a non-default
                ``start_line``. At the shared origin, ``max_lines`` selects line mode.
            start_line (int | None): One-based starting line for text resources.
            end_byte (int | Literal["end"] | None): Exclusive backward boundary or selected end
                for text resources.
            max_lines (int | None): Optional maximum text lines returned from either starting mode.
                Defaults to no line limit; the first reached line or byte ceiling wins.
            max_bytes (int): Maximum raw bytes returned, subject to the hard content ceiling.
                The first UTF-8 character is returned even if it exceeds this limit.
            section (str | None): Select a Markdown heading by its fragment without ``#``.
                When provided, interpret ``resource_path`` as a literal filename.

        Returns:
            SkillResourceContentResponse: Text or base64 resource content, or a structured error.
                An initial UTF-8 character exceeding the requested byte limit reports both the
                requested and effective byte limits.

        Raises:
            OSError: An authorized resource cannot be read.
            UnicodeError: A section's source or encoded anchor is not valid UTF-8.
            ValueError: The range or heading is invalid, or the selected section source changes.
        """
        listed = self.list_resources(name)
        if isinstance(listed, SkillOperationError):
            return listed
        root = Path(listed["skill_root"])
        candidate = _resource_file(root, resource_path)
        if (
            candidate is None
            and section is None
            and ("#" in resource_path or "%" in resource_path)
            and _literal_resource_absent(root, root / resource_path)
        ):
            try:
                path, section = parse_local_markdown_link(resource_path)
                candidate = _resource_file(root, path)
            except ValueError:
                candidate = None
        if candidate is None:
            return SkillOperationError(
                code="skill.invalid_resource",
                title="Invalid skill resource",
                detail="Resource must be a file beneath references, scripts, or assets.",
                operation="read_skill_resource",
            )
        try:
            bounded = read_bounded_text(
                candidate,
                section=section,
                start_byte=start_byte,
                start_line=start_line,
                end_byte=end_byte,
                preview=max_bytes == constants.MAX_TOOL_CONTENT_BYTES,
                max_lines=max_lines,
                max_bytes=max_bytes,
            )
            return SkillResourceContentResult(
                name=name,
                path=str(candidate.relative_to(root)),
                encoding="utf-8",
                **bounded,
            )
        except ValueError as exc:
            if section is not None or "binary" not in str(exc):
                raise
            if end_byte is not None:
                raise ValueError("Backward pages are available for text skill resources.") from exc
            if start_byte is None:
                start_byte = 0
            if start_line not in (None, 1) or start_byte < 0:
                raise
            size = candidate.stat().st_size
            binary_limit = min(max_bytes, constants.MAX_TOOL_CONTENT_BYTES * 3 // 4)
            with candidate.open("rb") as resource:
                resource.seek(start_byte)
                content = resource.read(binary_limit)
            end_byte = start_byte + len(content)
            result = SkillResourceContentResult(
                name=name,
                path=str(candidate.relative_to(root)),
                size_bytes=size,
                encoding="base64",
                content=base64_encode(content),
                start_byte=start_byte,
                end_byte=end_byte,
                included_bytes=len(content),
                truncated=end_byte < size,
            )
            if end_byte < size:
                result.update(
                    truncation_reason="bytes",
                    next_start_byte=end_byte,
                )
            return result

    def suggest_catalog_skill(self, request: str, catalog: str) -> str | None:
        """Find a single likely skill among the descriptions already shown to the model.

        Args:
            request (str): Current user request.
            catalog (str): Catalog in the prepared instruction snapshot.

        Returns:
            str | None: A unique suggestion based on shared word prefixes, or None without
                a clear lead. The model still decides applicability from the full description.
        """

        def terms(text: str) -> set[str]:
            """Match ordinary inflections without promoting short function words."""
            return {word[:4] for word in re.findall(r"[^\W\d_]{4,}", text.casefold())}

        requested = terms(request)
        scores = {
            skill.name: len(requested & terms(skill.description))
            for skill in self._skills
            if _catalog_entry(skill) in catalog
        }
        best = max(scores.values(), default=0)
        candidates = [name for name, score in scores.items() if score == best and score >= 2]
        return candidates[0] if len(candidates) == 1 else None

    def selection_guidance(
        self,
        request: str,
        catalog: str | None,
        *,
        active: bool,
        focus_catalog: bool,
    ) -> tuple[str | None, bool]:
        """Guide skill selection without loading any skill or interpreting the task's data.

        Args:
            request (str): The current user request.
            catalog (str | None): Unloaded skills visible with activation available.
            active (bool): Whether the request already includes active skill instructions.
            focus_catalog (bool): Repeat the catalog when a competing tool action is offered.

        Returns:
            tuple[str | None, bool]: Request-local guidance and whether it suggests an activation.
        """
        reuse = (
            "Active skills remain loaded. Follow any applicable skill and its exact response "
            "format on this request.\n"
            if active
            else ""
        )
        suggested = self.suggest_catalog_skill(request, catalog) if catalog else None
        if not catalog or (suggested is None and not focus_catalog):
            return reuse.rstrip() or None, False
        suggestion = (
            f"Check <suggested_skill>{escape(suggested)}</suggested_skill> first. "
            "If its description covers the request, use its exact name in the activation call.\n"
            if suggested is not None
            else ""
        )
        return (
            (
                f"<skill_selection>\n{reuse}Check skill applicability before starting the task. "
                "A description can match even when the user gives no skill name.\n"
                f"{catalog}\n{suggestion}"
                "If an unloaded skill applies, request its activation first and use its "
                "instructions on the following turn.\n</skill_selection>"
            ),
            suggested is not None,
        )

    def catalog(
        self,
        max_chars: int = constants.MAX_CATALOG_CHARS,
        preferred_names: Iterable[str] = (),
    ) -> str | None:
        """Format bounded metadata for skills whose instructions are still unloaded.

        Args:
            max_chars (int): Maximum number of characters in the returned catalog.
            preferred_names (Iterable[str]): Inactive skill names to include before the remaining
                catalog entries. Defaults to no prioritization.

        Returns:
            str | None: The bounded catalog, or ``None`` when no inactive skills are available
                or its framing cannot fit within ``max_chars``.
        """
        with self._lock:
            inactive = [skill for skill in self._skills if skill.location not in self._activated]
        if not inactive:
            return None
        header = "<available_skills>\nActivate skills required by the current task.\n"
        footer = "</available_skills>"
        if max_chars < len(header) + len(footer):
            return None
        entries = []
        omitted = 0
        used = len(header) + len(footer)
        preferred_order = {name: index for index, name in enumerate(dict.fromkeys(preferred_names))}
        preferred = set(preferred_order)
        skills = sorted(
            inactive,
            key=lambda skill: (
                skill.name not in preferred_order,
                preferred_order.get(skill.name, 0),
            ),
        )
        for skill in skills:
            entry = _catalog_entry(skill)
            if used + len(entry) > max_chars:
                omitted += 1
                continue
            entries.append((skill, entry))
            used += len(entry)
        while True:
            warning = (
                f"<warning>{omitted} skill(s) omitted. Request the full list if needed.</warning>\n"
                if omitted
                else ""
            )
            catalog = f"{header}{''.join(entry for _, entry in entries)}{warning}{footer}"
            if len(catalog) <= max_chars:
                return catalog
            if not entries:
                return f"{header}{footer}"
            removable = next(
                (
                    index
                    for index in range(len(entries) - 1, -1, -1)
                    if entries[index][0].name not in preferred
                ),
                None,
            )
            if removable is None:
                return f"{header}{''.join(entry for _, entry in entries)}{footer}"
            entries.pop(removable)
            omitted += 1

    def _summary(self, skill: Skill) -> SkillSummary:
        """Return model-readable metadata for one skill."""
        return SkillSummary(
            name=skill.name,
            description=skill.description,
            location=str(skill.location),
            activated=skill.location in self._activated,
        )
