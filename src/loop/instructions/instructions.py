"""Compose the developer instructions used for backend requests."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import replace
from html import escape
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal, Self

from .. import constants
from ..utils import (
    VirtualPath,
    find_project_root,
    markdown_link_destinations,
    run_in_worker_async,
    sha256_digest,
)
from .models import (
    AgentInstructionsSource,
    CapturedInstruction,
    InstructionBudgetExceededError,
    InstructionContext,
    InstructionSection,
    InstructionSectionSummary,
    InstructionSourceSummary,
    LoadedAgentInstructions,
    ManagedSkillListResult,
    PreparedInstructions,
    RuntimeEnvironment,
    SkillActivationResponse,
    SkillActivationResult,
    SkillDeactivationAllResult,
    SkillDeactivationResponse,
    SkillOperationError,
    SkillResourceContentResponse,
    SkillResourceListResponse,
)
from .skill_manager import SkillManager
from .utils import (
    build_instructions,
    discovery_directory,
    get_agents_files,
    load_agents_instructions,
)

if TYPE_CHECKING:
    from ..agent.agent import Agent


class InstructionsManager:
    """Maintain base, project, runtime, catalog, and activated-skill instructions.

    Args:
        project_instructions (str | None): Project instructions loaded from applicable AGENTS.md
            files, or ``None`` when none apply.
        runtime_environment (RuntimeEnvironment | None): Application-owned runtime paths and
            capability guidance, or ``None`` when none apply.
        skill_manager (SkillManager | None): Skill manager supplying the catalog and lazily loaded
            skill bodies. Defaults to an empty manager.
        max_bytes (int): Maximum encoded size of the complete instruction document.
        working_directory (Path | str | None): Directory whose project instructions can be
            refreshed, or ``None`` for static injected instructions.
        agents_filenames (tuple[str, ...]): Candidate project instruction filenames in precedence
            order. Defaults to ``("AGENTS.md",)``.
        workspace_id (str | None): Durable workspace identity for relocatable provenance.
        workspace_root (Path | str | None): Current root used to capture workspace-relative paths.

    Raises:
        ValueError: If ``max_bytes`` is not a positive integer.
    """

    _project_instructions: str | None
    _runtime_environment: RuntimeEnvironment | None
    _skill_manager: SkillManager
    _max_bytes: int
    _agent_bytes: int
    _working_directory: Path | None
    _dirty: bool
    _generation: int
    _signature: tuple
    _context_instructions: str
    _refresh_diagnostics: list[str]
    _project_sources: tuple[AgentInstructionsSource, ...]
    _skill_discovery_enabled: bool
    _lock: RLock
    _refresh_changes: list[str]
    _agents_filenames: tuple[str, ...]
    _workspace_id: str | None
    _workspace_root: Path | None
    _workspace_label_root: Path | None
    _skill_catalog_priorities: tuple[str, ...]
    _refresh_revision: int

    def __init__(
        self,
        *,
        project_instructions: str | None = None,
        runtime_environment: RuntimeEnvironment | None = None,
        skill_manager: SkillManager | None = None,
        max_bytes: int = constants.MAX_INSTRUCTIONS_BYTES,
        working_directory: Path | str | None = None,
        agents_filenames: tuple[str, ...] = (constants.DEFAULT_AGENTS_FILENAME,),
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("Instruction limit must be a positive integer.")
        self._project_instructions = project_instructions
        self._runtime_environment = runtime_environment
        self._skill_manager = skill_manager or SkillManager()
        self._max_bytes = max_bytes
        self._agent_bytes = 0
        self._working_directory = (
            Path(working_directory).resolve() if working_directory is not None else None
        )
        self._agents_filenames = tuple(dict.fromkeys(agents_filenames))
        self._workspace_id = workspace_id
        self._workspace_root = (
            Path(workspace_root).resolve() if workspace_root is not None else None
        )
        self._workspace_label_root = None
        self._skill_catalog_priorities = ()
        self._refresh_revision = 0
        self._dirty = False
        self._generation = 0
        scope = (
            discovery_directory(self._working_directory, self._workspace_root)
            if self._working_directory is not None
            else None
        )
        self._signature = self._discovery_signature(scope)
        self._refresh_diagnostics = []
        self._project_sources = ()
        self._skill_discovery_enabled = False
        self._lock = RLock()
        self._refresh_changes = []
        self._context_instructions = self._build_instructions()

    @classmethod
    def discover(
        cls,
        working_directory: Path | str,
        *,
        skill_manager: SkillManager | None = None,
        max_bytes: int = constants.MAX_INSTRUCTIONS_BYTES,
        agents_filenames: tuple[str, ...] = (constants.DEFAULT_AGENTS_FILENAME,),
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
        workspace_label_root: Path | None = None,
    ) -> Self:
        """Discover project instructions and skills for a working directory.

        Args:
            working_directory (Path | str): Directory whose instruction scopes should apply.
            skill_manager (SkillManager | None): Explicit skill manager to use instead of
                discovering one.
            max_bytes (int): Maximum encoded size of the complete instruction document.
            agents_filenames (tuple[str, ...]): Candidate instruction filenames in precedence
                order, deduplicated with ``AGENTS.md`` normally first.
            workspace_id (str | None): Durable workspace identity for relocatable provenance.
            workspace_root (Path | str | None): Current root for workspace-relative references.
            workspace_label_root (Path | None): Logical root for revision labels in a copied
                workspace. File discovery and captured references always use the physical root.

        Returns:
            InstructionsManager: Manager containing the discovered instruction sources.

        Raises:
            OSError: An applicable instruction file cannot be read.
            UnicodeError: An applicable instruction file is not valid UTF-8.
            ValueError: The configured limit is invalid or initial instructions exceed it.
        """
        directory = Path(working_directory).resolve()
        workspace = Path(workspace_root).resolve() if workspace_root is not None else None
        scope = discovery_directory(directory, workspace)
        loaded = load_agents_instructions(scope, agents_filenames, max_bytes=max_bytes)
        manager = cls(
            project_instructions=loaded.content,
            skill_manager=skill_manager or SkillManager.discover(scope, workspace_root=workspace),
            max_bytes=max_bytes,
            working_directory=directory,
            agents_filenames=agents_filenames,
            workspace_id=workspace_id,
            workspace_root=workspace_root,
        )
        manager._workspace_label_root = workspace_label_root
        manager._skill_discovery_enabled = skill_manager is None
        manager._project_sources = loaded.sources
        manager._refresh_diagnostics = manager._load_diagnostics(loaded)
        return manager

    @property
    def instructions(self) -> str:
        """Return contextual instructions without an agent definition.

        Returns:
            str: Project instructions, runtime context, skill catalog, and active skill bodies.

        Note:
            Use :meth:`prepare` to obtain model-ready instructions for a particular agent.
        """
        return self._context_instructions

    @property
    def working_directory(self) -> Path | None:
        """Return the directory whose instruction scope is active.

        Returns:
            Path | None: Active resolved instruction directory, or ``None`` for a static manager.
        """
        return self._working_directory

    @property
    def generation(self) -> int:
        """Return the number of effective instruction changes.

        Returns:
            int: Monotonically increasing instruction generation.
        """
        return self._generation

    @property
    def active_skill_identities(self) -> list[tuple[str, str]]:
        """Return active skill names and canonical instruction locations.

        Returns:
            list[tuple[str, str]]: Active identities in discovery order.
        """
        return list(self._skill_manager.active_identities)

    @property
    def skill_manager(self) -> SkillManager:
        """Return the skill manager providing catalog and activation state.

        Returns:
            SkillManager: The associated skill manager.
        """
        return self._skill_manager

    @property
    def max_bytes(self) -> int:
        """Return the complete instruction document size limit.

        Returns:
            int: Maximum encoded instruction size in bytes.
        """
        return self._max_bytes

    def bind_agent_budget(
        self,
        agent: Agent,
        *,
        pinned: PreparedInstructions | None = None,
    ) -> None:
        """Reserve the effective agent sections when validating skill and source changes.

        Args:
            agent (Agent): Agent providing the initial intrinsic instructions.
            pinned (PreparedInstructions | None): Committed baseline for the active window.
        """
        with self._lock:
            prefix = (
                build_instructions(agent.identity.render(), agent.render())
                if pinned is None
                else build_instructions(
                    *(
                        section.content
                        for section in pinned.sections
                        if section.kind in {"agent_identity", "agent_instructions"}
                    ),
                )
            )
            self._agent_bytes = self._encoded_size(prefix or "")

    def set_runtime_environment(self, environment: RuntimeEnvironment | None) -> None:
        """Replace application-owned runtime context atomically.

        Args:
            environment (RuntimeEnvironment | None): Runtime paths and capabilities to announce,
                or ``None``.

        """
        with self._lock:
            if self._runtime_environment != environment:
                self._runtime_environment = environment
                self._context_instructions = self._build_instructions()
                self._generation += 1

    def command_skill_snapshot(
        self,
        expected: tuple[tuple[str, Path], ...],
    ) -> tuple[tuple[str, Path, str], ...] | None:
        """Capture active skill identities for a prospective command.

        Args:
            expected (tuple[tuple[str, Path], ...]): Skill names and roots used by the command.

        Returns:
            tuple[tuple[str, Path, str], ...] | None: Captured activation tokens, or None if
                a skill is inactive or no longer names the expected root.
        """
        with self._lock:
            return self._skill_manager.command_skill_snapshot(expected)

    def admit_command_skills(
        self,
        snapshot: tuple[tuple[str, Path, str], ...],
        on_admitted: Callable[[], None],
    ) -> bool:
        """Commit command admission atomically with a final active-skill check.

        Args:
            snapshot (tuple[tuple[str, Path, str], ...]): Previously captured activations.
            on_admitted (Callable[[], None]): Short callback committing command admission.

        Returns:
            bool: True if each captured skill remains active and admission was committed.
        """
        with self._lock:
            return self._skill_manager.admit_command_skills(snapshot, on_admitted)

    def set_skill_catalog_priorities(
        self,
        names: Iterable[str],
        agent: Agent | None = None,
    ) -> bool:
        """Prioritize referenced skills in subsequent bounded catalog renders.

        This request-scoped presentation state never activates skills or changes durable state.

        Args:
            names (Iterable[str]): Candidate skill names in source order. Duplicate and unknown
                names are ignored.
            agent (Agent | None): Agent whose complete instruction document must remain within
                the configured limit. Defaults to validating the contextual document alone.

        Returns:
            bool: Whether the requested priorities fit within the configured instruction limit.

        Raises:
            OSError: An applicable project instruction cannot be read while refreshing state.
            UnicodeError: An applicable project instruction is not valid UTF-8.
        """
        with self._lock:
            self._refresh_context()
            return self._apply_catalog_priorities(names, agent)

    async def set_skill_catalog_priorities_async(
        self,
        names: Iterable[str],
        agent: Agent | None = None,
    ) -> bool:
        """Prioritize referenced skills after refreshing sources off the event loop.

        Args:
            names (Iterable[str]): Candidate skill names in source order. Duplicate and unknown
                names are ignored.
            agent (Agent | None): Agent whose complete instruction document must remain within
                the configured limit. Defaults to validating the contextual document alone.

        Returns:
            bool: Whether the requested priorities fit within the configured instruction limit.

        Raises:
            OSError: An applicable instruction source cannot be read.
            UnicodeError: An applicable instruction source is not valid UTF-8.
            RuntimeError: Bounded worker admission is full or unavailable.
            asyncio.CancelledError: The task is cancelled after source reads settle.
        """
        await self._refresh_context_async()
        with self._lock:
            return self._apply_catalog_priorities(names, agent)

    def _apply_catalog_priorities(self, names: Iterable[str], agent: Agent | None) -> bool:
        """Validate transient presentation against the same effective instruction budget."""
        available = {skill.name for skill in self._skill_manager.skills}
        priorities = tuple(dict.fromkeys(name for name in names if name in available))
        previous = self._skill_catalog_priorities
        self._skill_catalog_priorities = priorities
        content = (
            self._snapshot(agent, None, None).content_with_suffix
            if agent is not None
            else build_instructions(self._context_instructions, self.request_suffix()) or ""
        )
        if self._encoded_size(content) > self._max_bytes:
            self._skill_catalog_priorities = previous
            return False
        if previous != priorities:
            self._generation += 1
        return True

    @property
    def virtual_paths(self) -> VirtualPath:
        """Return current model-visible roots for metadata and declared tool path arguments.

        Returns:
            VirtualPath: Workspace, temporary, and active-skill roots reconstructed from local
                state.
        """
        with self._lock:
            environment = self._runtime_environment
            if environment is None:
                workspace = None
                temporary_directory = None
            else:
                workspace = environment.working_directory
                temporary_directory = (
                    Path(environment.temporary_directory)
                    if environment.temporary_directory is not None
                    else None
                )
            return VirtualPath(
                workspace=workspace,
                temporary_directory=temporary_directory,
                skill_roots=self._skill_manager.activated_locations,
                project_root=self._instruction_project_root(workspace),
            )

    def _instruction_project_root(self, directory: Path | None) -> Path | None:
        """Find the enclosing project for inherited document links."""
        if directory is not None:
            project = self._workspace_root or find_project_root(directory) or directory
            if directory.is_relative_to(project):
                return project
        return None

    @property
    def agents_filenames(self) -> tuple[str, ...]:
        """Return instruction filenames considered during workspace discovery.

        Returns:
            tuple[str, ...]: Configured filenames in discovery precedence order.
        """
        return self._agents_filenames

    def list_skills(self) -> ManagedSkillListResult:
        """Return available skills and activation diagnostics.

        Returns:
            ManagedSkillListResult: Model-readable skill summaries and diagnostics.
        """
        result = self._skill_manager.list()
        sections = self._instruction_sections()
        result["instruction_context"] = InstructionContext(
            working_directory=(
                str(self._working_directory) if self._working_directory is not None else None
            ),
            generation=self._generation,
            dirty=self._dirty,
            diagnostics=[
                *self._refresh_diagnostics,
                *self._skill_manager.lifecycle_diagnostics,
            ],
            refresh_changes=list(self._refresh_changes),
            sources=[
                InstructionSourceSummary(
                    path=str(source.path),
                    size_bytes=source.size_bytes,
                    included_bytes=source.included_bytes,
                    truncated=source.truncated,
                )
                for source in self._project_sources
            ],
            size_bytes=self._encoded_size(self._context_instructions),
            max_bytes=self._max_bytes,
            digest=sha256_digest(self._context_instructions),
            sections=[
                InstructionSectionSummary(
                    kind=section.kind,
                    source=section.source,
                    size_bytes=section.size_bytes,
                    digest=section.digest,
                )
                for section in sections
            ],
        )

        return result

    def reactivate_skills(
        self,
        identities: Iterable[tuple[str, str]],
    ) -> list[SkillActivationResult]:
        """Reactivate skills that still match their persisted identities.

        Args:
            identities (Iterable[tuple[str, str]]): Skill names paired with canonical persisted
                ``SKILL.md`` locations.

        Returns:
            list[SkillActivationResult]: Activation results for matching current definitions.
                Missing or newly shadowed identities are omitted.
        """
        with self._lock:
            self._refresh_context()
            results = []
            for identity in identities:
                restored = self._skill_manager.restore([identity])
                if not restored:
                    continue
                results.append(self._commit_activation(restored[0]))
            return results

    def observe_path(self, path: Path | str, *, directory: bool = False) -> None:
        """Record a successfully accessed workspace path as the next instruction scope.

        Observations in a bound workspace can select its nested instruction scopes. Data read
        through a link or an external grant stays outside that workspace's instruction discovery.

        Args:
            path (Path | str): Successfully accessed file or directory.
            directory (bool): Whether ``path`` itself is a directory. File observations use their
                parent directory.
        """
        target = Path(path).resolve()
        if not directory:
            target = target.parent
        if self._workspace_root is not None and not target.is_relative_to(self._workspace_root):
            return
        with self._lock:
            if self._working_directory != target:
                self._working_directory = target
                self._dirty = True
                self._refresh_revision += 1

    def set_working_directory(self, path: Path | str) -> None:
        """Set the explicit runtime directory and matching instruction scope.

        Args:
            path (Path | str): Directory explicitly selected as the current working directory.
        """
        target = Path(path).resolve()
        with self._lock:
            if self._working_directory != target:
                self._working_directory = target
                self._dirty = True
                self._refresh_revision += 1
            if (
                self._runtime_environment is not None
                and self._runtime_environment.working_directory != target
            ):
                self._runtime_environment = replace(
                    self._runtime_environment,
                    working_directory=target,
                )
                self._context_instructions = self._build_instructions()
                self._generation += 1

    def invalidate(self, path: Path | str | None = None) -> None:
        """Mark discovered instructions stale when an applicable source may have changed.

        Args:
            path (Path | str | None): Changed source path, or ``None`` for unconditional
                invalidation. Unrelated paths are ignored when their names cannot affect discovery.
        """
        if path is not None and Path(path).name not in {
            *self._agents_filenames,
            constants.DEFAULT_SKILL_FILENAME,
        }:
            return
        with self._lock:
            if self._working_directory is not None:
                self._dirty = True
                self._refresh_revision += 1

    def prepare(
        self,
        agent: Agent,
        *,
        recovery: str | None = None,
        pinned: PreparedInstructions | None = None,
    ) -> PreparedInstructions:
        """Prepare an immutable request snapshot for an explicit agent.

        Args:
            agent (Agent): Agent whose intrinsic identity and instructions start the document.
            recovery (str | None): Named transient recovery section for this request.
            pinned (PreparedInstructions | None): Existing baseline supplying pinned agent sections.

        Returns:
            PreparedInstructions: Prepared document and exact provenance for one request.

        Raises:
            OSError: An applicable project instruction cannot be read.
            UnicodeError: An applicable project instruction is not valid UTF-8.
            InstructionBudgetExceededError: If the prepared document exceeds the configured
                instruction limit.
        """
        with self._lock:
            state = (
                self._project_instructions,
                self._runtime_environment,
                self._skill_manager,
                self._working_directory,
                self._dirty,
                self._generation,
                self._signature,
                self._context_instructions,
                self._refresh_diagnostics,
                self._project_sources,
                self._refresh_changes,
            )
            self._refresh_context()
            snapshot = self._snapshot(agent, recovery, pinned)
            if self._encoded_size(snapshot.content_with_suffix) > self._max_bytes:
                (
                    self._project_instructions,
                    self._runtime_environment,
                    self._skill_manager,
                    self._working_directory,
                    self._dirty,
                    self._generation,
                    self._signature,
                    self._context_instructions,
                    self._refresh_diagnostics,
                    self._project_sources,
                    self._refresh_changes,
                ) = state
                raise InstructionBudgetExceededError(
                    "Prepared instructions exceed the configured instruction limit.",
                )
            return snapshot

    async def prepare_async(
        self,
        agent: Agent,
        *,
        recovery: str | None = None,
        pinned: PreparedInstructions | None = None,
    ) -> PreparedInstructions:
        """Prepare an immutable request snapshot without reading files on the event loop.

        Args:
            agent (Agent): Agent whose intrinsic identity and instructions start the document.
            recovery (str | None): Named transient recovery section for this request.
            pinned (PreparedInstructions | None): Existing baseline supplying pinned agent sections.

        Returns:
            PreparedInstructions: Prepared document and exact provenance for one request.

        Raises:
            OSError: An applicable project instruction cannot be read.
            UnicodeError: An applicable project instruction is not valid UTF-8.
            InstructionBudgetExceededError: If the prepared document exceeds the configured
                instruction limit.
            RuntimeError: Bounded worker admission is full or unavailable.
            asyncio.CancelledError: The task is cancelled after source reads settle.
        """
        await self._refresh_context_async()
        with self._lock:
            return self.snapshot(agent, recovery=recovery, pinned=pinned)

    def _refresh_context(self) -> bool:
        """Refresh stale contextual sources without requiring an agent binding."""
        if self._working_directory is None:
            return False
        working_directory = self._working_directory
        scope = discovery_directory(working_directory, self._workspace_root)
        signature = self._discovery_signature(scope)
        if not self._dirty and signature == self._signature:
            return False
        return self._refresh(working_directory, scope, signature)

    async def _refresh_context_async(self) -> bool:
        """Load changed filesystem sources off-loop and publish a current snapshot on the owner."""
        while True:
            with self._lock:
                working_directory = self._working_directory
                if working_directory is None:
                    return False
                captured_dirty = self._dirty
                captured_signature = self._signature
                captured_revision = self._refresh_revision
                captured_generation = self._generation
                captured_active = tuple(self._skill_manager.active_identities)

            signature, loaded, skill_manager = await run_in_worker_async(
                self._load_refresh_candidate,
                working_directory,
                captured_dirty,
                captured_signature,
                captured_active,
            )

            with self._lock:
                if (
                    working_directory != self._working_directory
                    or captured_dirty != self._dirty
                    or captured_revision != self._refresh_revision
                    or captured_generation != self._generation
                    or captured_signature != self._signature
                    or captured_active != tuple(self._skill_manager.active_identities)
                ):
                    continue
                if loaded is None:
                    return False
                return self._apply_refresh(
                    working_directory,
                    signature,
                    loaded,
                    skill_manager,
                    captured_active,
                )

    def refresh(self) -> bool:
        """Refresh changed contextual instruction sources.

        Returns:
            bool: Whether the effective contextual instructions or target directory changed.

        Raises:
            OSError: An applicable project instruction cannot be read.
            UnicodeError: An applicable project instruction is not valid UTF-8.
            ValueError: If refreshed instructions exceed the configured size limit.
        """
        with self._lock:
            return self._refresh_context()

    async def refresh_async(self) -> bool:
        """Refresh changed instruction sources without blocking the event loop.

        Returns:
            bool: Whether the effective contextual instructions or target directory changed.

        Raises:
            OSError: An applicable instruction source cannot be read.
            UnicodeError: An applicable instruction source is not valid UTF-8.
            ValueError: If refreshed instructions exceed the configured size limit.
            RuntimeError: Bounded worker admission is full or unavailable.
            asyncio.CancelledError: The task is cancelled after source reads settle.
        """
        return await self._refresh_context_async()

    def snapshot(
        self,
        agent: Agent,
        *,
        recovery: str | None = None,
        pinned: PreparedInstructions | None = None,
    ) -> PreparedInstructions:
        """Return an immutable snapshot for an explicit agent.

        Args:
            agent (Agent): Agent whose intrinsic identity and instructions start the document.
            recovery (str | None): Named transient recovery guidance.
            pinned (PreparedInstructions | None): Existing baseline supplying agent sections.

        Returns:
            PreparedInstructions: Current document and exact provenance.

        Raises:
            InstructionBudgetExceededError: If the composed document exceeds the configured
                instruction limit.
        """
        with self._lock:
            snapshot = self._snapshot(agent, recovery, pinned)
            if self._encoded_size(snapshot.content_with_suffix) > self._max_bytes:
                raise InstructionBudgetExceededError(
                    "Prepared instructions exceed the configured instruction limit.",
                )
            return snapshot

    def _snapshot(
        self,
        agent: Agent,
        recovery: str | None,
        pinned: PreparedInstructions | None,
    ) -> PreparedInstructions:
        """Render one canonical document and separately capture transient presentation."""
        suffix = self.request_suffix(recovery)
        sections = self._instruction_sections(agent, pinned=pinned, suffix=suffix)
        content = self._render_sections(sections)
        return PreparedInstructions(
            content=content,
            generation=self._generation,
            working_directory=self._working_directory,
            active_skills=tuple(self._skill_manager.active_identities),
            sections=sections,
            digest=sha256_digest(content),
            suffix=suffix,
        )

    def request_suffix(self, recovery: str | None = None) -> str | None:
        """Render request-scoped skill presentation and recovery outside the baseline.

        Args:
            recovery (str | None): Named transient recovery guidance.

        Returns:
            str | None: Request-local instructions, if any.
        """
        with self._lock:
            priority_catalog = None
            if self._skill_catalog_priorities:
                preferred = self._skill_manager.catalog(
                    preferred_names=self._skill_catalog_priorities,
                )
                if preferred != self._skill_manager.catalog():
                    priority_catalog = preferred
            return build_instructions(priority_catalog, self._recovery_instruction(recovery))

    def activate_skill(
        self,
        name: str,
        *,
        persist: Callable[[], None] | None = None,
    ) -> SkillActivationResponse:
        """Activate a skill for subsequent backend requests.

        Args:
            name (str): Exact available skill name.
            persist (Callable[[], None] | None): Save the provisional activation state.

        Returns:
            SkillActivationResponse: Compact activation acknowledgement or structured error. The
                skill body is retained in the instruction document rather than returned here.

        Raises:
            OSError: The skill instruction file cannot be read.
            UnicodeError: The skill instruction file is not valid UTF-8.
            ValueError: The skill instruction file is malformed.
        """
        with self._lock:
            self._refresh_context()
            with self._persist_activation_change(persist):
                result = self._skill_manager.activate(name)
                if isinstance(result, SkillOperationError):
                    return result
                return self._commit_activation(result)

    async def activate_skill_async(self, name: str) -> SkillActivationResponse:
        """Load skill instructions off-loop and apply activation on the owning task.

        Args:
            name (str): Exact available skill name.

        Returns:
            SkillActivationResponse: Compact activation acknowledgement or structured error. The
                skill body is retained in the instruction document rather than returned here.

        Raises:
            OSError: The skill instruction file cannot be read.
            UnicodeError: The skill instruction file is not valid UTF-8.
            ValueError: The skill instruction file is malformed.
            RuntimeError: Bounded worker admission is full or unavailable.
            asyncio.CancelledError: The task is cancelled after the skill file read settles.
        """
        await self._refresh_context_async()
        while True:
            with self._lock:
                manager = self._skill_manager
                if manager.is_active(name):
                    result = manager.activate(name)
                    return self._commit_activation(result)
                if name not in manager.names:
                    return manager.activate(name)
                generation = self._generation
                revision = self._refresh_revision

            instructions = await run_in_worker_async(manager.read_instructions, name)

            with self._lock:
                if (
                    manager is not self._skill_manager
                    or generation != self._generation
                    or revision != self._refresh_revision
                ):
                    continue
                if isinstance(instructions, SkillOperationError):
                    return instructions
                result = manager.activate(name, content=instructions)
                if isinstance(result, SkillOperationError):
                    return result
                return self._commit_activation(result)

    def deactivate_skill(
        self,
        name: str,
        *,
        persist: Callable[[], None] | None = None,
    ) -> SkillDeactivationResponse:
        """Deactivate a skill and remove it from subsequent backend requests.

        Args:
            name (str): Exact available skill name.
            persist (Callable[[], None] | None): Save the provisional activation state.

        Returns:
            SkillDeactivationResponse: Compact deactivation acknowledgement or structured error.
        """
        with self._lock:
            self._refresh_context()
            with self._persist_activation_change(persist):
                result = self._skill_manager.deactivate(name)
                if not isinstance(result, SkillOperationError) and result["instructions_updated"]:
                    self._context_instructions = self._build_instructions()
                    self._generation += 1
                return result

    async def deactivate_skill_async(self, name: str) -> SkillDeactivationResponse:
        """Refresh skill sources off-loop, then deactivate one skill on the owner.

        Args:
            name (str): Exact available skill name.

        Returns:
            SkillDeactivationResponse: Deactivation metadata or a structured missing result.

        Raises:
            OSError: An applicable project instruction cannot be read while refreshing state.
            UnicodeError: An applicable project instruction is not valid UTF-8.
            ValueError: Refreshed instructions exceed the configured size limit.
            RuntimeError: Bounded worker admission is full or unavailable.
            asyncio.CancelledError: The task is cancelled after source reads settle.
        """
        await self._refresh_context_async()
        with self._lock:
            result = self._skill_manager.deactivate(name)
            if not isinstance(result, SkillOperationError) and result["instructions_updated"]:
                self._context_instructions = self._build_instructions()
                self._generation += 1
            return result

    def deactivate_all_skills(
        self,
        *,
        persist: Callable[[], None] | None = None,
    ) -> SkillDeactivationAllResult:
        """Deactivate every active skill and rebuild subsequent instructions.

        Args:
            persist (Callable[[], None] | None): Save the provisional activation state.

        Returns:
            SkillDeactivationAllResult: Acknowledgement with the number of deactivated skills.
        """
        with self._lock:
            self._refresh_context()
            with self._persist_activation_change(persist):
                count = self._skill_manager.deactivate_all()
                if count:
                    self._context_instructions = self._build_instructions()
                    self._generation += 1
                return SkillDeactivationAllResult(
                    status="deactivated_all",
                    deactivated=count,
                    instructions_updated=bool(count),
                )

    def list_skill_resources(self, name: str) -> SkillResourceListResponse:
        """List resources available to one active skill.

        Args:
            name (str): Exact active skill name.

        Returns:
            SkillResourceListResponse: Bounded resource metadata or a structured error.
        """
        with self._lock:
            self._refresh_context()
            return self._skill_manager.list_resources(name)

    def read_skill_resource(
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
        """Read one active skill resource on demand.

        Args:
            name (str): Exact active skill name.
            resource_path (str): Relative resource path beneath the skill root, optionally with
                a Markdown ``#heading`` fragment.
            start_byte (int | None): Zero-based byte offset, mutually exclusive with a non-default
                ``start_line``. At the shared origin, ``max_lines`` selects line mode.
            start_line (int | None): One-based starting line for text resources.
            end_byte (int | Literal["end"] | None): Exclusive backward boundary or selected end
                for text resources.
            max_lines (int | None): Optional maximum text lines returned from either starting mode.
                Defaults to no line limit; the first reached line or byte ceiling wins.
            max_bytes (int): Maximum raw content bytes returned.
            section (str | None): Markdown heading fragment without ``#``, for a literal
                ``resource_path``.

        Returns:
            SkillResourceContentResponse: Resource content or a structured error.

        Raises:
            OSError: The resource or an applicable instruction cannot be read.
            UnicodeError: An applicable instruction, section source, or anchor is not valid UTF-8.
            ValueError: The range or heading is invalid, the selected section source changes, or
                refreshed instructions exceed their configured budget.
        """
        with self._lock:
            self._refresh_context()
            return self._skill_manager.read_resource(
                name,
                resource_path,
                start_byte=start_byte,
                start_line=start_line,
                end_byte=end_byte,
                max_lines=max_lines,
                max_bytes=max_bytes,
                section=section,
            )

    def _refresh(self, working_directory: Path, scope: Path, signature: tuple) -> bool:
        """Build and atomically install a refreshed instruction snapshot."""
        active = self._skill_manager.active_identities
        loaded = load_agents_instructions(
            scope,
            agents_filenames=self._agents_filenames,
            max_bytes=self._max_bytes,
        )
        skill_manager = (
            SkillManager.rediscover(scope, active, workspace_root=self._workspace_root)
            if self._skill_discovery_enabled
            else None
        )
        return self._apply_refresh(
            working_directory,
            signature,
            loaded,
            skill_manager,
            tuple(active),
        )

    def _load_refresh_candidate(
        self,
        working_directory: Path,
        dirty: bool,
        previous_signature: tuple,
        active: tuple[tuple[str, str], ...],
    ) -> tuple[tuple, LoadedAgentInstructions | None, SkillManager | None]:
        """Read one detached candidate refresh without touching live manager state."""
        scope = discovery_directory(working_directory, self._workspace_root)
        signature = self._discovery_signature(scope)
        if not dirty and signature == previous_signature:
            return signature, None, None
        loaded = load_agents_instructions(
            scope,
            agents_filenames=self._agents_filenames,
            max_bytes=self._max_bytes,
        )
        skill_manager = (
            SkillManager.rediscover(scope, active, workspace_root=self._workspace_root)
            if self._skill_discovery_enabled
            else None
        )
        return signature, loaded, skill_manager

    def _apply_refresh(
        self,
        working_directory: Path,
        signature: tuple,
        loaded: LoadedAgentInstructions,
        refreshed_skills: SkillManager | None,
        captured_active: tuple[tuple[str, str], ...],
    ) -> bool:
        """Publish a detached refresh candidate after rechecking its owner revision."""
        previous_target = self._signature[0] if self._signature else None
        previous_instructions = self._context_instructions
        refresh_changes = self._describe_refresh(working_directory, loaded, signature)
        if not self._skill_discovery_enabled:
            return self._refresh_static(
                working_directory,
                signature,
                loaded,
                refresh_changes,
                previous_target,
                previous_instructions,
            )

        if refreshed_skills is None:
            raise RuntimeError("A refreshed skill manager is required for discovered skills.")
        with self._skill_manager.transfer_command_skill_tokens(refreshed_skills, captured_active):
            skill_manager = refreshed_skills
            diagnostics = self._load_diagnostics(loaded)

            for skill in skill_manager.activated_skills:
                instructions = self._render_sections(
                    self._instruction_sections(loaded=loaded, skills=skill_manager),
                )
                if self._with_agent_size(instructions) > self._max_bytes:
                    skill_manager.deactivate(skill.name)
                    diagnostics.append(
                        f"Deactivated '{skill.name}' during refresh: instruction budget exceeded.",
                    )

            instructions = self._render_sections(
                self._instruction_sections(loaded=loaded, skills=skill_manager),
            )

            self._check_bound_budget(instructions)
            changed = (
                previous_target != str(working_directory) or previous_instructions != instructions
            )
            self._project_instructions = loaded.content
            self._project_sources = loaded.sources
            self._skill_manager = skill_manager
            self._context_instructions = instructions
            self._signature = signature
            self._refresh_diagnostics = diagnostics
            self._refresh_changes = refresh_changes
            self._dirty = False
            if changed:
                self._generation += 1
            return changed

    def _refresh_static(
        self,
        working_directory: Path,
        signature: tuple,
        loaded: LoadedAgentInstructions,
        refresh_changes: list[str],
        previous_target: str | None,
        previous_instructions: str | None,
    ) -> bool:
        """Install refreshed project content while preserving an injected skill manager."""
        instructions = self._render_sections(self._instruction_sections(loaded=loaded))
        self._check_bound_budget(instructions)
        changed = previous_target != str(working_directory) or previous_instructions != instructions
        self._project_instructions = loaded.content
        self._project_sources = loaded.sources
        self._context_instructions = instructions
        self._signature = signature
        self._refresh_diagnostics = self._load_diagnostics(loaded)
        self._refresh_changes = refresh_changes
        self._dirty = False
        if changed:
            self._generation += 1
        return changed

    def _build_instructions(self) -> str:
        """Render the current canonical contextual sources."""
        return self._render_sections(self._instruction_sections())

    def _with_agent_size(self, instructions: str) -> int:
        """Include the pinned agent prefix and its separator in contextual size."""
        separator = 2 if self._agent_bytes and instructions else 0
        return self._agent_bytes + self._encoded_size(instructions) + separator

    def _check_bound_budget(self, instructions: str) -> None:
        """Refuse to publish sources that exceed a bound agent's instruction budget."""
        if self._agent_bytes and self._with_agent_size(instructions) > self._max_bytes:
            raise InstructionBudgetExceededError(
                "Prepared instructions exceed the configured instruction limit.",
            )

    @contextmanager
    def _persist_activation_change(
        self,
        persist: Callable[[], None] | None,
    ) -> Generator[None]:
        """Keep the effective instruction document in sync with a saved skill edit."""
        if persist is None:
            yield
            return
        instructions, generation = self._context_instructions, self._generation
        with self._skill_manager.activation_transaction():
            try:
                yield
                if self._generation != generation:
                    persist()
            except BaseException:
                self._context_instructions, self._generation = instructions, generation
                raise

    def _commit_activation(self, result: SkillActivationResult) -> SkillActivationResponse:
        """Commit an activated skill to the aggregate instruction snapshot or roll it back."""
        instructions = self._build_instructions()
        size = self._with_agent_size(instructions)
        if size > self._max_bytes:
            if result["instructions_updated"]:
                self._skill_manager.deactivate(result["name"])
            return SkillOperationError(
                code="skill.instruction_budget_exceeded",
                title="Instruction budget exceeded",
                detail=f"Activating skill '{result['name']}' exceeds the instruction budget.",
                operation="activate_skill",
                metadata={"max_bytes": self._max_bytes, "required_bytes": size},
            )
        if result["instructions_updated"]:
            self._context_instructions = instructions
            self._generation += 1
        return result

    def _instruction_sections(
        self,
        agent: Agent | None = None,
        *,
        loaded: LoadedAgentInstructions | None = None,
        skills: SkillManager | None = None,
        pinned: PreparedInstructions | None = None,
        suffix: str | None = None,
    ) -> tuple[InstructionSection, ...]:
        """Capture the ordered, canonical sources from current or candidate state."""
        project_sources = self._project_sources if loaded is None else loaded.sources
        project_content = self._project_instructions if loaded is None else loaded.content
        skills = self._skill_manager if skills is None else skills
        sections = []
        if pinned is not None:
            sections.extend(
                part
                for part in pinned.sections
                if part.kind in {"agent_identity", "agent_instructions"}
            )
        elif agent is not None:
            sections.extend(
                (
                    InstructionSection("agent_identity", agent.identity.render(), "agent"),
                    InstructionSection(
                        "agent_instructions",
                        agent.render(),
                        agent.instructions.source,
                    ),
                ),
            )
        sections.extend(
            self._file_section("agents", source.path, source.content)
            for source in project_sources
            if source.content
        )
        if project_content and not project_sources:
            sections.append(InstructionSection("agents", project_content, "injected"))
        if self._runtime_environment is not None:
            sections.append(
                InstructionSection(
                    "runtime_environment",
                    self._runtime_environment.render(),
                    "runtime",
                ),
            )
        catalog = skills.catalog()
        if catalog:
            sections.append(InstructionSection("skill_catalog", catalog, "skill_discovery"))
        active = skills.activated_instructions
        if not active:
            return tuple(sections)
        first_active = len(sections)
        sections.extend(
            self._file_section("active_skill", skill.location, content, name=skill.name)
            for skill, content in active
        )
        required = build_instructions(self._render_sections(tuple(sections)), suffix) or ""
        required_bytes = (
            self._with_agent_size(required) if agent is None else self._encoded_size(required)
        )
        remaining_bytes = self._max_bytes - required_bytes
        remaining_chars = constants.MAX_CATALOG_CHARS - len(catalog or "")
        for index, (skill, _) in enumerate(active, start=first_active):
            description = f"<description>{escape(skill.description)}</description>\n"
            description_bytes = self._encoded_size(description)
            if len(description) <= remaining_chars and description_bytes <= remaining_bytes:
                remaining_chars -= len(description)
                remaining_bytes -= description_bytes
                section = sections[index]
                sections[index] = replace(section, content=description + section.content)
        return tuple(sections)

    def _file_section(
        self,
        kind: str,
        path: Path,
        content: str,
        *,
        name: str | None = None,
    ) -> InstructionSection:
        """Capture raw source provenance and render an allowed virtual base for links."""
        relative = None
        if self._workspace_root is not None and path.is_relative_to(self._workspace_root):
            relative = path.relative_to(self._workspace_root).as_posix()
        reference = CapturedInstruction(
            self._workspace_id if relative is not None else None,
            relative if self._workspace_id is not None else None,
            path,
            sha256_digest(content),
            content,
        )
        if (
            self._runtime_environment is not None
            and "[" in content
            and len(content) <= self._max_bytes
        ):
            directory = self._runtime_environment.working_directory
            workspace_paths = VirtualPath(
                workspace=directory,
                project_root=self._instruction_project_root(directory),
            )
            source = workspace_paths.display(str(path))
            if source != VirtualPath.EXTERNAL and markdown_link_destinations(content):
                content = (
                    f'<instruction_file path="{escape(source)}">\n{content}\n</instruction_file>'
                )
        label_source = path
        if self._workspace_label_root is not None and relative is not None:
            label_source = self._workspace_label_root / relative
        return InstructionSection(kind, content, str(label_source), reference, name=name)

    @staticmethod
    def _render_sections(sections: tuple[InstructionSection, ...]) -> str:
        """Render the leading document from the same sections used to compare revisions."""
        active = [section.render() for section in sections if section.kind == "active_skill"]
        body = [section.content for section in sections if section.kind != "active_skill"]
        if active:
            body.append("<active_skills>\n" + "\n".join(active) + "\n</active_skills>")
        return build_instructions(*body) or ""

    @staticmethod
    def _recovery_instruction(recovery: str | None) -> str | None:
        """Return centrally owned request-scoped recovery guidance."""
        if recovery == "repetition":
            return (
                "The previous generation was stopped after repetitive output. Produce one complete "
                "replacement response. Do not repeat phrases, sections, or prior output."
            )
        return None

    def _discovery_signature(self, working_directory: Path | None) -> tuple:
        """Return cheap metadata identifying discoverable instruction sources."""
        if working_directory is None:
            return ()
        paths = get_agents_files(working_directory, self._agents_filenames)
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
        return (
            str(working_directory),
            *fingerprints,
            SkillManager.discovery_signature(
                working_directory,
                workspace_root=self._workspace_root,
            ),
        )

    @staticmethod
    def _encoded_size(instructions: str | None) -> int:
        """Return the UTF-8 size of an optional instruction document."""
        return len((instructions or "").encode("utf-8"))

    @staticmethod
    def _load_diagnostics(loaded: LoadedAgentInstructions) -> list[str]:
        """Return diagnostics produced while loading project instructions."""
        return list(loaded.diagnostics)

    def _describe_refresh(
        self,
        working_directory: Path,
        loaded: LoadedAgentInstructions,
        signature: tuple,
    ) -> list[str]:
        """Describe effective project-source changes for observability."""
        changes = []
        previous_target = self._signature[0] if self._signature else None
        if previous_target != str(working_directory):
            changes.append(f"Instruction scope changed to '{working_directory}'.")
        previous = {str(source.path): source for source in self._project_sources}
        current = {str(source.path): source for source in loaded.sources}
        for path in sorted(previous.keys() - current.keys()):
            changes.append(f"Removed instruction source '{path}'.")
        for path in sorted(current.keys() - previous.keys()):
            changes.append(f"Added instruction source '{path}'.")
        for path in sorted(previous.keys() & current.keys()):
            before = previous[path]
            after = current[path]
            if before.content != after.content or before.truncated != after.truncated:
                changes.append(f"Changed instruction source '{path}'.")
        if self._signature != signature and not changes:
            changes.append("Skill catalog or activated skill instructions changed.")
        return changes
