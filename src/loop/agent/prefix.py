"""Prepare the durable agent input window and transient request context."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial

from ..backend import (
    Backend,
    BackendRequestFormatChangedError,
    CompactionPrompt,
    GenerationHyperparameters,
)
from ..configuration import ApplicationSettings, ContextSettings
from ..errors import Problem, ProblemException
from ..instructions import InstructionBudgetExceededError, InstructionsManager, PreparedInstructions
from ..model_selection import ModelSelection
from ..models import (
    CommandTiming,
    CompactionContextItem,
    DeveloperInput,
    InstructionLayout,
    Message,
    ModelContextItem,
    ReasoningConfiguration,
    ReasoningEffort,
    RequestedGenerationSettings,
    ToolDefinition,
)
from ..session import (
    Compaction,
    InstructionRevision,
    ModelDispatch,
    ModelWindow,
    ModelWindowConflictError,
    Session,
    SessionManager,
    WindowSettings,
)
from ..tools import skill_activation_tools
from ..utils import PathReference, new_uuid
from .agent import Agent
from .context import render_environment

WINDOW_SETTING_PATHS = {
    "app.agent_name": "agent_name",
    "backend.file_input_mode": "file_input_mode",
    **{f"tools.{name}": name for name in CommandTiming.model_fields},
}


@dataclass(frozen=True)
class AgentRequest:
    """Capture one staged logical request and its immutable window boundary.

    Args:
        session_id (str): Session captured for this request.
        previous_window (str | None): Window that must still be active at commit.
        previous_checkpoint (str | None): Checkpoint that must still be active at commit.
        window (ModelWindow): Effective prefix used by the request.
        dispatch (ModelDispatch): Exact record of model-only changes at this boundary.
        recorded (bool): Whether an uncertain dispatch already committed this record.
        may_compact (bool): Whether this is a fresh request that can compact the active context.
        check_headroom (bool): Whether to recheck the first dispatch using a checkpoint.
        input (list[ModelContextItem]): Model-visible items before artifact hydration.
        usage_offsets (dict[int, int]): Canonical usage and checkpoint boundaries mapped into input.
        instructions (str | None): Separate developer instructions when the layout uses them.
        leading (str | None): Countable instructions outside the transient guidance.
        separate_guidance (str): Transient guidance appended to the separate instruction field.
        trailing_guidance (tuple[DeveloperInput, ...]): Transient items appended to the input.
        hyperparameters (GenerationHyperparameters): Live generation controls.
        requested_settings (RequestedGenerationSettings): Settings selected before projecting
            provider input.
        environment_sample (str | None): Environment captured before applying the prompt budget.
        backend (Backend): Candidate provider client selected for this request.
        disclosure (ContextSettings): Disclosure policy used to capture this request.
        snapshot (PreparedInstructions): Source snapshot for the request and existing compactor.
    """

    session_id: str
    previous_window: str | None
    previous_checkpoint: str | None
    window: ModelWindow
    dispatch: ModelDispatch
    recorded: bool
    may_compact: bool
    check_headroom: bool
    input: list[ModelContextItem]
    usage_offsets: dict[int, int]
    instructions: str | None
    leading: str | None
    separate_guidance: str
    trailing_guidance: tuple[DeveloperInput, ...]
    hyperparameters: GenerationHyperparameters
    requested_settings: RequestedGenerationSettings
    environment_sample: str | None
    backend: Backend
    disclosure: ContextSettings
    snapshot: PreparedInstructions


@dataclass(frozen=True)
class _WindowTarget:
    """Capture the effective render settings before reading instruction sources."""

    backend: Backend
    model: str
    layout: InstructionLayout
    current: ModelWindow | None
    checkpoint: Compaction | None
    provider_state_start: int
    settings: WindowSettings


@dataclass(frozen=True, slots=True)
class _DispatchSample:
    """Keep transient rendering state for the latest admitted generation."""

    dispatch_id: str
    disclosure: ContextSettings | None
    environment: str | None
    separate_guidance: str
    trailing_guidance: tuple[DeveloperInput, ...]
    reasoning_effort: ReasoningEffort | None


@dataclass(frozen=True, slots=True)
class _DispatchRendering:
    """Identify the rendering and keep any input count from its completed generation."""

    window_id: str
    dispatch_id: str
    backend: Backend
    scope: object
    input_tokens: int | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class _GuidanceReplay:
    """Keep live generation guidance scoped to the window and disclosed environment."""

    session_id: str
    window_id: str
    backend: Backend
    scope: object
    environment: str | None
    items: dict[str, tuple[DeveloperInput, ...]] = field(default_factory=dict, compare=False)


class AgentContext:
    """Own the pinned prefix, live disclosure, and rebuild policy for an agent.

    Args:
        agent (Agent): Agent that supplies the intrinsic template and tool registry.
        backend (Backend): Active backend candidate.
        instructions (InstructionsManager): Instruction source and skill state owner.
        sessions (SessionManager): Durable context writer.
        selection (ModelSelection): Active model and explicit selection state.
        working_directory (PathReference): Directory used by the active tool runtime.
        settings (ContextSettings): User-owned disclosure and clock preferences.
    """

    agent: Agent
    backend: Backend
    _instructions: InstructionsManager
    _sessions: SessionManager
    _selection: ModelSelection
    _working_directory: PathReference
    _saved: WindowSettings
    _disclosure: ContextSettings
    _dispatch_sample: _DispatchSample | None
    _settled_rendering: _DispatchRendering | None
    _guidance_replay: _GuidanceReplay | None
    _invalidated_usage: tuple[str, int | None] | None

    def __init__(
        self,
        agent: Agent,
        backend: Backend,
        instructions: InstructionsManager,
        sessions: SessionManager,
        selection: ModelSelection,
        working_directory: PathReference,
        *,
        settings: ContextSettings,
    ) -> None:
        self.agent = agent
        self.backend = backend
        self._instructions = instructions
        self._sessions = sessions
        self._selection = selection
        self._working_directory = working_directory
        self._saved = WindowSettings(
            agent_name=agent.name,
            file_input_mode=backend.file_input_mode,
            **{
                name: getattr(agent.tools.registry.settings, name)
                for name in CommandTiming.model_fields
            },
        )
        self._disclosure = settings
        self._dispatch_sample = None
        self._settled_rendering = None
        self._guidance_replay = None
        self._invalidated_usage = None

    def replace_agent(self, agent: Agent) -> None:
        """Capture the agent definition for the next eligible window.

        Args:
            agent (Agent): New agent definition and tool owner.
        """
        self.agent = agent
        self._saved = self._saved.model_copy(update={"agent_name": agent.name})
        self.apply_window(self._sessions.session.window)

    def replace_backend(self, backend: Backend) -> None:
        """Publish the next backend candidate and authorize an explicitly changed route.

        Args:
            backend (Backend): Validated backend candidate.
        """
        switched = self.backend.route != backend.route
        self.backend = backend
        if switched:
            self.allow_route_switch()
        self._saved = self._saved.model_copy(update={"file_input_mode": backend.file_input_mode})

    def allow_route_switch(self) -> None:
        """Accept the configured route for the active session after an explicit user action."""
        self._sessions.allow_model_route(self.backend.route)

    def configure(self, settings: ApplicationSettings) -> None:
        """Save validated prefix preferences and immediately update disclosure and the clock.

        Args:
            settings (ApplicationSettings): Latest validated settings.
        """
        window = self._sessions.session.window
        self._saved = WindowSettings(
            agent_name=settings.app.agent_name,
            file_input_mode=settings.backend.file_input_mode,
            **settings.tools.command_timing(),
        )
        if self._disclosure != settings.context and self._dispatch_sample is not None:
            self._dispatch_sample = replace(
                self._dispatch_sample,
                disclosure=None,
                environment=None,
            )
        self._disclosure = settings.context
        self.apply_window(window)

    def pending(self, path: str) -> str | None:
        """Report an effective prefix value when its saved preference is deferred.

        Args:
            path (str): Dot-separated configuration key.

        Returns:
            str | None: Pending status including the effective value.
        """
        name = WINDOW_SETTING_PATHS.get(path)
        current = self._sessions.session.window
        if name is not None and current is not None:
            effective = getattr(current.settings, name)
            if getattr(self._candidate_settings(), name) != effective:
                return f"pending until the next context rebuild; effective value is {effective!r}"
        return None

    def apply_window(self, window: ModelWindow | None) -> None:
        """Apply the effective command timings and current timezone to live tools.

        Args:
            window (ModelWindow | None): Active window, or None for current saved defaults.
        """
        effective = window.settings if window is not None else self._saved
        self._instructions.bind_agent_budget(
            self._agent_for(effective),
            pinned=window.baseline if window is not None else None,
        )
        registry = self.agent.tools.registry
        current = registry.settings
        updates = {}
        for name in CommandTiming.model_fields:
            value = getattr(effective, name)
            previous = getattr(current, name)
            # Keep validation's numeric normalization even if the values compare equal.
            if type(previous) is not type(value) or previous != value:
                updates[name] = value
        timezone = self._disclosure.timezone
        if current.timezone != timezone:
            updates["timezone"] = timezone
        if updates:
            registry.settings = replace(current, **updates)

    def capture(self) -> ModelWindow:
        """Capture a rebuild with saved settings and freshly loaded instructions.

        Returns:
            ModelWindow: Rebuild candidate.
        """
        self._selection.resolve_initial_metadata()
        target = self._rebuild_target()
        snapshot = self._instructions.prepare(self._agent_for(target.settings))
        return self._new_window(target, snapshot)

    async def capture_async(self) -> ModelWindow:
        """Capture a rebuild using asynchronous instruction discovery.

        Returns:
            ModelWindow: Rebuild candidate.
        """
        await self._selection.resolve_initial_metadata_async()
        target = self._rebuild_target()
        snapshot = await self._instructions.prepare_async(self._agent_for(target.settings))
        if self.backend is not target.backend or self._target_model() != target.model:
            self._raise_stale_request()
        return self._new_window(target, snapshot)

    def preview_rebuild(self) -> ModelWindow:
        """Plan a rebuild using instruction sources already refreshed for generation.

        Returns:
            ModelWindow: Candidate with the settings and instructions a rebuild would adopt.

        Raises:
            ProblemException: If the session has no authorized model route.
            InstructionBudgetExceededError: If the candidate instructions exceed their limit.
        """
        target = self._rebuild_target()
        snapshot = self._instructions.snapshot(self._agent_for(target.settings))
        return self._new_window(target, snapshot)

    def _rebuild_target(self) -> _WindowTarget:
        """Select the authorized target with saved settings eligible for a rebuild."""
        return replace(self._window_target(), settings=self._candidate_settings())

    def check_rebuild(self, window: ModelWindow) -> bool:
        """Recheck captured instructions, tool safety, and route before publishing a rebuild.

        Args:
            window (ModelWindow): Candidate whose captured state must remain valid.

        Returns:
            bool: Whether the candidate can still be published.
        """
        snapshot = self._instructions.prepare(self._agent_for(window.settings))
        return self._rebuild_is_current(window, snapshot)

    async def check_rebuild_async(self, window: ModelWindow) -> bool:
        """Recheck a captured rebuild with asynchronous instruction discovery.

        Args:
            window (ModelWindow): Candidate whose captured state must remain valid.

        Returns:
            bool: Whether the candidate can still be published.
        """
        snapshot = await self._instructions.prepare_async(self._agent_for(window.settings))
        return self._rebuild_is_current(window, snapshot)

    def prepare(self, recovery: str | None) -> AgentRequest:
        """Prepare or replay one logical model request.

        Args:
            recovery (str | None): Request-local recovery strategy.

        Returns:
            AgentRequest: Captured model input and its durable dispatch record.

        Raises:
            ProblemException: The saved route is unavailable or the target changed.
        """
        self._selection.resolve_initial_metadata()
        target = self._window_target()
        snapshot = self._pending_snapshot(target.current, recovery)
        if snapshot is None:
            snapshot = self._instructions.prepare(
                self._agent_for(target.settings),
                recovery=recovery,
                pinned=target.current.baseline if target.current is not None else None,
            )
        return self._assemble(target, snapshot, recovery)

    async def prepare_async(self, recovery: str | None) -> AgentRequest:
        """Prepare a logical request using asynchronous instruction discovery.

        Args:
            recovery (str | None): Request-local recovery strategy.

        Returns:
            AgentRequest: Captured model input and its durable dispatch record.

        Raises:
            ProblemException: The saved route is unavailable or the target changed.
        """
        await self._selection.resolve_initial_metadata_async()
        target = self._window_target()
        snapshot = self._pending_snapshot(target.current, recovery)
        if snapshot is None:
            snapshot = await self._instructions.prepare_async(
                self._agent_for(target.settings),
                recovery=recovery,
                pinned=target.current.baseline if target.current is not None else None,
            )
        return self._assemble(target, snapshot, recovery)

    def _assemble(
        self,
        target: _WindowTarget,
        snapshot: PreparedInstructions,
        recovery: str | None,
    ) -> AgentRequest:
        """Project the prepared snapshot onto its captured window and replay order."""
        if self.backend is not target.backend or self._target_model() != target.model:
            self._raise_stale_request()
        if target.current is not None and not self._tools_still_eligible(target.current):
            target = self._window_target()
            snapshot = self._instructions.snapshot(
                self._agent_for(target.settings),
                recovery=recovery,
                pinned=target.current.baseline if target.current is not None else None,
            )
        session = self._sessions.session
        previous_window = session.window
        active_checkpoint = session.checkpoint()
        checkpoint = target.checkpoint
        window = target.current or self._new_window(target, snapshot)
        records = session.model_dispatches(window)
        stored = self._unsettled(session, records)
        hyperparameters = replace(self.agent.hyperparameters)
        requested_settings = RequestedGenerationSettings(
            reasoning_effort=hyperparameters.reasoning_effort,
            temperature=hyperparameters.temperature,
        )
        hyperparameters.reasoning_effort, reasoning = self.reasoning_configuration(window, records)
        revision = None
        if target.current is not None and stored is None:
            revision = InstructionRevision.compare(
                self._effective_snapshot(window, records),
                replace(snapshot, suffix=None),
            )
        dispatch = (
            stored
            if stored is not None and reasoning is None
            else ModelDispatch(
                id=str(new_uuid()),
                window_id=window.id,
                position=len(session.messages),
                revision=revision,
                reasoning=reasoning,
                reasoning_after_checkpoint=(
                    reasoning is not None and not records and window.checkpoint_id is not None
                ),
            )
        )
        recorded = dispatch is stored
        follows_default = not self._selection.selected
        if not recorded and window.follows_default != follows_default:
            window = window.model_copy(update={"follows_default": follows_default})
        disclosure = self._disclosure
        sample = self._sample_environment(window, (stored or dispatch).id, disclosure)
        replay = self._guidance_replay
        context, usage_offsets = session.generation_context(
            window,
            None if recorded else dispatch,
            request_guidance=(
                replay.items
                if replay is not None
                and replay
                == _GuidanceReplay(
                    session.id,
                    window.id,
                    target.backend,
                    target.backend.token_count_scope(window.model),
                    sample,
                )
                else None
            ),
        )
        environment = self._request_guidance(window, snapshot, sample, context)
        leading = window.leading_instructions(
            revision.snapshot
            if revision is not None
            else self._effective_snapshot(window, records),
            rebuilt=bool(checkpoint and checkpoint.coverage),
        )
        separate, trailing = _place_request_guidance(
            window.layout,
            leading,
            snapshot.suffix,
            environment,
            supports_trailing=(
                window.layout == "leading" and self.backend.supports_trailing_guidance(window.model)
            ),
        )
        first_dispatch = not records or (
            stored is not None and stored.position == records[0].position
        )
        context.extend(trailing)
        check_headroom = (
            first_dispatch
            and checkpoint is not None
            and (
                (target.current is not None and checkpoint.coverage is not None)
                or any(isinstance(item, CompactionContextItem) for item in checkpoint.context)
            )
        )
        return AgentRequest(
            session_id=session.id,
            previous_window=previous_window.id if previous_window is not None else None,
            previous_checkpoint=active_checkpoint.id if active_checkpoint is not None else None,
            window=window,
            dispatch=dispatch,
            recorded=recorded,
            may_compact=stored is None,
            check_headroom=check_headroom,
            input=context,
            usage_offsets=usage_offsets,
            instructions=((leading or "") + separate) or None,
            leading=leading,
            separate_guidance=separate,
            trailing_guidance=trailing,
            hyperparameters=hyperparameters,
            requested_settings=requested_settings,
            environment_sample=sample,
            backend=target.backend,
            disclosure=disclosure,
            snapshot=snapshot,
        )

    def reasoning_configuration(
        self,
        window: ModelWindow,
        records: Sequence[ModelDispatch] = (),
    ) -> tuple[ReasoningEffort | None, ReasoningConfiguration | None]:
        """Resolve the generation effort and any update that belongs in the input.

        Args:
            window (ModelWindow): Model window with the effort pinned at its start.
            records (Sequence[ModelDispatch]): Prior updates in replay order, empty for a rebuild.

        Returns:
            tuple[ReasoningEffort | None, ReasoningConfiguration | None]: Top-level effort and
                the input update needed to apply the live effort, if any.
        """
        effort = self.agent.hyperparameters.reasoning_effort
        if not self.backend.supports_reasoning_updates(window.model):
            return effort, None
        active_effort = next(
            (record.reasoning.effort for record in reversed(records) if record.reasoning),
            window.initial_reasoning_effort,
        )
        update = ReasoningConfiguration(effort) if effort != active_effort else None
        return window.initial_reasoning_effort, update

    def verify(self, request: AgentRequest, *, persisted: bool = False) -> None:
        """Check the replay boundary and the policy that authorizes transmission.

        Args:
            request (AgentRequest): The prepared model request.
            persisted (bool): The session write already checked the replay boundary.

        Raises:
            ProblemException: The session or request policy changed before transmission.
        """
        if not persisted:
            session = self._sessions.session
            checkpoint = session.checkpoint()
            if (
                session.id != request.session_id
                or len(session.messages) != request.dispatch.position
                or (session.window.id if session.window else None) != request.previous_window
                or (checkpoint.id if checkpoint else None) != request.previous_checkpoint
                or (
                    request.previous_window != request.window.id
                    and self._candidate_settings() != request.window.settings
                )
            ):
                self._raise_stale_request()
        live = self.agent.hyperparameters
        if (
            self.backend is not request.backend
            or self._disclosure != request.disclosure
            or (
                not request.recorded
                and self._instructions.generation != request.snapshot.generation
            )
            or self._target_model() != request.window.model
            or live.temperature != request.hyperparameters.temperature
            or live.reasoning_effort != request.requested_settings.reasoning_effort
            or not self._tools_still_eligible(request.window)
        ):
            self._raise_stale_request()

    @staticmethod
    def _raise_stale_request() -> None:
        """Report a local request that must be prepared again."""
        raise ProblemException(
            Problem(
                code="agent.stale_request",
                title="Could not prepare the request",
                detail="The model request changed before dispatch. Retry the turn.",
                operation="prepare_generation",
            ),
        )

    def verify_submission(self, request: AgentRequest, scope: object, *, sized: bool) -> object:
        """Check admission and identify the format about to be submitted.

        Args:
            request (AgentRequest): Durably admitted request.
            scope (object): Input format used during sizing.
            sized (bool): Whether the request has a checked input budget.

        Returns:
            object: The input format at submission after any transport discovery.

        Raises:
            ProblemException: The request policy changed before submission.
            BackendRequestFormatChangedError: The active format requires a new budget.
        """
        self.verify(request, persisted=True)
        if not sized:
            return request.backend.token_count_scope(request.window.model)
        try:
            request.backend.validate_token_count_scope(request.window.model, scope)
        except BackendRequestFormatChangedError:
            self._invalidated_usage = (request.window.id, self._sessions.session.usage_boundary)
            raise
        return scope

    def _usage_still_applies(self, window: ModelWindow) -> bool:
        """Invalidate observed usage on a format change until fresh usage arrives."""
        observation = (window.id, self._sessions.session.usage_boundary)
        rendering = self._settled_rendering
        if (
            rendering is not None
            and rendering.window_id == window.id
            and (
                rendering.backend is not self.backend
                or rendering.scope != self.backend.token_count_scope(window.model)
            )
        ):
            self._invalidated_usage = observation
        return self._invalidated_usage != observation

    def remember_dispatch(self, request: AgentRequest) -> None:
        """Keep the admitted request's transient rendering state.

        Args:
            request (AgentRequest): Durably admitted request.
        """
        self._dispatch_sample = _DispatchSample(
            dispatch_id=request.dispatch.id,
            disclosure=request.disclosure,
            environment=request.environment_sample,
            separate_guidance=request.separate_guidance,
            trailing_guidance=request.trailing_guidance,
            reasoning_effort=request.hyperparameters.reasoning_effort,
        )

    def remember_rendering(
        self,
        request: AgentRequest,
        scope: object,
        *,
        input_tokens: int | None,
    ) -> None:
        """Associate the completed reply with the submitted request format.

        Args:
            request (AgentRequest): Generation whose provider reply just completed.
            scope (object): Input format observed before the successful submission.
            input_tokens (int | None): Input tokens reported for that rendering, when available.
        """
        self._settled_rendering = _DispatchRendering(
            request.window.id,
            request.dispatch.id,
            request.backend,
            scope,
            input_tokens=input_tokens,
        )
        if request.backend.retains_request_guidance(request.window.model):
            replay = _GuidanceReplay(
                request.session_id,
                request.window.id,
                request.backend,
                scope,
                request.environment_sample,
            )
            if self._guidance_replay != replay:
                self._guidance_replay = replay
            if request.trailing_guidance:
                self._guidance_replay.items[request.dispatch.id] = request.trailing_guidance
        else:
            self._guidance_replay = None

    def _settled_sample(
        self,
        window: ModelWindow,
        records: Sequence[ModelDispatch],
    ) -> _DispatchSample | None:
        """Find the latest settled request that used the active renderer."""
        sample = self._dispatch_sample
        if (
            records
            and sample is not None
            and sample.dispatch_id == records[-1].id
            and sample.dispatch_id != self._sessions.session.pending_dispatch
            and self._settled_rendering
            == _DispatchRendering(
                window.id,
                sample.dispatch_id,
                self.backend,
                self.backend.token_count_scope(window.model),
            )
        ):
            return sample
        return None

    def verify_compaction_target(self, window: ModelWindow, backend: Backend) -> None:
        """Revalidate the selected destination before sending compaction history.

        Args:
            window (ModelWindow): Captured rebuild candidate.
            backend (Backend): Client selected when the candidate was captured.

        Raises:
            ModelWindowConflictError: If the selected model or client changed.
            ProblemException: If the route is no longer authorized for this session.
        """
        if self.backend is not backend or (window.route, window.model) != (
            backend.route,
            self._target_model(),
        ):
            raise ModelWindowConflictError("The captured compaction route changed.")

    def compaction_capacity(self, window: ModelWindow | None) -> int | None:
        """Return the admitted or newly selected model's context capacity.

        Args:
            window (ModelWindow | None): Planned request window, or the active window.

        Returns:
            int | None: Capacity of the model that will receive the rebuilt request.
        """
        return self._sessions.model_context_window(
            window,
            selected_capacity=self._selection.context_window,
        )

    def compaction_prompt(
        self,
        window: ModelWindow,
        before: int,
        *,
        input_budget: int,
        replay_end: int | None = None,
    ) -> CompactionPrompt | None:
        """Project the active generation prefix for a summary of earlier history.

        Args:
            window (ModelWindow): Rebuild candidate selecting the authorized route and settings.
            before (int): Exclusive canonical history position already safe to compact.
            input_budget (int): Limit for using measured usage to size a prefix.
            replay_end (int | None): End of a dispatched prefix whose tool rounds are complete.
                The compactor filters this optional retained tail before hydration.

        Returns:
            CompactionPrompt | None: Unhydrated prefix with an optional retained tail, or None
                when the route, instructions, attachments, disclosure, or reasoning layout changed.

        Raises:
            ProblemException: If the session has no authorized model route.
            ValueError: If the requested cutoff does not follow checkpointed history.
        """
        current = self._window_target().current
        if current is None or (current.route, current.model, current.settings.file_input_mode) != (
            window.route,
            window.model,
            window.settings.file_input_mode,
        ):
            return None
        session = self._sessions.session
        records = session.model_dispatches(current)
        sample = self._settled_sample(current, records)
        if sample is None or (current.layout != "suffix" and sample.separate_guidance):
            return None
        replay = self._guidance_replay
        if replay is not None and any(
            record.id in replay.items and record.position < max(before, replay_end or before)
            for record in records
        ):
            # A summary must not consume the generation-only history embedded in this prefix.
            return None
        snapshot = self._effective_snapshot(current, records)
        if snapshot.digest != window.baseline.digest or (
            current.layout != "leading"
            and any(record.position > before and record.revision is not None for record in records)
        ):
            return None
        position = records[-1].position
        start, end = sorted((before, position))
        if start < end and not self.backend.preserves_prefix_rendering(
            session.messages[start:end],
            current.model,
        ):
            return None
        checkpoint = session.checkpoint(current)
        leading = current.leading_instructions(
            snapshot,
            rebuilt=bool(checkpoint and checkpoint.coverage),
        )
        effort, _ = self.reasoning_configuration(current, records)
        if sample.reasoning_effort != effort:
            return None
        observed = session.usage_boundary
        occupied = None
        measured_dispatch = False
        without_request_guidance = not (sample.separate_guidance or sample.trailing_guidance)
        rendering = self._settled_rendering
        if (
            before <= position
            and rendering is not None
            and (measured_input := rendering.input_tokens) is not None
            and 0 < measured_input < input_budget
        ):
            occupied = measured_input
            measured_dispatch = without_request_guidance
        elif (
            observed is not None
            # Usage at the dispatch position can belong to an earlier reply.
            and position < observed
            and session.tokens > 0
            # The settled sample already checked the renderer. Honor any prior invalidation.
            and self._invalidated_usage != (current.id, observed)
        ):
            if before > observed and session.tokens >= input_budget:
                return None
            if before <= observed and session.tokens < input_budget:
                # The settled usage bounds this shorter prefix from above.
                occupied = session.tokens
        items = session.model_context(window=current, before=before)
        retained_tail = 0
        if (
            replay_end == position
            and before < position
            and occupied is not None
            and not sample.separate_guidance
        ):
            settled = session.model_context(window=current, before=position)
            tail = settled[len(items) :]
            if tail and settled[: len(items)] == items:
                items = settled
                retained_tail = len(tail)
        prefix_end = position if retained_tail else before
        return CompactionPrompt(
            items=items,
            instructions=leading,
            tools=current.tools,
            hyperparameters=replace(self.agent.hyperparameters, reasoning_effort=effort),
            input_token_estimate=occupied,
            retained_tail=retained_tail,
            input_token_estimate_is_upper_bound=occupied is not None
            and (not measured_dispatch or prefix_end != position),
        )

    def rebuild_guidance_tokens(
        self,
        window: ModelWindow,
        *,
        request: AgentRequest | None = None,
    ) -> int:
        """Estimate the extra generation context for request-local guidance after a rebuild.

        Args:
            window (ModelWindow): Candidate with a refreshed, durable baseline.
            request (AgentRequest | None): Prepared generation whose environment can be reused.

        Returns:
            int: Local estimate for guidance that stays outside the checkpoint and provider count.
        """
        snapshot = replace(window.baseline, suffix=self._instructions.request_suffix())
        sample = self._sample_environment(window, None, self._disclosure, request=request)
        environment = self._request_guidance(
            window,
            snapshot,
            sample,
            request.input if request is not None else self._sessions.session.messages,
        )
        leading = window.leading_instructions(rebuilt=True)
        separate, trailing = _place_request_guidance(
            window.layout,
            leading,
            snapshot.suffix,
            environment,
            supports_trailing=(
                window.layout == "leading" and self.backend.supports_trailing_guidance(window.model)
            ),
        )
        return _guidance_tokens(
            self.backend,
            window.model,
            leading=leading,
            separate=separate,
            trailing=trailing,
        )

    def occupied_tokens(self, request: AgentRequest, items: list[ModelContextItem]) -> int | None:
        """Use the provider count or the latest applicable generation usage.

        Args:
            request (AgentRequest): Prepared logical request to evaluate.
            items (list[ModelContextItem]): Hydrated and policy-prepared request input.

        Returns:
            int | None: Estimated occupancy, or None if rebuilt provider state cannot be measured.

        Raises:
            ProblemException: The request changed before counting or dispatch.
        """
        validate = partial(self.verify, request)
        validate()
        with (
            request.backend.file_projection(request.window.settings.file_input_mode),
            request.backend.request_validation(validate),
        ):
            count = request.backend.count_generation(
                items[: len(items) - len(request.trailing_guidance)],
                instructions=request.leading,
                tools=request.window.tools,
                model=request.window.model,
                hyperparameters=request.hyperparameters,
            )
            validate()
            return self._occupied_tokens(request, items, count)

    async def occupied_tokens_async(
        self,
        request: AgentRequest,
        items: list[ModelContextItem],
    ) -> int | None:
        """Asynchronously use the provider count or applicable generation usage.

        Args:
            request (AgentRequest): Prepared logical request to evaluate.
            items (list[ModelContextItem]): Hydrated and policy-prepared request input.

        Returns:
            int | None: Estimated occupancy, or None if rebuilt provider state cannot be measured.

        Raises:
            ProblemException: The request changed before counting or dispatch.
        """
        validate = partial(self.verify, request)
        validate()
        with (
            request.backend.file_projection(request.window.settings.file_input_mode),
            request.backend.request_validation(validate),
        ):
            count = await request.backend.count_generation_async(
                items[: len(items) - len(request.trailing_guidance)],
                instructions=request.leading,
                tools=request.window.tools,
                model=request.window.model,
                hyperparameters=request.hyperparameters,
            )
            validate()
            return self._occupied_tokens(request, items, count)

    def _occupied_tokens(
        self,
        request: AgentRequest,
        items: list[ModelContextItem],
        count: int | None,
    ) -> int | None:
        """Reuse observed usage only where the measured replay still applies."""
        guidance = _guidance_tokens(
            request.backend,
            request.window.model,
            leading=request.leading,
            separate=request.separate_guidance,
            trailing=request.trailing_guidance,
        )
        window = request.window
        usage_applies = self._usage_still_applies(window)
        if count is not None:
            return count + guidance
        if request.check_headroom or not usage_applies or len(items) != len(request.input):
            if any(isinstance(item, CompactionContextItem) for item in items):
                return None
            return request.backend.estimate_generation(
                items,
                instructions=request.instructions,
                tools=window.tools,
                model=window.model,
            )
        session = self._sessions.session
        same_window = (
            request.previous_window in (None, window.id)
            and request.previous_checkpoint == window.checkpoint_id
        )
        dispatch = request.dispatch
        inline = window.layout != "leading"
        rewritten = not inline and dispatch.revision is not None
        observed = max(0, session.tokens) if same_window else 0
        boundary = session.usage_boundary
        checkpoint = session.checkpoint(window)
        if checkpoint is not None:
            if boundary is not None and boundary < checkpoint.boundary:
                observed = 0
            if (
                not observed
                and same_window
                and request.previous_window is not None
                and checkpoint.coverage is not None
                and checkpoint.input_tokens_after
                and session.checkpoint_window_id(checkpoint) == window.id
            ):
                observed = checkpoint.input_tokens_after
                boundary = checkpoint.boundary
        if (
            observed
            and request.previous_window is not None
            and boundary is not None
            and (offset := request.usage_offsets.get(boundary)) is not None
        ):
            records = session.model_dispatches(window)
            updates = [record for record in records if record.position >= boundary]
            if not request.recorded:
                updates.append(dispatch)
            rewritten = not inline and any(record.revision is not None for record in updates)
            # Use the prepared tail so redaction and attachment deduplication affect the estimate.
            additions = items[offset : len(items) - len(request.trailing_guidance)]
            for record in updates:
                if record.reasoning_after_checkpoint and record.reasoning is not None:
                    additions.append(record.reasoning)
            if not rewritten:
                same_rendering = request.backend.preserves_prefix_rendering(additions, window.model)
                if (
                    guidance
                    and same_rendering
                    and not request.backend.retains_request_guidance(window.model)
                    and (sample := self._settled_sample(window, records)) is not None
                    and records[-1].position < boundary
                    and sample.separate_guidance == request.separate_guidance
                    and sample.trailing_guidance == request.trailing_guidance
                ):
                    guidance = 0
                added = request.backend.estimate_generation(
                    additions,
                    instructions=None,
                    tools=(),
                    model=window.model,
                )
                observed += added + guidance
                if same_rendering:
                    return observed
                # The format can change. Also estimate the full replay before fitting it.
        if any(isinstance(item, CompactionContextItem) for item in items):
            return None
        projected = request.backend.estimate_generation(
            items,
            instructions=request.instructions,
            tools=window.tools,
            model=window.model,
        )
        if rewritten:
            return projected
        return max(observed, projected)

    def _target_model(self) -> str:
        """Resolve the authorized target for this session."""
        self._sessions.require_model_route(self.backend.route)
        return self._selection.effective

    def _window_target(self) -> _WindowTarget:
        """Select a reusable window and checkpoint for the authorized target."""
        model = self._target_model()
        session = self._sessions.session
        route = self.backend.route
        layout = self.backend.instruction_layout(model)
        latest = session.checkpoint()
        checkpoint = latest
        current = session.window
        same_target = current is not None and (current.route, current.model, current.layout) == (
            route,
            model,
            layout,
        )
        if checkpoint is not None and (
            not self.backend.can_replay_checkpoint(
                checkpoint.context,
                model,
                prefix=layout != "leading"
                or bool(checkpoint.coverage and checkpoint.coverage.opening),
            )
            or not same_target
            and any(isinstance(item, CompactionContextItem) for item in checkpoint.context)
        ):
            checkpoint = None
        provider_state_start = (
            current.provider_state_start
            if same_target and checkpoint is latest
            else len(session.messages)
        )
        if current is not None and (
            not same_target
            or current.checkpoint_id != (checkpoint.id if checkpoint else None)
            or not self._tools_still_eligible(current)
        ):
            current = None
        return _WindowTarget(
            self.backend,
            model,
            layout,
            current,
            checkpoint,
            provider_state_start,
            current.settings if current is not None else self._candidate_settings(),
        )

    def _candidate_settings(self) -> WindowSettings:
        """Resolve the pending file projection for this deployment."""
        return self._saved.model_copy(
            update={
                "file_input_mode": self.backend.resolve_file_input_mode(
                    self._saved.file_input_mode,
                ),
            },
        )

    def _agent_for(self, settings: WindowSettings) -> Agent:
        """Render the agent identity pinned to the existing or candidate window."""
        return replace(self.agent, identity=replace(self.agent.identity, name=settings.agent_name))

    def _tools(self, settings: WindowSettings) -> tuple[ToolDefinition, ...]:
        """Render schemas using candidate timings without mutating execution behavior."""
        registry = self.agent.tools.registry
        effective = replace(
            registry.settings,
            **{name: getattr(settings, name) for name in CommandTiming.model_fields},
        )
        definitions = tuple(registry.definitions(settings=effective))
        if self._instructions.skill_manager.names or self._instructions.active_skill_identities:
            return definitions
        skill_tools = skill_activation_tools(self.agent.tools.tools)
        return tuple(tool for tool in definitions if tool.name not in skill_tools)

    def _new_window(self, target: _WindowTarget, snapshot: PreparedInstructions) -> ModelWindow:
        """Capture baseline, tools, and the initial effort at a rebuild."""
        previous = self._sessions.session.window
        checkpoint_id = target.checkpoint.id if target.checkpoint is not None else None
        initial_effort = (
            previous.initial_reasoning_effort
            if previous is not None
            and (previous.route, previous.model) == (target.backend.route, target.model)
            else self.agent.hyperparameters.reasoning_effort
        )
        return ModelWindow(
            id=str(new_uuid()),
            route=target.backend.route,
            model=target.model,
            layout=target.layout,
            settings=target.settings,
            baseline=replace(snapshot, suffix=None),
            tools=self._tools(target.settings),
            initial_reasoning_effort=initial_effort,
            checkpoint_id=checkpoint_id,
            provider_state_start=target.provider_state_start,
            follows_default=not self._selection.selected,
        )

    def _rebuild_is_current(self, window: ModelWindow, snapshot: PreparedInstructions) -> bool:
        """Confirm the candidate's route and sources without adopting newer pending preferences."""
        return (
            (window.route, window.model) == (self.backend.route, self._target_model())
            and InstructionRevision.compare(window.baseline, snapshot) is None
            and self._tools_still_eligible(window)
        )

    def _tools_still_eligible(self, window: ModelWindow) -> bool:
        """Detect withdrawn tools and skill availability while deferring optional schemas."""
        live = {tool.name: tool for tool in self._tools(window.settings)}
        skill_tools = frozenset(skill_activation_tools(self.agent.tools.tools))
        if {tool.name for tool in window.tools if tool.name in skill_tools} != (
            skill_tools & live.keys()
        ):
            return False
        return all(
            tool.name in live
            and set(tool.parameters.get("properties", {}))
            <= set(live[tool.name].parameters.get("properties", {}))
            for tool in window.tools
        )

    def _pending_snapshot(
        self,
        window: ModelWindow | None,
        recovery: str | None,
    ) -> PreparedInstructions | None:
        """Reuse the committed instructions with the current admission generation."""
        if window is None:
            return None
        session = self._sessions.session
        records = session.model_dispatches(window)
        if self._unsettled(session, records) is None:
            return None
        return replace(
            self._effective_snapshot(window, records),
            generation=self._instructions.generation,
            suffix=self._instructions.request_suffix(recovery),
        )

    @staticmethod
    def _unsettled(session: Session, records: tuple[ModelDispatch, ...]) -> ModelDispatch | None:
        """Find the last transport boundary when no canonical response has settled it."""
        if records:
            record = records[-1]
            if record.id == session.pending_dispatch and record.position == len(session.messages):
                return record
        return None

    @staticmethod
    def _effective_snapshot(
        window: ModelWindow,
        records: tuple[ModelDispatch, ...],
    ) -> PreparedInstructions:
        """Find the latest committed canonical instruction state in a window."""
        return next(
            (record.revision.snapshot for record in reversed(records) if record.revision),
            window.baseline,
        )

    def _sample_environment(
        self,
        window: ModelWindow,
        dispatch_id: str | None,
        disclosure: ContextSettings,
        *,
        request: AgentRequest | None = None,
    ) -> str | None:
        """Reuse only an authorized environment sample for the current model request."""
        cached = self._dispatch_sample
        if (
            request is not None
            and request.window.layout == window.layout
            and request.disclosure == disclosure
        ):
            return request.environment_sample
        if (
            cached is not None
            and cached.dispatch_id == dispatch_id
            and cached.disclosure == disclosure
        ):
            return cached.environment
        return render_environment(
            disclosure,
            self._working_directory,
            client_timezone=self.agent.tools.registry.settings.client_timezone,
            include_time=window.layout == "suffix",
        )

    def _request_guidance(
        self,
        window: ModelWindow,
        snapshot: PreparedInstructions,
        sample: str | None,
        history: Sequence[ModelContextItem],
    ) -> str | None:
        """Fit request-local environment and evidence guidance within the instruction budget."""
        instruction_bytes = len(snapshot.content_with_suffix.encode()) + len(
            window.tool_instructions.encode(),
        )
        if instruction_bytes > self._instructions.max_bytes:
            raise InstructionBudgetExceededError(
                "Prepared instructions exceed the configured instruction limit when including "
                "tool instructions.",
            )
        names = {definition.name for definition in window.tools}
        tools = tuple(tool for tool in self.agent.tools.tools if tool.name in names)
        guidance = tuple(
            section
            for tool in tools
            if tool.request_guidance is not None
            and (section := tool.request_guidance(history, tools))
        )
        skill_selection = None
        latest = history[-1] if history else None
        if isinstance(latest, Message) and latest.role == "user":
            catalog = (
                next(
                    (
                        section.content
                        for section in snapshot.sections
                        if section.kind == "skill_catalog"
                    ),
                    None,
                )
                if skill_activation_tools(tools)
                else None
            )
            skill_selection, pending = self._instructions.skill_manager.selection_guidance(
                latest.content,
                catalog,
                active=bool(snapshot.active_skills),
                focus_catalog=bool(guidance),
            )
            if pending:
                guidance = ()
        sections = []
        for section in (sample, skill_selection, *guidance):
            if section is not None:
                size = len(section.encode()) + 2
                if instruction_bytes + size <= self._instructions.max_bytes:
                    sections.append(section)
                    instruction_bytes += size
        return "\n\n".join(sections) or None


def _place_request_guidance(
    layout: InstructionLayout,
    leading: str | None,
    suffix: str | None,
    environment: str | None,
    *,
    supports_trailing: bool,
) -> tuple[str, tuple[DeveloperInput, ...]]:
    """Keep transient guidance in one replaceable item when the renderer supports it."""
    guidance = "\n\n".join(section for section in (suffix, environment) if section)
    if guidance and (layout == "inline" or supports_trailing):
        return "", (DeveloperInput(guidance, request_local=True),)
    return (f"\n\n{guidance}" if leading and guidance else guidance), ()


def _guidance_tokens(
    backend: Backend,
    model: str,
    *,
    leading: str | None,
    separate: str,
    trailing: tuple[DeveloperInput, ...],
) -> int:
    """Budget transient guidance with the backend estimator and no prefix scan."""
    if not trailing and not separate:
        return 0
    estimated = backend.estimate_generation(
        trailing,
        instructions=separate or None,
        tools=(),
        model=model,
    )
    if leading and separate:
        # Include the field framing to round the appended part up independently of the prefix.
        return estimated
    return estimated - backend.estimate_generation((), instructions=None, tools=(), model=model)
