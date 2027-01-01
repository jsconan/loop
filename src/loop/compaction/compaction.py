"""Coordinate context compaction for one active conversation session."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, TypeGuard, cast

from .. import constants
from ..backend import (
    Backend,
    BackendCompactionInputLimitError,
    BackendCompactionRefusedError,
    CompactionHeadroom,
    CompactionPrompt,
    GenerationHyperparameters,
    estimate_context,
)
from ..instructions import InstructionBudgetExceededError
from ..interaction import Interaction
from ..models import (
    CompactionContextItem,
    CompactionItem,
    CompactionMode,
    CompactionResult,
    ConversationItem,
    Message,
    ModelContextItem,
    Reasoning,
    ReasoningConfiguration,
    ReasoningEffort,
)
from ..session import (
    Compaction,
    InstructionSnapshot,
    ModelWindow,
    ModelWindowConflictError,
    SessionManager,
)
from ..telemetry import RunStage, measure_stage, telemetry_activity, telemetry_error
from ..utils import PathHolder, PathReference, format_duration, format_tokens, new_uuid, utc_now
from .planning import (
    CompactionLimitError,
    PortableBatch,
    RetainedContext,
    portable_batches,
    retained_replay_end,
)

if TYPE_CHECKING:
    from ..agent import AgentContext, AgentRequest

_UNDECLARED_CAPACITY = 32_768
_INITIAL_CHECKPOINT_ALLOWANCE = 1024
_RETAINED_REQUEST_BYTES = 1024


@dataclass(frozen=True)
class _Attempt:
    """Capture a rebuild candidate and the session boundaries it may replace."""

    session_id: str
    previous_window: str | None
    previous_checkpoint: str | None
    backend: Backend
    validate_target: Callable[[], None]
    window: ModelWindow
    hyperparameters: GenerationHyperparameters
    retained: RetainedContext
    opening: list[ModelContextItem]
    tail: list[ModelContextItem]
    native_tail: list[ModelContextItem] | None
    middle: list[ConversationItem]
    previous_items: tuple[CompactionItem, ...]
    previous_context_tokens: int | None
    has_covered_history: bool
    uncovered: list[ConversationItem]
    retained_request: str | None
    replay_covers_source: bool
    check_retained: bool
    available: int
    capacity: int
    capacity_known: bool
    native_support: bool | None
    rebuild_checkpoint: bool = False
    slice_oversized: bool = False

    @property
    def has_prefix(self) -> bool:
        """Check whether rebuilt input puts canonical items before the checkpoint."""
        return bool(self.opening) or self.window.layout != "leading"

    @property
    def summary_source(self) -> tuple[ModelContextItem, ...]:
        """Select the reusable checkpoint and the history it has yet to cover."""
        return (*self.previous_items, *self.uncovered)

    @property
    def portable_history(self) -> list[ConversationItem]:
        """Reuse an empty checkpoint's coverage when building a standalone summary."""
        return (
            self.uncovered if self.has_covered_history and not self.previous_items else self.middle
        )

    @property
    def has_opaque_checkpoint(self) -> bool:
        """Identify a checkpoint that requires native compaction to update."""
        return any(isinstance(item, CompactionContextItem) for item in self.previous_items)


@dataclass(frozen=True)
class _PortablePlan:
    """Select history and an initial checkpoint for portable batches."""

    history: list[ConversationItem]
    checkpoint: tuple[CompactionItem, ...] = ()
    split_full: bool = False
    output_limit: int | None = None


@dataclass(frozen=True)
class _FitEstimate:
    """Bind the input budget to its rendering, reasoning controls, and local guidance."""

    prefix_tokens: int
    reasoning: tuple[ReasoningEffort | None, ReasoningConfiguration | None]
    guidance: int
    scope: object

    @property
    def total_tokens(self) -> int:
        """Include transient guidance when checking whether generation fits."""
        return self.prefix_tokens + self.guidance


@dataclass(frozen=True, slots=True)
class _SummaryMeasurement:
    """Keep the last provider count for the selected history in an active run."""

    scope: tuple[object, ...]
    source: tuple[ModelContextItem, ...]
    headroom: int


class ContextCompaction:
    """Compact active model context when generation or the planned summary needs room.

    Args:
        session_manager (SessionManager): Active session context and checkpoint persistence.
        context (AgentContext): Owner of the candidate model window and its backend.
        interaction (Interaction): Service used to report compaction progress and outcomes.
        working_directory (str | Path | PathReference): Current working-directory reference.
        mode (CompactionMode): Portable summary mode. Append can reuse an eligible generation
            prefix. Prepend always uses the isolated summary.
        reserve_tokens (int | None): Optional additional minimum headroom for the generation
            request. None uses the generation and compaction request budgets. Overrides that
            would consume the window also use those budgets.

    Raises:
        ValueError: If the mode is invalid or an explicit reserve is not a positive integer.
    """

    _session_manager: SessionManager
    _context: AgentContext
    _interaction: Interaction
    _working_directory: PathReference
    _mode: CompactionMode
    _reserve_tokens: int | None
    _summary_measurement: _SummaryMeasurement | None

    def __init__(
        self,
        session_manager: SessionManager,
        context: AgentContext,
        interaction: Interaction,
        working_directory: str | Path | PathReference,
        *,
        mode: CompactionMode = constants.DEFAULT_COMPACTION_MODE,
        reserve_tokens: int | None = None,
    ) -> None:
        self._session_manager = session_manager
        self._context = context
        self._interaction = interaction
        self._working_directory = PathHolder.from_value(working_directory)
        self._summary_measurement = None
        self.mode = mode
        self.reserve_tokens = reserve_tokens

    @property
    def mode(self) -> CompactionMode:
        """Return the portable summary mode.

        Returns:
            CompactionMode: Append or prepend.
        """
        return self._mode

    @mode.setter
    def mode(self, mode: CompactionMode) -> None:
        """Select how the next portable summary is issued.

        Args:
            mode (CompactionMode): Append to an eligible generation prefix or use prepend.

        Raises:
            ValueError: If mode is neither append nor prepend.
        """
        if mode not in ("append", "prepend"):
            raise ValueError("Compaction mode must be 'append' or 'prepend'.")
        self._mode = mode

    @property
    def reserve_tokens(self) -> int | None:
        """Return the configured reserve for automatic compaction.

        Returns:
            int | None: Explicit token reserve, or None to use the request budgets.
        """
        return self._reserve_tokens

    @reserve_tokens.setter
    def reserve_tokens(self, reserve_tokens: int | None) -> None:
        """Set the token reserve for subsequent automatic compaction checks.

        Args:
            reserve_tokens (int | None): Positive number of tokens to keep free, or None to use
                the request budgets.

        Raises:
            ValueError: If the reserve is not a positive integer.
        """
        if reserve_tokens is not None and (
            not isinstance(reserve_tokens, int)
            or isinstance(reserve_tokens, bool)
            or reserve_tokens <= 0
        ):
            raise ValueError("Compaction reserve must be a positive integer.")
        self._reserve_tokens = reserve_tokens

    def can_compact(self, window: ModelWindow | None = None) -> bool:
        """Check whether canonical history has new context beyond the last checkpoint.

        Args:
            window (ModelWindow | None): Staged window, or the active window by default.

        Returns:
            bool: Whether an automatic rebuild could advance the captured source history.
        """
        session = self._session_manager.session
        checkpoint = session.checkpoint(window)
        return len(session.messages) > (checkpoint.boundary if checkpoint is not None else 0)

    def needed(
        self,
        occupied: int | None = None,
        *,
        request: AgentRequest | None = None,
    ) -> bool:
        """Check the generation and planned compaction requests against their budgets.

        Args:
            occupied (int | None): Estimated occupied tokens, or the last observed usage.
            request (AgentRequest | None): Prepared generation, or None to use the active window.

        Returns:
            bool: Whether automatic compaction could make room for the next request.

        Raises:
            ProblemException: If the model route is unauthorized or the previewed request changed.
            ModelWindowConflictError: If a preview without a generation request loses its target.
        """
        decision = self._automatic_candidate(occupied, request)
        if not isinstance(decision, _Attempt):
            return decision
        source = decision.summary_source
        cached = self._measured_summary_headroom(decision, source)
        if cached is not None:
            return cached <= 0
        try:
            history = self._session_manager.hydrate_context(list(source))
        except ValueError:
            return self._preview_unavailable()
        validate = partial(self._validate_preview, decision, request)
        validate()
        with (
            decision.backend.file_projection(decision.window.settings.file_input_mode),
            decision.backend.request_validation(validate),
        ):
            headroom = decision.backend.compaction_headroom(
                history,
                capacity=decision.capacity,
                model=decision.window.model,
                prefix=decision.has_prefix,
                hyperparameters=decision.hyperparameters,
                checkpoint_items=len(decision.previous_items),
            )
        validate()
        self._remember_summary_measurement(decision, source, headroom)
        return headroom.tokens <= 0

    @staticmethod
    def _preview_unavailable() -> bool:
        """Keep a fitting generation request when its speculative summary source is unreadable."""
        telemetry_activity("compaction.preview_unavailable", component="compaction")
        return False

    def _validate_preview(self, attempt: _Attempt, request: AgentRequest | None) -> None:
        """Check the owning generation request or the standalone preview target."""
        if request is None:
            attempt.validate_target()
        else:
            self._context.verify(request)

    def _automatic_candidate(
        self,
        occupied: int | None,
        request: AgentRequest | None,
    ) -> bool | _Attempt:
        """Resolve the trigger or return the summary candidate that needs sizing."""
        window = request.window if request is not None else self._session_manager.session.window
        capacity = self._context.compaction_capacity(window)
        if capacity is None or not self.can_compact(window):
            return False
        limit = self._generation_input_budget(capacity)
        reserve = self.reserve_tokens
        if reserve is not None and reserve < capacity:
            limit = min(limit, capacity - reserve)
        tokens = self._session_manager.tokens if occupied is None else occupied
        if tokens >= limit:
            return True
        if window is None:
            return False
        try:
            attempt = next(
                self._plan(self._context.preview_rebuild(), retry=False, request=request),
            )
        except CompactionLimitError, InstructionBudgetExceededError:
            return False
        if attempt.check_retained or not attempt.uncovered:
            return False
        if attempt.has_opaque_checkpoint:
            return (
                attempt.previous_context_tokens is not None
                and self._native_summary_tokens(attempt, attempt.uncovered) >= capacity
            )
        return attempt

    def _summary_scope(self, attempt: _Attempt) -> tuple[object, ...] | None:
        """Scope a count to the run, budget, compaction route, and backend format."""
        run_id = self._session_manager.session.active_run_id
        if run_id is None:
            return None
        window = attempt.window
        return (
            attempt.session_id,
            run_id,
            attempt.backend,
            window.model,
            window.settings.file_input_mode,
            attempt.has_prefix,
            attempt.native_support,
            attempt.capacity,
            attempt.available,
            attempt.hyperparameters.reasoning_effort,
            len(attempt.previous_items),
            attempt.backend.token_count_scope(window.model),
        )

    def _measured_summary_headroom(
        self,
        attempt: _Attempt,
        source: tuple[ModelContextItem, ...] | None = None,
    ) -> int | None:
        """Reuse a measured plan before loading its unchanged immutable attachments."""
        previous = self._summary_measurement
        if (
            previous is not None
            and previous.scope == self._summary_scope(attempt)
            and previous.source == (attempt.summary_source if source is None else source)
        ):
            return previous.headroom
        return None

    def _remember_summary_measurement(
        self,
        attempt: _Attempt,
        source: tuple[ModelContextItem, ...],
        headroom: CompactionHeadroom,
    ) -> None:
        """Keep provider evidence for the same source without retaining hydrated artifacts."""
        if headroom.measured and (scope := self._summary_scope(attempt)) is not None:
            self._summary_measurement = _SummaryMeasurement(
                scope,
                deepcopy(source),
                headroom.tokens,
            )

    def compact_if_needed(
        self,
        occupied: int | None = None,
        *,
        request: AgentRequest | None = None,
    ) -> bool:
        """Rebuild the session if observed or projected context reaches the compaction budget.

        Args:
            occupied (int | None): Estimated occupied tokens, or the last observed usage.
            request (AgentRequest | None): Prepared generation, or None to use the active window.

        Returns:
            bool: Whether a checkpoint was committed.

        Raises:
            ProblemException: If the model route is unauthorized or the previewed request changed.
            ModelWindowConflictError: If a preview without a generation request loses its target.
            ValueError: If a required rebuild cannot hydrate a source attachment.
        """
        with measure_stage(RunStage.SIZING):
            needed = self.needed(occupied, request=request)
        return needed and self.compact(slice_oversized=self._slice_needed(occupied, request))

    async def compact_if_needed_async(
        self,
        occupied: int | None = None,
        *,
        request: AgentRequest | None = None,
    ) -> bool:
        """Rebuild the session asynchronously when context reaches the compaction budget.

        Args:
            occupied (int | None): Estimated occupied tokens, or the last observed usage.
            request (AgentRequest | None): Prepared generation, or None to use the active window.

        Returns:
            bool: Whether a checkpoint was committed.

        Raises:
            ProblemException: If the model route is unauthorized or the previewed request changed.
            ModelWindowConflictError: If a preview without a generation request loses its target.
            ValueError: If a required rebuild cannot hydrate a source attachment.
            asyncio.CancelledError: If preview or compaction is cancelled.
        """
        with measure_stage(RunStage.SIZING):
            needed = await self._needed_async(occupied, request)
        return needed and await self.compact_async(
            slice_oversized=self._slice_needed(occupied, request),
        )

    def _slice_needed(self, occupied: int | None, request: AgentRequest | None) -> bool:
        """Permit slicing when a pending request cannot be sized or fitted."""
        return (
            request is not None and self.generation_output_budget(occupied, request.window) is None
        )

    async def _needed_async(self, occupied: int | None, request: AgentRequest | None) -> bool:
        """Check asynchronous generation budgets and summary headroom before rebuilding."""
        decision = self._automatic_candidate(occupied, request)
        if not isinstance(decision, _Attempt):
            return decision
        source = decision.summary_source
        cached = self._measured_summary_headroom(decision, source)
        if cached is not None:
            return cached <= 0
        try:
            history = await self._session_manager.hydrate_context_async(list(source))
        except ValueError:
            return self._preview_unavailable()
        validate = partial(self._validate_preview, decision, request)
        validate()
        with (
            decision.backend.file_projection(decision.window.settings.file_input_mode),
            decision.backend.request_validation(validate),
        ):
            headroom = await decision.backend.compaction_headroom_async(
                history,
                capacity=decision.capacity,
                model=decision.window.model,
                prefix=decision.has_prefix,
                hyperparameters=decision.hyperparameters,
                checkpoint_items=len(decision.previous_items),
            )
        validate()
        self._remember_summary_measurement(decision, source, headroom)
        return headroom.tokens <= 0

    def generation_output_budget(self, occupied: int | None, window: ModelWindow) -> int | None:
        """Leave the required generation reserve and bound output by the remaining capacity.

        Args:
            occupied (int | None): Measured or estimated input tokens, when available.
            window (ModelWindow): Window prepared for the next generation request.

        Returns:
            int | None: Available output tokens, or None when the required reserve cannot fit.
        """
        capacity = self._context.compaction_capacity(window) or _UNDECLARED_CAPACITY
        if occupied is None or occupied > self._generation_input_budget(capacity):
            return None
        return capacity - occupied

    def _generation_input_budget(self, capacity: int) -> int:
        """Keep the backend's output allowance available for generation."""
        return capacity - self._context.backend.generation_reserve(capacity)

    def compact(self, *, retry: bool = False, slice_oversized: bool = False) -> bool:
        """Capture, build, and atomically commit a fresh model context.

        Args:
            retry (bool): Rebuild an existing checkpoint whose replay cannot be sized or fitted.
            slice_oversized (bool): Permit evidence slicing to fit a pending generation request.

        Returns:
            bool: Whether an eligible rebuilt context was committed.

        Raises:
            ProblemException: If the model route is unauthorized.
            SessionExecutionConflictError: If another execution owns the session.
            ValueError: If working storage or the captured context is invalid.
            OSError: If working storage cannot be inspected or locked.
        """
        with measure_stage(RunStage.COMPACTION), self._session_manager.execution():
            return self._compact(retry=retry, slice_oversized=slice_oversized)

    def _compact(self, *, retry: bool, slice_oversized: bool) -> bool:
        """Build a checkpoint under the current session's execution lease."""
        started_at = perf_counter()
        window = self._context.capture()
        try:
            attempts = self._attempts(window, retry=retry, slice_oversized=slice_oversized)
            if attempts is None:
                return False
            allow_replay = True
            result = None
            for attempt in attempts:
                with (
                    attempt.backend.file_projection(window.settings.file_input_mode),
                    attempt.backend.generation_warnings(self._interaction.warning),
                ):
                    if attempt.check_retained and not self._fits(
                        attempt,
                        self._estimate(attempt, CompactionResult(items=())),
                    ):
                        return self._unfit()
                    result = self._summarize(attempt, allow_replay=allow_replay)
                    if result is None:
                        return self._empty_result()
                    fit = self._estimate(attempt, result)
                    if (
                        result.items
                        and not self._fits(attempt, fit)
                        and (result.replayed or self._native_result(result))
                    ):
                        if result.replayed:
                            result = None
                            with suppress(CompactionLimitError, BackendCompactionInputLimitError):
                                result = self._summarize(
                                    replace(attempt, native_support=False),
                                    allow_replay=False,
                                )
                        else:
                            result = self._portable(attempt)
                        fit = self._estimate(attempt, result) if result is not None else None
                if self._fits(attempt, fit):
                    break
                allow_replay = allow_replay and not attempt.uncovered
            else:
                if not self._text_checkpoint(result) or not attempt.slice_oversized:
                    return self._unfit()
                with (
                    attempt.backend.file_projection(window.settings.file_input_mode),
                    attempt.backend.generation_warnings(self._interaction.warning),
                ):
                    baseline = self._estimate(attempt, CompactionResult(items=()))
                    plan = self._checkpoint_refit_plan(attempt, result, baseline)
                    if plan is None:
                        return self._unfit()
                    result = self._portable(attempt, plan)
                    fit = self._estimate(attempt, result) if self._text_checkpoint(result) else None
                if not self._fits(attempt, fit):
                    return self._unfit()
        except ModelWindowConflictError:
            return self._stale()
        except NotImplementedError:
            return self._unsupported()
        except (
            CompactionLimitError,
            BackendCompactionInputLimitError,
            BackendCompactionRefusedError,
        ) as error:
            self._interaction.warning(str(error))
            return False
        if not self._context.check_rebuild(window):
            return self._stale()
        checkpoint = self._checkpoint(attempt, result, fit.prefix_tokens)
        try:
            self._validate_fit(attempt, fit)
            self._session_manager.commit_model_window(
                attempt.session_id,
                attempt.previous_window,
                attempt.previous_checkpoint,
                attempt.window,
                checkpoint=checkpoint,
            )
        except ModelWindowConflictError:
            return self._stale()
        self._context.apply_window(attempt.window)
        self._report_completion(checkpoint, started_at)
        return True

    async def compact_async(self, *, retry: bool = False, slice_oversized: bool = False) -> bool:
        """Capture and commit a rebuilt context using asynchronous provider operations.

        Args:
            retry (bool): Rebuild an existing checkpoint whose replay cannot be sized or fitted.
            slice_oversized (bool): Permit evidence slicing to fit a pending generation request.

        Returns:
            bool: Whether an eligible rebuilt context was committed.

        Raises:
            ProblemException: If the model route is unauthorized.
            SessionExecutionConflictError: If another execution owns the session.
            ValueError: If working storage or the captured context is invalid.
            OSError: If working storage cannot be inspected or locked.
            asyncio.CancelledError: Rebuild or checkpoint persistence was cancelled.
        """
        with measure_stage(RunStage.COMPACTION), self._session_manager.execution():
            return await self._compact_async(retry=retry, slice_oversized=slice_oversized)

    async def _compact_async(self, *, retry: bool, slice_oversized: bool) -> bool:
        """Build a checkpoint asynchronously under the session's execution lease."""
        started_at = perf_counter()
        window = await self._context.capture_async()
        try:
            attempts = self._attempts(window, retry=retry, slice_oversized=slice_oversized)
            if attempts is None:
                return False
            allow_replay = True
            result = None
            for attempt in attempts:
                with (
                    attempt.backend.file_projection(window.settings.file_input_mode),
                    attempt.backend.generation_warnings(self._interaction.warning),
                ):
                    if attempt.check_retained and not self._fits(
                        attempt,
                        await self._estimate_async(attempt, CompactionResult(items=())),
                    ):
                        return self._unfit()
                    result = await self._summarize_async(attempt, allow_replay=allow_replay)
                    if result is None:
                        return self._empty_result()
                    fit = await self._estimate_async(attempt, result)
                    if (
                        result.items
                        and not self._fits(attempt, fit)
                        and (result.replayed or self._native_result(result))
                    ):
                        if result.replayed:
                            result = None
                            with suppress(CompactionLimitError, BackendCompactionInputLimitError):
                                result = await self._summarize_async(
                                    replace(attempt, native_support=False),
                                    allow_replay=False,
                                )
                        else:
                            result = await self._portable_async(attempt)
                        fit = (
                            await self._estimate_async(attempt, result)
                            if result is not None
                            else None
                        )
                if self._fits(attempt, fit):
                    break
                allow_replay = allow_replay and not attempt.uncovered
            else:
                if not self._text_checkpoint(result) or not attempt.slice_oversized:
                    return self._unfit()
                with (
                    attempt.backend.file_projection(window.settings.file_input_mode),
                    attempt.backend.generation_warnings(self._interaction.warning),
                ):
                    baseline = await self._estimate_async(attempt, CompactionResult(items=()))
                    plan = self._checkpoint_refit_plan(attempt, result, baseline)
                    if plan is None:
                        return self._unfit()
                    result = await self._portable_async(attempt, plan)
                    fit = (
                        await self._estimate_async(attempt, result)
                        if self._text_checkpoint(result)
                        else None
                    )
                if not self._fits(attempt, fit):
                    return self._unfit()
        except ModelWindowConflictError:
            return self._stale()
        except NotImplementedError:
            return self._unsupported()
        except (
            CompactionLimitError,
            BackendCompactionInputLimitError,
            BackendCompactionRefusedError,
        ) as error:
            self._interaction.warning(str(error))
            return False
        checkpoint = self._checkpoint(attempt, result, fit.prefix_tokens)
        try:
            await self._session_manager.commit_model_window_async(
                attempt.session_id,
                attempt.previous_window,
                attempt.previous_checkpoint,
                attempt.window,
                checkpoint=checkpoint,
                validate=lambda: self._validate_fit(attempt, fit),
            )
        except ModelWindowConflictError:
            return self._stale()
        self._context.apply_window(attempt.window)
        self._report_completion(checkpoint, started_at)
        return True

    def _attempts(
        self,
        window: ModelWindow,
        *,
        retry: bool,
        slice_oversized: bool,
    ) -> Iterator[_Attempt] | None:
        """Start a rebuild, allowing a retry when existing context exceeds the live budget."""
        session = self._session_manager.session
        current = session.window
        if current is None and not session.messages:
            self._interaction.warning("There is no new session context to compact.")
            return None
        if (
            not retry
            and not self.can_compact()
            and current is not None
            and window.checkpoint_id == current.checkpoint_id
            and (window.route, window.model, window.settings, window.baseline.digest, window.tools)
            == (
                current.route,
                current.model,
                current.settings,
                current.baseline.digest,
                current.tools,
            )
        ):
            capacity = self._context.compaction_capacity(window)
            if capacity is None or session.tokens <= self._generation_input_budget(capacity):
                self._interaction.warning("There is no new session context to compact.")
                return None
            retry = True
        attempts = self._plan(window, retry=retry, slice_oversized=slice_oversized)
        self._interaction.info("Compacting session context...")
        telemetry_activity("compaction.started", component="compaction", model=window.model)
        return attempts

    def _plan(
        self,
        window: ModelWindow,
        *,
        retry: bool,
        request: AgentRequest | None = None,
        slice_oversized: bool = False,
    ) -> Iterator[_Attempt]:
        """Apply the same retention rules to previews and rebuilds at the captured frontier."""
        session = self._session_manager.session
        backend = self._context.backend
        hyperparameters = replace(self._context.agent.hyperparameters)
        previous = session.checkpoint()
        current = session.window
        replay = request is None and self.mode == "append"
        active_request = request is None and session.active_run is not None
        dispatch = None
        if (
            current is not None
            and (replay or active_request)
            and (current.route, current.model) == (window.route, window.model)
        ):
            dispatches = session.model_dispatches(current)
            dispatch = dispatches[-1] if dispatches else None
        replay_end = dispatch.position if replay and dispatch is not None else None
        dispatched_before = (
            dispatch.position
            if active_request and dispatch is not None and dispatch.id != session.pending_dispatch
            else 0
        )
        checkpoint_id = window.checkpoint_id
        previous_coverage = (
            previous.coverage if previous is not None and previous.id == checkpoint_id else None
        )
        previous_middle = (
            RetainedContext(previous.boundary, previous_coverage).middle
            if previous_coverage is not None
            else ()
        )
        if previous_middle and not previous.context and not previous.empty_summary:
            previous_coverage = None
        retain = partial(
            RetainedContext.candidates,
            session,
            replay_end=replay_end,
            discarded_coverage=(
                previous_coverage
                if previous and previous.empty_summary and not previous.context
                else None
            ),
        )
        window = window.model_copy(update={"checkpoint_id": str(new_uuid())})
        validate_target = partial(self._context.verify_compaction_target, window, backend)
        limit = self._context.compaction_capacity(window)
        capacity = limit or _UNDECLARED_CAPACITY
        available = self._generation_input_budget(capacity)
        baseline = [window.baseline_item(rebuilt=True)] if window.layout != "leading" else []
        overhead = backend.estimate_generation(
            baseline,
            instructions=window.leading_instructions(rebuilt=True),
            tools=window.tools,
            model=window.model,
        )
        guidance_tokens = self._context.rebuild_guidance_tokens(window, request=request)
        retain_budget = available - overhead - guidance_tokens
        candidates = ()
        if retain_budget >= 0:
            allowance = min(_INITIAL_CHECKPOINT_ALLOWANCE, retain_budget // 4)
            with suppress(CompactionLimitError):
                candidates = retain(retain_budget - allowance)
            # The active request takes priority over speculative space for a summary.
            if not candidates and allowance:
                with suppress(CompactionLimitError):
                    candidates = retain(retain_budget)
        minimum_cut = 0
        if retry and previous_coverage is not None and previous.boundary == len(session.messages):
            minimum_cut = previous_coverage.cut

        def project() -> Iterator[_Attempt]:
            """Replay each alternative against the same captured history frontier."""
            attempt = None
            for retained in (*candidates, None):
                check_retained = retained is None
                if retained is None:
                    # Measure the mandatory tail after exhausting the optional retention plans.
                    (retained,) = retain(None)
                    if retained in candidates:
                        break
                if retained.coverage.cut < minimum_cut:
                    continue
                middle = retained.middle
                opening = [session.messages[index] for index in retained.coverage.opening]
                prefix = bool(opening) or window.layout != "leading"
                native_support = (
                    backend.native_compaction_support(window.model, prefix=prefix)
                    if limit is not None
                    else False
                )
                previous_items = ()
                previous_context_tokens = None
                has_covered_history = False
                uncovered = middle
                replay_covers_source = previous is None
                if previous_coverage is not None:
                    covered = len(previous_middle)
                    contiguous = middle[:covered] == previous_middle
                    reusable = contiguous or (previous.empty_summary and not previous.context)
                    if reusable and backend.can_replay_checkpoint(
                        previous.context,
                        window.model,
                        prefix=prefix,
                    ):
                        if contiguous:
                            remainder = middle[covered:]
                        else:
                            # An empty checkpoint has no summary text to place in order.
                            discarded = set(previous_middle)
                            remainder = tuple(index for index in middle if index not in discarded)
                        if (
                            not remainder
                            or native_support is not False
                            or not any(
                                isinstance(item, CompactionContextItem) for item in previous.context
                            )
                        ):
                            previous_items = previous.context
                            previous_context_tokens = previous.input_tokens_after
                            has_covered_history = len(remainder) < len(middle)
                            uncovered = remainder
                            replay_covers_source = retained.coverage.cut >= previous_coverage.cut
                attempt = _Attempt(
                    session_id=session.id,
                    previous_window=current.id if current is not None else None,
                    previous_checkpoint=previous.id if previous is not None else None,
                    backend=backend,
                    validate_target=validate_target,
                    window=window,
                    hyperparameters=hyperparameters,
                    retained=retained,
                    opening=opening,
                    tail=session.rebuilt_items(retained.coverage.tail),
                    native_tail=(
                        session.rebuilt_items(
                            retained.coverage.tail,
                            provider_state_start=window.provider_state_start,
                        )
                        if backend.preserves_compacted_reasoning
                        else None
                    ),
                    middle=session.rebuilt_items(middle),
                    previous_items=previous_items,
                    previous_context_tokens=previous_context_tokens,
                    has_covered_history=has_covered_history,
                    uncovered=session.rebuilt_items(
                        uncovered,
                        provider_state_start=window.provider_state_start
                        if window.layout != "leading"
                        else None,
                    ),
                    retained_request=self._retained_dispatched_request(
                        session.messages,
                        retained.active_request,
                        dispatched_before,
                    )
                    if dispatched_before
                    else None,
                    replay_covers_source=replay_covers_source,
                    check_retained=check_retained,
                    available=available,
                    capacity=capacity,
                    capacity_known=limit is not None,
                    native_support=native_support,
                    slice_oversized=slice_oversized,
                )
                yield attempt
            if (
                attempt is not None
                and attempt.has_covered_history
                and not attempt.uncovered
                and attempt.previous_items
                and not attempt.has_opaque_checkpoint
            ):
                # The smallest replay still needs its old summary regenerated from the transcript.
                yield replace(attempt, check_retained=True, rebuild_checkpoint=True)

        return project()

    @staticmethod
    def _retained_dispatched_request(
        history: Sequence[ConversationItem],
        request: range,
        dispatched_before: int,
    ) -> str | None:
        """Quote a complete retained request only after every part has been dispatched."""
        if request.stop > dispatched_before:
            return None
        separator = "\n\n"
        remaining = _RETAINED_REQUEST_BYTES + len(separator)
        parts = []
        for index in request:
            content = cast(Message, history[index]).content
            remaining -= len(separator) + len(content)
            if remaining < 0:
                return None
            parts.append(content)
        text = separator.join(parts)
        return text if text.strip() and len(text.encode()) <= _RETAINED_REQUEST_BYTES else None

    def _summarize(self, attempt: _Attempt, *, allow_replay: bool) -> CompactionResult | None:
        """Summarize the middle and retain an eligible prior compacted range."""
        if attempt.rebuild_checkpoint:
            return self._portable(attempt)
        if not attempt.uncovered:
            return CompactionResult(items=attempt.previous_items)
        measured = self._measured_summary_headroom(attempt)
        replay = self._replay(attempt) if allow_replay else None
        if measured is not None and measured < 0 and replay is None:
            return self._split_portable(attempt)
        summary = self._summary_input(
            attempt,
            measured=measured is not None,
            replaying=replay is not None,
        )
        if summary is None:
            return self._portable(attempt)
        middle, native = summary
        hydrated = self._session_manager.hydrate_context(middle)
        if replay is not None:
            try:
                items = self._session_manager.hydrate_context(replay.items)
            except ValueError:
                replay = None
            else:
                replay = self._prepare_replay(attempt, replay, items)
        try:
            result = attempt.backend.compact(
                hydrated,
                model=attempt.window.model,
                capacity=attempt.capacity,
                native=native,
                prefix=attempt.has_prefix,
                replay=replay,
                hyperparameters=attempt.hyperparameters,
                validate_target=attempt.validate_target,
                checkpoint_items=len(attempt.previous_items),
                retained_request=attempt.retained_request,
            )
        except BackendCompactionInputLimitError:
            return self._split_portable(attempt)
        if result is None and attempt.previous_items:
            return self._portable(attempt)
        return result

    async def _summarize_async(
        self,
        attempt: _Attempt,
        *,
        allow_replay: bool,
    ) -> CompactionResult | None:
        """Summarize the captured middle via async hydration and provider APIs."""
        if attempt.rebuild_checkpoint:
            return await self._portable_async(attempt)
        if not attempt.uncovered:
            return CompactionResult(items=attempt.previous_items)
        measured = self._measured_summary_headroom(attempt)
        replay = self._replay(attempt) if allow_replay else None
        if measured is not None and measured < 0 and replay is None:
            return await self._split_portable_async(attempt)
        summary = self._summary_input(
            attempt,
            measured=measured is not None,
            replaying=replay is not None,
        )
        if summary is None:
            return await self._portable_async(attempt)
        middle, native = summary
        hydrated = await self._session_manager.hydrate_context_async(middle)
        if replay is not None:
            try:
                items = await self._session_manager.hydrate_context_async(replay.items)
            except ValueError:
                replay = None
            else:
                replay = self._prepare_replay(attempt, replay, items)
        try:
            result = await attempt.backend.compact_async(
                hydrated,
                model=attempt.window.model,
                capacity=attempt.capacity,
                native=native,
                prefix=attempt.has_prefix,
                replay=replay,
                hyperparameters=attempt.hyperparameters,
                validate_target=attempt.validate_target,
                checkpoint_items=len(attempt.previous_items),
                retained_request=attempt.retained_request,
            )
        except BackendCompactionInputLimitError:
            return await self._split_portable_async(attempt)
        if result is None and attempt.previous_items:
            return await self._portable_async(attempt)
        return result

    def _replay(self, attempt: _Attempt) -> CompactionPrompt | None:
        """Select the history to summarize and trim its optional tail before hydration."""
        if (
            self.mode == "prepend"
            or not attempt.capacity_known
            or attempt.native_support is True
            or not attempt.replay_covers_source
            or attempt.has_opaque_checkpoint
            or self._context.backend is not attempt.backend
        ):
            return None
        coverage = attempt.retained.coverage
        replay = self._context.compaction_prompt(
            attempt.window,
            coverage.cut,
            input_budget=attempt.available,
            replay_end=attempt.retained.replay_end,
        )
        if replay is None:
            return None
        history = self._session_manager.session.messages
        retained = (*coverage.opening, *coverage.tail[: bisect_left(coverage.tail, coverage.cut)])
        protected = {
            id(item)
            for index in retained
            if isinstance(item := history[index], Message) and item.context
        }
        if protected and any(id(item) in protected for item in replay.items):
            # Trimming the optional tail cannot remove an attachment inside the summary prefix.
            return None
        if replay.retained_tail:
            start = len(replay.items) - replay.retained_tail
            end = retained_replay_end(replay.items, start)
            if end < len(replay.items):
                return replace(
                    replay,
                    items=replay.items[:end],
                    retained_tail=end - start,
                    input_token_estimate_is_upper_bound=True,
                )
        return replay

    def _prepare_replay(
        self,
        attempt: _Attempt,
        replay: CompactionPrompt,
        items: list[ModelContextItem],
    ) -> CompactionPrompt | None:
        """Check replay compatibility and keep binary payloads out of portable summaries."""

        def still_eligible() -> bool:
            """Check the active prefix before counting and again before inference."""
            return self._replay(attempt) == replay

        if not still_eligible() or any(
            isinstance(item, Reasoning)
            and item.encrypted_content is not None
            or isinstance(item, Message)
            and any(isinstance(reference.content, bytes) for reference in item.context)
            for item in items
        ):
            return None
        return replace(
            replay,
            items=attempt.backend.prepare_context(items),
            still_eligible=still_eligible,
        )

    def _summary_input(
        self,
        attempt: _Attempt,
        *,
        measured: bool,
        replaying: bool,
    ) -> tuple[list[ModelContextItem], bool] | None:
        """Select summary input and whether the native request has room to be tried."""
        if not attempt.capacity_known and not measured:
            return None
        middle = [*attempt.previous_items, *attempt.uncovered]
        native = attempt.native_support is not False and not measured
        if native and self._native_summary_tokens(attempt, middle) > attempt.capacity:
            if not replaying:
                return None
            native = False
        return middle, native

    @staticmethod
    def _native_summary_tokens(attempt: _Attempt, history: list[ModelContextItem]) -> int:
        """Use measured prior context for opaque checkpoint input."""
        if attempt.has_opaque_checkpoint:
            prior = attempt.previous_context_tokens or attempt.capacity
            return prior + estimate_context(attempt.uncovered)
        return estimate_context(history)

    @staticmethod
    def _split_plans(attempt: _Attempt) -> tuple[_PortablePlan | None, _PortablePlan]:
        """Split the rejected input beside its textual checkpoint or as standalone history."""
        incremental = (
            _PortablePlan(attempt.uncovered, attempt.previous_items, split_full=True)
            if attempt.previous_items and not attempt.has_opaque_checkpoint
            else None
        )
        history = attempt.portable_history
        fallback = _PortablePlan(
            history,
            split_full=attempt.summary_source == tuple(history),
        )
        return incremental, fallback

    def _split_portable(self, attempt: _Attempt) -> CompactionResult | None:
        """Try the partitioned checkpoint update before splitting standalone history."""
        incremental, fallback = self._split_plans(attempt)
        if incremental is not None:
            with suppress(CompactionLimitError, BackendCompactionInputLimitError):
                if (result := self._portable(attempt, incremental)) is not None:
                    return result
        return self._portable(attempt, fallback)

    async def _split_portable_async(self, attempt: _Attempt) -> CompactionResult | None:
        """Try a partitioned checkpoint update using asynchronous provider operations."""
        incremental, fallback = self._split_plans(attempt)
        if incremental is not None:
            with suppress(CompactionLimitError, BackendCompactionInputLimitError):
                if (result := await self._portable_async(attempt, incremental)) is not None:
                    return result
        return await self._portable_async(attempt, fallback)

    def _portable(
        self,
        attempt: _Attempt,
        plan: _PortablePlan | None = None,
    ) -> CompactionResult | None:
        """Build bounded portable summaries using the selected history and initial checkpoint."""
        plan = plan or _PortablePlan(attempt.portable_history)
        result = CompactionResult(items=())
        summary = list(plan.checkpoint)
        budget = attempt.backend.portable_compaction_budget(attempt.capacity)
        reduced = False
        for batch in self._portable_batches(attempt, plan, summary, budget):
            model_input = self._session_manager.hydrate_context([*summary, *batch.items])
            try:
                if batch.rejected:
                    raise BackendCompactionInputLimitError(
                        "A historical tool round or message exceeds the summary limit.",
                    )
                result = attempt.backend.compact(
                    model_input,
                    model=attempt.window.model,
                    capacity=attempt.capacity,
                    native=False,
                    hyperparameters=self._portable_controls(attempt, plan, batch, budget),
                    validate_target=attempt.validate_target,
                    checkpoint_items=len(summary),
                    retained_request=attempt.retained_request,
                )
            except BackendCompactionInputLimitError as error:
                reduction = self._portable_retry(
                    attempt,
                    batch,
                    model_input,
                    summary,
                    budget,
                    error,
                    allow_reduction=plan.output_limit is None and not reduced,
                )
                if reduction is not None:
                    reduced = True
                    smaller = None
                    with suppress(BackendCompactionInputLimitError):
                        smaller = self._portable(attempt, reduction)
                    if not self._retry_after_reduction(batch, summary, smaller):
                        raise
                continue
            if result is None:
                return None
            summary[:] = result.items
            reduced = False
        return result

    @staticmethod
    def _retry_after_reduction(
        batch: PortableBatch,
        summary: list[CompactionItem],
        smaller: CompactionResult | None,
    ) -> bool:
        """Retry untouched evidence after a smaller, nonempty checkpoint is produced."""
        if ContextCompaction._text_checkpoint(smaller) and estimate_context(
            smaller.items,
        ) < estimate_context(summary):
            summary[:] = smaller.items
            batch.retry()
            return True
        return batch.split()

    def _portable_retry(
        self,
        attempt: _Attempt,
        batch: PortableBatch,
        model_input: list[ModelContextItem],
        summary: list[CompactionItem],
        budget: int,
        error: BackendCompactionInputLimitError,
        *,
        allow_reduction: bool,
    ) -> _PortablePlan | None:
        """Split the pending evidence or plan one bounded reduction of its checkpoint."""
        history = (
            [item for item in summary if isinstance(item, Message)]
            if allow_reduction and batch.is_slice
            else []
        )
        # An opaque checkpoint must be rebuilt from canonical history, not summarized as text.
        can_reduce = bool(history) and len(history) == len(summary)
        # Shorten a large checkpoint before halving the slice. For smaller checkpoints,
        # try reducing the checkpoint only after the remaining evidence cannot be split.
        if not (can_reduce and estimate_context(summary) > self._slice_output_limit(budget)):
            if self._split_batch(attempt, batch, model_input[len(summary) :], budget):
                return None
            if not can_reduce:
                raise error
        # Leave more room beside a reduced checkpoint than beside a regular rolling summary.
        return _PortablePlan(history, output_limit=max(1, budget // 4))

    async def _portable_async(
        self,
        attempt: _Attempt,
        plan: _PortablePlan | None = None,
    ) -> CompactionResult | None:
        """Build bounded portable summaries with asynchronous I/O."""
        plan = plan or _PortablePlan(attempt.portable_history)
        result = CompactionResult(items=())
        summary = list(plan.checkpoint)
        budget = attempt.backend.portable_compaction_budget(attempt.capacity)
        reduced = False
        for batch in self._portable_batches(attempt, plan, summary, budget):
            model_input = await self._session_manager.hydrate_context_async(
                [*summary, *batch.items],
            )
            try:
                if batch.rejected:
                    raise BackendCompactionInputLimitError(
                        "A historical tool round or message exceeds the summary limit.",
                    )
                result = await attempt.backend.compact_async(
                    model_input,
                    model=attempt.window.model,
                    capacity=attempt.capacity,
                    native=False,
                    hyperparameters=self._portable_controls(attempt, plan, batch, budget),
                    validate_target=attempt.validate_target,
                    checkpoint_items=len(summary),
                    retained_request=attempt.retained_request,
                )
            except BackendCompactionInputLimitError as error:
                reduction = self._portable_retry(
                    attempt,
                    batch,
                    model_input,
                    summary,
                    budget,
                    error,
                    allow_reduction=plan.output_limit is None and not reduced,
                )
                if reduction is not None:
                    reduced = True
                    smaller = None
                    with suppress(BackendCompactionInputLimitError):
                        smaller = await self._portable_async(attempt, reduction)
                    if not self._retry_after_reduction(batch, summary, smaller):
                        raise
                continue
            if result is None:
                return None
            summary[:] = result.items
            reduced = False
        return result

    @staticmethod
    def _portable_batches(
        attempt: _Attempt,
        plan: _PortablePlan,
        summary: Sequence[CompactionItem],
        budget: int,
    ) -> Iterable[PortableBatch]:
        """Fill portable inputs beside the rolling summary and skip a rejected full request."""
        return portable_batches(
            plan.history,
            budget,
            summary_tokens=lambda: estimate_context(summary),
            split_full=plan.split_full,
            slice_oversized=attempt.slice_oversized,
        )

    @staticmethod
    def _text_checkpoint(result: CompactionResult | None) -> TypeGuard[CompactionResult]:
        """Check whether a nonempty checkpoint can be summarized as portable text."""
        return (
            result is not None
            and bool(result.items)
            and all(isinstance(item, Message) for item in result.items)
        )

    @staticmethod
    def _checkpoint_refit_plan(
        attempt: _Attempt,
        result: CompactionResult,
        baseline: _FitEstimate | None,
    ) -> _PortablePlan | None:
        """Budget the final checkpoint beside the smallest measured retained request."""
        if baseline is None or (available := attempt.available - baseline.total_tokens) <= 0:
            return None
        return _PortablePlan(
            [item for item in result.items if isinstance(item, Message)],
            output_limit=available,
        )

    @staticmethod
    def _portable_controls(
        attempt: _Attempt,
        plan: _PortablePlan,
        batch: PortableBatch,
        budget: int,
    ) -> GenerationHyperparameters:
        """Keep a slice summary small enough to leave room for subsequent evidence."""
        if plan.output_limit is not None:
            return attempt.hyperparameters.limit_output(plan.output_limit)
        if batch.is_slice:
            return attempt.hyperparameters.limit_output(
                ContextCompaction._slice_output_limit(budget),
            )
        return attempt.hyperparameters

    @staticmethod
    def _slice_output_limit(budget: int) -> int:
        """Use at most half the transcript budget for the summary, leaving room for the next slice."""
        return max(1, budget // 2)

    @staticmethod
    def _split_batch(
        attempt: _Attempt,
        batch: PortableBatch,
        history: list[ModelContextItem],
        budget: int,
    ) -> bool:
        """Retry at a history boundary before slicing policy-projected evidence."""
        return batch.split() or (
            attempt.slice_oversized
            and not batch.is_slice
            and batch.slice(attempt.backend.compaction_evidence(history), budget)
        )

    def _estimate(self, attempt: _Attempt, result: CompactionResult) -> _FitEstimate | None:
        """Measure the entire rebuilt generation context."""
        if not attempt.backend.can_replay_checkpoint(
            result.items,
            attempt.window.model,
            prefix=attempt.has_prefix,
        ):
            return None
        reasoning = self._context.reasoning_configuration(attempt.window)
        hydrated = self._session_manager.hydrate_context(
            self._rebuilt_items(attempt, result, reasoning[1]),
        )
        attempt.validate_target()
        context = attempt.backend.prepare_context(hydrated)
        with attempt.backend.request_validation(attempt.validate_target):
            tokens = attempt.backend.count_generation(
                context,
                instructions=attempt.window.leading_instructions(rebuilt=True),
                tools=attempt.window.tools,
                model=attempt.window.model,
                hyperparameters=GenerationHyperparameters(reasoning_effort=reasoning[0]),
            )
        scope = attempt.backend.token_count_scope(attempt.window.model)
        tokens = self._replay_tokens(attempt, context, tokens)
        if tokens is None:
            return None
        guidance = self._context.rebuild_guidance_tokens(attempt.window)
        return _FitEstimate(tokens, reasoning, guidance, scope)

    async def _estimate_async(
        self,
        attempt: _Attempt,
        result: CompactionResult,
    ) -> _FitEstimate | None:
        """Measure replay, revalidate the candidate, then budget live guidance."""
        if not attempt.backend.can_replay_checkpoint(
            result.items,
            attempt.window.model,
            prefix=attempt.has_prefix,
        ):
            return None
        reasoning = self._context.reasoning_configuration(attempt.window)
        hydrated = await self._session_manager.hydrate_context_async(
            self._rebuilt_items(attempt, result, reasoning[1]),
        )
        attempt.validate_target()
        context = attempt.backend.prepare_context(hydrated)
        with attempt.backend.request_validation(attempt.validate_target):
            tokens = await attempt.backend.count_generation_async(
                context,
                instructions=attempt.window.leading_instructions(rebuilt=True),
                tools=attempt.window.tools,
                model=attempt.window.model,
                hyperparameters=GenerationHyperparameters(reasoning_effort=reasoning[0]),
            )
        scope = attempt.backend.token_count_scope(attempt.window.model)
        tokens = self._replay_tokens(attempt, context, tokens)
        if tokens is None:
            return None
        if (
            not await self._context.check_rebuild_async(attempt.window)
            or self._context.backend is not attempt.backend
            or self._context.reasoning_configuration(attempt.window) != reasoning
        ):
            raise ModelWindowConflictError("The captured model window changed during compaction.")
        guidance = self._context.rebuild_guidance_tokens(attempt.window)
        return _FitEstimate(tokens, reasoning, guidance, scope)

    @staticmethod
    def _replay_tokens(
        attempt: _Attempt,
        items: list[ModelContextItem],
        count: int | None,
    ) -> int | None:
        """Use a local fallback only when all replayed context can be projected."""
        if count is not None or any(isinstance(item, CompactionContextItem) for item in items):
            return count
        return attempt.backend.estimate_generation(
            items,
            instructions=attempt.window.leading_instructions(rebuilt=True),
            tools=attempt.window.tools,
            model=attempt.window.model,
        )

    def _validate_fit(self, attempt: _Attempt, fit: _FitEstimate) -> None:
        """Recheck the current target, renderer, capacity, and prompt controls before publishing."""
        attempt.validate_target()
        window = attempt.window
        if (
            self.generation_output_budget(fit.total_tokens, window) is None
            or attempt.backend.token_count_scope(window.model) != fit.scope
            or self._context.reasoning_configuration(window) != fit.reasoning
            or self._context.rebuild_guidance_tokens(window) != fit.guidance
        ):
            raise ModelWindowConflictError(
                "The captured generation budget changed during compaction.",
            )

    def _rebuilt_items(
        self,
        attempt: _Attempt,
        result: CompactionResult,
        update: ReasoningConfiguration | None,
    ) -> list[ModelContextItem]:
        """Build the complete context order used to establish generation headroom."""
        window = attempt.window
        baseline = [window.baseline_item(rebuilt=True)] if window.layout != "leading" else []
        tail = (
            attempt.native_tail
            if attempt.native_tail is not None and self._native_result(result)
            else attempt.tail
        )
        reasoning = [update] if update is not None else []
        return [*baseline, *attempt.opening, *result.items, *reasoning, *tail]

    @staticmethod
    def _fits(attempt: _Attempt, fit: _FitEstimate | None) -> bool:
        """Accept only a measured or bounded request with room for generation."""
        return fit is not None and fit.total_tokens <= attempt.available

    @staticmethod
    def _native_result(result: CompactionResult) -> bool:
        """Check whether the candidate may require canonical portable fallback."""
        return any(isinstance(item, CompactionContextItem) for item in result.items)

    def _checkpoint(
        self,
        attempt: _Attempt,
        result: CompactionResult,
        prefix_tokens: int,
    ) -> Compaction:
        """Record captured coverage and a refreshed baseline in one window transition."""
        snapshot = attempt.window.baseline
        return Compaction(
            id=attempt.window.checkpoint_id,
            boundary=attempt.retained.end,
            created_at=utc_now(),
            model=attempt.window.model,
            context=result.items,
            empty_summary=bool(attempt.middle) and not result.items,
            coverage=attempt.retained.coverage.model_copy(
                update={
                    "preserve_reasoning": bool(
                        attempt.native_tail is not None and self._native_result(result),
                    ),
                },
            ),
            instructions=InstructionSnapshot(
                working_directory=str(snapshot.working_directory or self._working_directory),
                content=snapshot.content,
                digest=snapshot.digest,
                active_skills=snapshot.active_skills,
                references=tuple(
                    section.reference
                    for section in snapshot.sections
                    if section.reference is not None
                ),
            ),
            input_tokens_before=self._session_manager.tokens,
            input_tokens_after=prefix_tokens,
        )

    def _report_completion(self, checkpoint: Compaction, started_at: float) -> None:
        """Report the rebuilt context size and elapsed time after applying the checkpoint."""
        duration_seconds = perf_counter() - started_at
        telemetry_activity(
            "compaction.completed",
            component="compaction",
            input_tokens_before=checkpoint.input_tokens_before,
            input_tokens_after=checkpoint.input_tokens_after,
            duration_seconds=duration_seconds,
        )
        estimate = format_tokens(checkpoint.input_tokens_after)
        elapsed = format_duration(duration_seconds)
        self._interaction.info(
            f"Compacted session context to an estimated {estimate} tokens in {elapsed}.",
        )

    def _empty_result(self) -> bool:
        """Report an empty result without replacing the previous checkpoint."""
        telemetry_error(
            "compaction.failed",
            error_type="compaction.empty_result",
            component="compaction",
        )
        self._interaction.warning("The selected backend did not produce compacted context.")
        return False

    def _unsupported(self) -> bool:
        """Report a backend that provides neither native nor portable compaction."""
        telemetry_activity("compaction.unsupported", severity="warning", component="compaction")
        self._interaction.warning("The selected backend does not support context compaction.")
        return False

    def _unfit(self) -> bool:
        """Keep the current window when the rebuilt request cannot fit."""
        self._interaction.warning("The rebuilt request would exceed the available context limit.")
        return False

    def _stale(self) -> bool:
        """Keep the current window when the rebuild lost its captured state."""
        self._interaction.warning(
            "The session, model settings, or instruction sources changed during compaction.",
        )
        return False
