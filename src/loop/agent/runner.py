"""Run one agent through bounded model and tool turns."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Iterator
from contextlib import ExitStack, aclosing, closing, contextmanager, nullcontext
from datetime import datetime
from functools import partial
from time import perf_counter, sleep
from typing import Any, Never

from .. import constants
from ..backend import (
    Backend,
    BackendError,
    BackendModelNotFoundError,
    BackendOutputLimitError,
    BackendRepetitionError,
    BackendRequestFormatChangedError,
    BackendTimeoutError,
    GenerationHyperparameters,
    estimate_text_tokens,
)
from ..compaction import ContextCompaction
from ..control import RunControl, RunInterrupted, RunStopRequested
from ..errors import Problem, ProblemException, log_problem
from ..instructions import (
    SKILL_ACTION_DEFERRED,
    InstructionBudgetExceededError,
    InstructionsManager,
)
from ..interaction import Interaction, notify_activity, require_async_interaction
from ..model_selection import ModelSelection, ModelSelectionError
from ..models import (
    AgentRunStopReason,
    AnswerDelta,
    Message,
    ModelAssignment,
    ModelContextItem,
    Reasoning,
    ReasoningDelta,
    Response,
    ResponseCompleted,
    ResponseEvent,
    ResponseMetrics,
    RunMetrics,
    RunTiming,
    TokenTiming,
    ToolCall,
    ToolCallArgumentsDelta,
    ToolExecutionMetrics,
    ToolResult,
    Usage,
)
from ..permissions import PermissionManager
from ..session import SessionManager, SessionRecoveryState
from ..telemetry import (
    RunStage,
    current_run_timing,
    measure_run,
    measure_stage,
    telemetry_activity,
    telemetry_audit,
    telemetry_span,
    telemetry_trace_event,
)
from ..tooling import (
    FileObservations,
    ToolExecutionAdmissionRejected,
    ToolExecutionCancelled,
    ToolExecutionInterrupted,
    ToolExecutionNotStarted,
    ToolExecutionOutcomeUnknown,
    ToolRegistry,
    ToolRegistryView,
    bind_retained_searches,
    dispatch_tool_arguments,
    retained_search_references,
    serialize_tool_problem,
)
from ..tools import manage_skills, skill_activation_tools
from ..utils import (
    PathReference,
    has_running_event_loop,
    interaction_operation,
    interaction_run,
    run_in_worker_async,
    utc_now,
)
from .agent import Agent
from .models import (
    AgentRecoveryStatus,
    AgentRunRecoveryRequired,
    AgentRunResult,
    ToolCallCancelled,
    ToolCallInterrupted,
)
from .prefix import AgentContext, AgentRequest

_LOGGER = logging.getLogger(__name__)
_UNKNOWN_TOOL_WARNING = (
    "A previous tool may already have run; its outcome is unknown. "
    "A new action may repeat its effects. The old call will not be replayed."
)
_UNSTARTED_RETRY_WARNING = (
    "The retry could not start. The earlier tool outcome is still unknown; "
    "inspect it before requesting another action."
)


class _ResponseTiming:
    """Measure response events before checkpoints and presentation work."""

    _started_at: float
    _streaming: bool
    _first_output_at: float | None
    _last_output_at: float
    _first_chunk: dict[tuple[type, str], list[str]]
    _stream_text: dict[tuple[type, str], list[str]]
    _completed_at: float | None

    def __init__(self, streaming: bool) -> None:
        self._started_at = perf_counter()
        self._streaming = streaming
        self._first_output_at = None
        self._last_output_at = 0.0
        self._first_chunk = {}
        self._stream_text = {}
        self._completed_at = None

    def observe(self, event: ResponseEvent) -> None:
        """Time token-bearing events while keeping each streamed output channel separate."""
        if isinstance(event, ResponseCompleted):
            self._completed_at = perf_counter()
        elif (
            self._streaming
            and isinstance(event, (AnswerDelta, ReasoningDelta, ToolCallArgumentsDelta))
            and event.text
        ):
            received_at = perf_counter()
            if self._first_output_at is None:
                self._first_output_at = received_at
            self._last_output_at = received_at
            item_id = event.item_id if isinstance(event, ToolCallArgumentsDelta) else ""
            chunks = self._stream_text if received_at > self._first_output_at else self._first_chunk
            chunks.setdefault((type(event), item_id), []).append(event.text)

    def finish(self, response: Response) -> ResponseMetrics | None:
        """Return timing for a complete response."""
        if self._completed_at is None:
            return None
        stream_timing = None
        if self._first_output_at is not None:
            seconds = self._last_output_at - self._first_output_at
            if seconds >= 0.001 and (tokens := self._stream_tokens(response)):
                stream_timing = TokenTiming(tokens=tokens, seconds=seconds)
        return ResponseMetrics(
            duration_seconds=self._completed_at - self._started_at,
            time_to_first_chunk_seconds=(
                self._first_output_at - self._started_at
                if self._first_output_at is not None
                else None
            ),
            stream_timing=stream_timing,
        )

    def _stream_tokens(self, response: Response) -> int:
        """Use reported counts for matching output and estimate the remaining visible tokens."""
        total = response.usage.available_counts().get("output_tokens")
        reasoning = response.usage.reasoning_tokens
        answer_channel = (AnswerDelta, "")
        reasoning_channel = (ReasoningDelta, "")
        channels = self._first_chunk.keys() | self._stream_text.keys()
        reported = {}
        if total is not None and reasoning is not None and 0 <= reasoning <= total:
            if not response.tool_calls and channels <= {answer_channel, reasoning_channel}:
                reported[answer_channel] = (response.answer, total - reasoning)
            if reasoning_channel in channels:
                # Reasoning usage describes raw reasoning, which can differ from a visible summary.
                content = "".join(
                    item.content for item in response.items if isinstance(item, Reasoning)
                )
                reported[reasoning_channel] = (content, reasoning)
            else:
                total -= reasoning

        first_tokens = 0
        later_tokens = 0
        for channel in channels:
            first = "".join(self._first_chunk.get(channel, ()))
            later = "".join(self._stream_text.get(channel, ()))
            initial = estimate_text_tokens(first)
            if (reported_channel := reported.get(channel)) is None:
                later_tokens += estimate_text_tokens(later)
            else:
                complete, count = reported_channel
                initial = min(initial, count)
                if first + later == complete:
                    initial = initial if later else count
                    later_tokens += count - initial
                else:
                    later_tokens += min(estimate_text_tokens(later), count - initial)
            first_tokens += initial
        if total is not None:
            return min(later_tokens, max(0, total - first_tokens))
        return later_tokens


class AgentRunner:
    """Run a configured agent against one conversation session.

    Args:
        request_context (AgentContext): Owner of the next model request and its window.
        instructions_manager (InstructionsManager): Contextual instruction aggregation service.
        permission_manager (PermissionManager): Host policy authorizing tool effects.
        session_manager (SessionManager): Manager owning conversation history and persistence.
        model_selection (ModelSelection): Active model selection for the conversation.
        compaction (ContextCompaction): Context compactor run before model requests.
        interaction (Interaction): Service used to render responses and request recovery choices.
        working_directory (PathReference): Current instruction-directory reference.
        stream (bool): Whether backend response events should be streamed.
        debug (bool): Whether raw response events should be displayed.
        max_turns (int): Maximum completed model turns allowed in one run. Set to ``0`` to disable
            the turn limit (unlimited). Defaults to ``25``.
        prompt_on_recoverable_error (bool): Whether exhausted recoverable backend failures should
            be offered to the user for another attempt.
        run_control (RunControl | None): Optional conversation shutdown and scoped run interrupt
            signals. Active synchronous tools settle before cancellation is observed.
        async_blocking_runner (Callable[..., Awaitable[Any]] | None): Application-owned bounded
            worker for local synchronous preparation during async runs. Defaults to a shared
            bounded process worker.

    Raises:
        ValueError: If ``max_turns`` is negative.
    """

    _request_context: AgentContext
    _instructions_manager: InstructionsManager
    _permission_manager: PermissionManager
    _session_manager: SessionManager
    _model_selection: ModelSelection
    _compaction: ContextCompaction
    _interaction: Interaction
    _working_directory: PathReference
    _stream: bool
    _debug: bool
    _max_turns: int
    _prompt_on_recoverable_error: bool
    _file_observations: FileObservations | None
    _run_control: RunControl | None
    _interrupted_tools: list[ToolExecutionMetrics] | None
    _async_blocking_runner: Callable[..., Awaitable[Any]] | None
    _response_target: tuple[Backend, str, int | None] | None

    def __init__(
        self,
        request_context: AgentContext,
        instructions_manager: InstructionsManager,
        permission_manager: PermissionManager,
        session_manager: SessionManager,
        model_selection: ModelSelection,
        compaction: ContextCompaction,
        interaction: Interaction,
        working_directory: PathReference,
        *,
        stream: bool = False,
        debug: bool = False,
        max_turns: int = constants.DEFAULT_AGENT_MAX_TURNS,
        prompt_on_recoverable_error: bool = True,
        run_control: RunControl | None = None,
        async_blocking_runner: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        if max_turns < 0:
            raise ValueError("Agent max turns must be non-negative.")
        self._instructions_manager = instructions_manager
        self._permission_manager = permission_manager
        self._session_manager = session_manager
        self._model_selection = model_selection
        self._compaction = compaction
        self._interaction = interaction
        self._working_directory = working_directory
        self._stream = stream
        self._debug = debug
        self._max_turns = max_turns
        self._prompt_on_recoverable_error = prompt_on_recoverable_error
        self._run_control = run_control
        self._interrupted_tools = None
        self._file_observations = None
        self._response_target = None
        self._async_blocking_runner = async_blocking_runner
        self._request_context = request_context
        self._request_context.apply_window(session_manager.session.window)

    @property
    def request_context(self) -> AgentContext:
        """Return the request-window policy for application composition."""
        return self._request_context

    @property
    def agent(self) -> Agent:
        """Return the agent executed by this runner.

        Returns:
            Agent: Configured agent.
        """
        return self._request_context.agent

    @agent.setter
    def agent(self, agent: Agent) -> None:
        """Replace the agent definition used for subsequent model requests.

        Args:
            agent (Agent): Fully configured replacement agent.
        """
        self._request_context.replace_agent(agent)

    @property
    def backend(self) -> Backend:
        """Return the backend used to produce model responses.

        Returns:
            Backend: Configured backend.
        """
        return self._request_context.backend

    @backend.setter
    def backend(self, backend: Backend) -> None:
        """Replace the backend used for subsequent model requests.

        Args:
            backend (Backend): Fully configured replacement backend.
        """
        self._request_context.replace_backend(backend)

    @property
    def instructions_manager(self) -> InstructionsManager:
        """Return the contextual instruction service used by this runtime.

        Returns:
            InstructionsManager: Active contextual instruction manager.
        """
        return self._instructions_manager

    @property
    def permission_manager(self) -> PermissionManager:
        """Return the host policy used to authorize tool effects.

        Returns:
            PermissionManager: Active permission manager.
        """
        return self._permission_manager

    @property
    def session_manager(self) -> SessionManager:
        """Return the conversation state owner used by this runtime.

        Returns:
            SessionManager: Active session manager.
        """
        return self._session_manager

    @property
    def model_selection(self) -> ModelSelection:
        """Return the model selection used by this runtime.

        Returns:
            ModelSelection: Active model selection.
        """
        return self._model_selection

    @property
    def compaction(self) -> ContextCompaction:
        """Return the context compaction service used by this runtime.

        Returns:
            ContextCompaction: Active context compaction service.
        """
        return self._compaction

    @property
    def interaction(self) -> Interaction:
        """Return the interaction service used by this runtime.

        Returns:
            Interaction: Active user interaction service.
        """
        return self._interaction

    @property
    def debug(self) -> bool:
        """Return whether raw response event output is enabled.

        Returns:
            bool: Whether debug output is enabled.
        """
        return self._debug

    @debug.setter
    def debug(self, debug: bool) -> None:
        """Enable or disable raw response event output.

        Args:
            debug (bool): Whether to enable debug output.
        """
        self._debug = debug

    @property
    def stream(self) -> bool:
        """Return whether responses are requested incrementally.

        Returns:
            bool: Whether response streaming is enabled.
        """
        return self._stream

    @stream.setter
    def stream(self, stream: bool) -> None:
        """Enable or disable streaming for subsequent backend requests.

        Args:
            stream (bool): Whether subsequent responses should stream.
        """
        self._stream = stream

    @property
    def max_turns(self) -> int:
        """Return the model-turn limit for one run.

        Returns:
            int: Maximum number of completed model turns. 0 means unlimited.
        """
        return self._max_turns

    @max_turns.setter
    def max_turns(self, max_turns: int) -> None:
        """Set the completed-turn limit for subsequent agent runs.

        Args:
            max_turns (int): Maximum completed turns, or zero for unlimited turns.

        Raises:
            ValueError: If the limit is negative.
        """
        if max_turns < 0:
            raise ValueError("Agent max turns must be non-negative.")
        self._max_turns = max_turns

    @property
    def prompt_on_recoverable_error(self) -> bool:
        """Return whether recoverable failures prompt for another attempt.

        Returns:
            bool: Whether exhausted recoverable failures prompt the user.
        """
        return self._prompt_on_recoverable_error

    @prompt_on_recoverable_error.setter
    def prompt_on_recoverable_error(self, enabled: bool) -> None:
        """Set recovery prompting for subsequent agent runs.

        Args:
            enabled (bool): Whether exhausted recoverable failures prompt the user.
        """
        self._prompt_on_recoverable_error = enabled

    def run(self, *, admitted_at: float | None = None) -> AgentRunResult:
        """Run model and tool turns until completion, cancellation, or the safety limit.

        Args:
            admitted_at (float | None): Monotonic time when the caller began preparing accepted
                conversation input. Omit to start timing at agent execution.

        Returns:
            AgentRunResult: Final response, turn count, metrics, and termination reason. Pause,
                cold stop, or a declined recoverable failure leaves the run open for recovery.

        Raises:
            KeyboardInterrupt: If the configured control requests a stop.
            RuntimeError: If called from an active event loop or the configured control already
                owns another run.
            SessionExecutionConflictError: If another owner is executing this logical session.
        """
        self._require_sync_context("run", "run_async")
        session_id = self._session_manager.session.id
        with (
            measure_run(admitted_at=admitted_at),
            self._session_manager.execution(),
            telemetry_span(),
        ):
            run = self._session_manager.begin_run()
            with interaction_run(session_id, run.run_id):
                telemetry_activity("agent.run.started", component="agent_runner")
                result = self._run_from_boundary(started_at=run.started_at)
                telemetry_activity(
                    "agent.run.completed",
                    component="agent_runner",
                    stop_reason=result.stop_reason,
                    turns=result.turns,
                )
                return result

    async def run_async(self, *, admitted_at: float | None = None) -> AgentRunResult:
        """Run model and tool turns through native asynchronous operations.

        Args:
            admitted_at (float | None): Monotonic time when the caller began preparing accepted
                conversation input. Omit to start timing at agent execution.

        Returns:
            AgentRunResult: Final response, turn count, metrics, and termination reason. A pause
                parks this owner; cold stop or a declined recoverable failure leaves the run open
                for later recovery.

        Raises:
            KeyboardInterrupt: If the configured control requests a stop.
            RuntimeError: If the configured control already owns another run.
            SessionExecutionConflictError: If another owner is executing this logical session.
            asyncio.CancelledError: If the owning async task is cancelled.
        """
        session_id = self._session_manager.session.id
        with (
            measure_run(admitted_at=admitted_at),
            self._session_manager.execution(),
            telemetry_span(),
        ):
            run = await self._session_manager.begin_run_async()
            with interaction_run(session_id, run.run_id):
                telemetry_activity("agent.run.started", component="agent_runner")
                result = await self._run_from_boundary_async(started_at=run.started_at)
                telemetry_activity(
                    "agent.run.completed",
                    component="agent_runner",
                    stop_reason=result.stop_reason,
                    turns=result.turns,
                )
                return result

    def recover_session(
        self,
        *,
        confirmed: bool = False,
        admitted_at: float | None = None,
    ) -> AgentRecoveryStatus:
        """Execute an approved recovery plan for the active session.

        Args:
            confirmed (bool): Skip the run-level prompt after a recovery command or new message.
                Unknown tool outcomes require confirmation outside YOLO. In YOLO, a newer user
                message can continue without replaying them. Defaults to ``False``.
            admitted_at (float | None): Earlier monotonic admission instant when a new message
                already began preparation. Omit to measure from recovery entry.

        Returns:
            AgentRecoveryStatus: Recovered run result and whether unresolved recovery remains.

        Raises:
            KeyboardInterrupt: If the configured control requests a stop.
            RuntimeError: If called from an active event loop or the configured control already
                owns another run.
            SessionExecutionConflictError: If another owner is executing this logical session.
        """
        self._require_sync_context("recover_session", "recover_session_async")
        with (
            measure_run(admitted_at=admitted_at),
            interaction_run(
                self._session_manager.session.id,
                self._session_manager.session.active_run_id,
            ),
        ):
            self._checkpoint()
            state = self._session_manager.recovery_state
            if state is None:
                return AgentRecoveryStatus(pending=False)
            if (
                self._permission_manager.yolo is True
                and not (confirmed and state.superseded)
                and any(pending.status == "outcome_unknown" for pending in state.pending_calls)
            ):
                self._permission_manager.confirmation_decision(certain=False)
                self._interaction.warning(
                    "Recovery requires an explicit decision: a tool may already have run. "
                    "Inspect the outcome before requesting a new action.",
                )
                return AgentRecoveryStatus(pending=True)
            if (
                not confirmed
                and self._confirm(
                    "This session stopped during an agent run. Recover and continue it?",
                    default=False,
                )
                is not True
            ):
                return AgentRecoveryStatus(pending=True)
            with self._session_manager.execution(), telemetry_span():
                if self._session_manager.retry_pending:
                    self._session_manager.begin_run_retry()
                if self._session_manager.session.active_run_id is None:
                    self._session_manager.begin_run()
                result = self._recover(state)
                return AgentRecoveryStatus(
                    pending=result.stop_reason is not AgentRunStopReason.COMPLETED,
                    result=result,
                )

    async def recover_session_async(
        self,
        *,
        confirmed: bool = False,
        admitted_at: float | None = None,
    ) -> AgentRecoveryStatus:
        """Execute an approved recovery plan using asynchronous interaction and tools.

        Args:
            confirmed (bool): Whether a recovery command or new message already approved the
                run-level recovery prompt. Unknown tool outcomes still require their own
                confirmation outside YOLO. In YOLO, a newer user message can continue without
                replaying them. Defaults to ``False``.
            admitted_at (float | None): Earlier monotonic admission instant when a new message
                already began preparation. Omit to measure from recovery entry.

        Returns:
            AgentRecoveryStatus: Recovered run result and whether unresolved recovery remains.

        Raises:
            KeyboardInterrupt: If the configured control requests a stop.
            RunInterrupted: If the configured control interrupts recovery.
            SessionExecutionConflictError: If another owner is executing this logical session.
            asyncio.CancelledError: If the recovery task is cancelled.
        """
        with (
            measure_run(admitted_at=admitted_at),
            interaction_run(
                self._session_manager.session.id,
                self._session_manager.session.active_run_id,
            ),
        ):
            await self._checkpoint_async()
            state = self._session_manager.recovery_state
            if state is None:
                return AgentRecoveryStatus(pending=False)
            if (
                self._permission_manager.yolo is True
                and not (confirmed and state.superseded)
                and any(pending.status == "outcome_unknown" for pending in state.pending_calls)
            ):
                self._permission_manager.confirmation_decision(certain=False)
                self._interaction.warning(
                    "Recovery requires an explicit decision: a tool may already have run. "
                    "Inspect the outcome before requesting a new action.",
                )
                return AgentRecoveryStatus(pending=True)
            if (
                not confirmed
                and await self._confirm_async(
                    "This session stopped during an agent run. Recover and continue it?",
                    default=False,
                )
                is not True
            ):
                return AgentRecoveryStatus(pending=True)
            with self._session_manager.execution(), telemetry_span():
                if self._session_manager.retry_pending:
                    await self._session_manager.begin_run_retry_async()
                if self._session_manager.session.active_run_id is None:
                    await self._session_manager.begin_run_async()
                result = await self._recover_async(state)
                return AgentRecoveryStatus(
                    pending=result.stop_reason is not AgentRunStopReason.COMPLETED,
                    result=result,
                )

    def _recover(self, state: SessionRecoveryState) -> AgentRunResult:
        """Continue one approved recovery plan from its durable execution boundary."""
        if state.action == "finalize_run":
            return self._record_run_result(
                final_response=None,
                turns=0,
                stop_reason=AgentRunStopReason.COMPLETED,
                started_at=utc_now(),
                tools=self._session_manager.session.active_run_tool_metrics(),
            )

        return self._run_from_boundary(recovery=state)

    async def _recover_async(self, state: SessionRecoveryState) -> AgentRunResult:
        """Continue one approved recovery plan through asynchronous operations."""
        if state.action == "finalize_run":
            return await self._record_run_result_async(
                final_response=None,
                turns=0,
                stop_reason=AgentRunStopReason.COMPLETED,
                started_at=utc_now(),
                tools=self._session_manager.session.active_run_tool_metrics(),
            )

        return await self._run_from_boundary_async(recovery=state)

    def _recover_tools(
        self,
        state: SessionRecoveryState,
        tools: list[ToolExecutionMetrics],
    ) -> None:
        """Resolve approved recovery calls while preserving each settled tool's statistics."""
        self._file_observations = FileObservations.for_recovery(
            self._session_manager.model_context,
            self._instructions_manager.virtual_paths,
            (
                pending.call
                for pending in state.pending_calls
                if pending.status != "result_available"
            ),
            prepare_context=self.backend.prepare_context,
        )
        warned_unknown = False
        for pending in state.pending_calls:
            self._checkpoint()
            if pending.status == "result_available":
                continue
            if state.superseded and pending.status == "not_started":
                self._persist_interrupted_tool_result(pending.call, not_started=True)
                continue
            retry = True
            retry_generation = None
            if pending.status == "outcome_unknown":
                retry_generation = self._permission_manager.recovery_retry_generation()
                if retry_generation is None:
                    if not state.superseded:
                        self._permission_manager.confirmation_decision(certain=False)
                        raise AgentRunRecoveryRequired
                    if not warned_unknown:
                        self._interaction.warning(_UNKNOWN_TOOL_WARNING)
                        warned_unknown = True
                    retry = False
                else:
                    with interaction_operation(pending.call.call_id):
                        retry = self._confirm(
                            f"Tool '{pending.call.name}' may already have run. Retry it?",
                            default=False,
                        )
                    if not self._permission_manager.recovery_retry_current(retry_generation):
                        raise AgentRunRecoveryRequired
                    if retry is not True and retry is not False:
                        raise AgentRunRecoveryRequired
            if not retry:
                self._persist_interrupted_tool_result(pending.call)
                continue
            tools.extend(
                self._execute_tool_calls(
                    (pending.call,),
                    present=pending.status == "not_started",
                    retry_generation=retry_generation,
                ),
            )

    async def _recover_tools_async(
        self,
        state: SessionRecoveryState,
        tools: list[ToolExecutionMetrics],
    ) -> None:
        """Resolve approved recovery calls without retrying unknown outcomes silently."""
        pending_calls = tuple(
            pending.call for pending in state.pending_calls if pending.status != "result_available"
        )
        self._file_observations = await self._run_blocking_async(
            FileObservations.for_recovery,
            await self._session_manager.model_context_async(),
            self._instructions_manager.virtual_paths,
            pending_calls,
            prepare_context=self.backend.prepare_context,
        )
        warned_unknown = False
        for pending in state.pending_calls:
            await self._checkpoint_async()
            if pending.status == "result_available":
                continue
            if state.superseded and pending.status == "not_started":
                await self._persist_interrupted_tool_result_async(pending.call, not_started=True)
                continue
            retry = True
            retry_generation = None
            if pending.status == "outcome_unknown":
                retry_generation = self._permission_manager.recovery_retry_generation()
                if retry_generation is None:
                    if not state.superseded:
                        self._permission_manager.confirmation_decision(certain=False)
                        raise AgentRunRecoveryRequired
                    if not warned_unknown:
                        self._interaction.warning(_UNKNOWN_TOOL_WARNING)
                        warned_unknown = True
                    retry = False
                else:
                    with interaction_operation(pending.call.call_id):
                        retry = await self._confirm_async(
                            f"Tool '{pending.call.name}' may already have run. Retry it?",
                            default=False,
                        )
                    if not self._permission_manager.recovery_retry_current(retry_generation):
                        raise AgentRunRecoveryRequired
                    if retry is not True and retry is not False:
                        raise AgentRunRecoveryRequired
            if not retry:
                await self._persist_interrupted_tool_result_async(pending.call)
                continue
            tools.extend(
                await self._execute_tool_calls_async(
                    (pending.call,),
                    present=pending.status == "not_started",
                    retry_generation=retry_generation,
                ),
            )

    def _run_from_boundary(
        self,
        *,
        recovery: SessionRecoveryState | None = None,
        started_at: datetime | None = None,
    ) -> AgentRunResult:
        """Run model turns from a fresh or recovered durable boundary."""
        total_turns = 0
        turns_since_confirmation = 0
        response = None
        tools = self._session_manager.session.active_run_tool_metrics()
        started_at = started_at or utc_now()
        with self._run_control.execution() if self._run_control is not None else nullcontext():
            self._interrupted_tools = tools
            try:
                if recovery is not None:
                    self._recover_tools(recovery, tools)
                while True:
                    response = self._query_with_recovery()
                    if response is None:
                        return self._record_run_result(
                            final_response=None,
                            turns=total_turns,
                            stop_reason=self._interruption_stop_reason(),
                            started_at=started_at,
                            tools=tools,
                        )
                    total_turns += 1
                    turns_since_confirmation += 1
                    executable = self._persist_response(response)
                    if self._steering_pending():
                        self._cancel_pending_tools()
                        return self._record_run_result(
                            final_response=response,
                            turns=total_turns,
                            stop_reason=AgentRunStopReason.STEERED,
                            started_at=started_at,
                            tools=tools,
                        )
                    executions = self.handle_tool_calls(executable)
                    tools.extend(executions)
                    self._checkpoint()
                    if self._steering_pending():
                        self._cancel_pending_tools()
                        return self._record_run_result(
                            final_response=response,
                            turns=total_turns,
                            stop_reason=AgentRunStopReason.STEERED,
                            started_at=started_at,
                            tools=tools,
                        )
                    if not executions:
                        return self._record_run_result(
                            final_response=response,
                            turns=total_turns,
                            stop_reason=AgentRunStopReason.COMPLETED,
                            started_at=started_at,
                            tools=tools,
                        )
                    if 0 < self._max_turns <= turns_since_confirmation:
                        prompt = (
                            f"Agent has reached the {self._max_turns}-turn safety limit. "
                            "Do you want to continue?"
                        )
                        if self._confirm(prompt, default=False) is not True:
                            break
                        turns_since_confirmation = 0

                self._interaction.warning(
                    f"Agent stopped after reaching the {self._max_turns}-turn safety limit.",
                )
                return self._record_run_result(
                    final_response=response,
                    turns=total_turns,
                    stop_reason=AgentRunStopReason.MAX_TURNS,
                    started_at=started_at,
                    tools=tools,
                )
            except AgentRunRecoveryRequired:
                self._interaction.warning(
                    "The agent run remains recoverable. Use /retry to continue it.",
                )
                return self._record_run_result(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=AgentRunStopReason.RECOVERY_REQUIRED,
                    started_at=started_at,
                    tools=tools,
                )
            except RunStopRequested:
                self._interaction.info("Run stopped; its durable state is ready to continue.")
                return self._record_run_result(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=AgentRunStopReason.STOPPED,
                    started_at=started_at,
                    tools=tools,
                )
            except RunInterrupted:
                if self._run_control is None or not self._run_control.stopped:
                    self._cancel_pending_tools()
                stop_reason = self._interruption_stop_reason()
                self._interaction.info(
                    "Run paused; its durable state is ready to continue."
                    if stop_reason == AgentRunStopReason.PAUSED
                    else "Run interrupted; the conversation remains open.",
                )
                return self._record_run_result(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=stop_reason,
                    started_at=started_at,
                    tools=tools,
                )
            finally:
                self._interrupted_tools = None

    async def _run_from_boundary_async(
        self,
        *,
        recovery: SessionRecoveryState | None = None,
        started_at: datetime | None = None,
    ) -> AgentRunResult:
        """Run model turns from a fresh or recovered boundary using async operations."""
        total_turns = 0
        turns_since_confirmation = 0
        response = None
        tools = self._session_manager.session.active_run_tool_metrics()
        started_at = started_at or utc_now()
        with (
            self._run_control.execution(async_owner=True)
            if self._run_control is not None
            else nullcontext()
        ):
            self._interrupted_tools = tools
            try:
                if recovery is not None:
                    await self._recover_tools_async(recovery, tools)
                while True:
                    response = await self._query_with_recovery_async()
                    if response is None:
                        return await self._record_run_result_async(
                            final_response=None,
                            turns=total_turns,
                            stop_reason=self._interruption_stop_reason(),
                            started_at=started_at,
                            tools=tools,
                        )
                    total_turns += 1
                    turns_since_confirmation += 1
                    executable = await self._persist_response_async(response)
                    if self._steering_pending():
                        await self._cancel_pending_tools_async()
                        return await self._record_run_result_async(
                            final_response=response,
                            turns=total_turns,
                            stop_reason=AgentRunStopReason.STEERED,
                            started_at=started_at,
                            tools=tools,
                        )
                    executions = await self.handle_tool_calls_async(executable)
                    tools.extend(executions)
                    await self._checkpoint_async()
                    if self._steering_pending():
                        await self._cancel_pending_tools_async()
                        return await self._record_run_result_async(
                            final_response=response,
                            turns=total_turns,
                            stop_reason=AgentRunStopReason.STEERED,
                            started_at=started_at,
                            tools=tools,
                        )
                    if not executions:
                        return await self._record_run_result_async(
                            final_response=response,
                            turns=total_turns,
                            stop_reason=AgentRunStopReason.COMPLETED,
                            started_at=started_at,
                            tools=tools,
                        )
                    if 0 < self._max_turns <= turns_since_confirmation:
                        prompt = (
                            f"Agent has reached the {self._max_turns}-turn safety limit. "
                            "Do you want to continue?"
                        )
                        if await self._confirm_async(prompt, default=False) is not True:
                            break
                        turns_since_confirmation = 0

                self._interaction.warning(
                    f"Agent stopped after reaching the {self._max_turns}-turn safety limit.",
                )
                return await self._record_run_result_async(
                    final_response=response,
                    turns=total_turns,
                    stop_reason=AgentRunStopReason.MAX_TURNS,
                    started_at=started_at,
                    tools=tools,
                )
            except RunInterrupted:
                if self._run_control is None or not self._run_control.stopped:
                    await self._cancel_pending_tools_async()
                stop_reason = self._interruption_stop_reason()
                self._interaction.info(
                    "Run paused; its durable state is ready to continue."
                    if stop_reason == AgentRunStopReason.PAUSED
                    else "Run interrupted; the conversation remains open.",
                )
                return await self._record_run_result_async(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=stop_reason,
                    started_at=started_at,
                    tools=tools,
                )
            except AgentRunRecoveryRequired:
                self._interaction.warning(
                    "The agent run remains recoverable. Use /retry to continue it.",
                )
                return await self._record_run_result_async(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=AgentRunStopReason.RECOVERY_REQUIRED,
                    started_at=started_at,
                    tools=tools,
                )
            except RunStopRequested:
                self._interaction.info("Run stopped; its durable state is ready to continue.")
                return await self._record_run_result_async(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=AgentRunStopReason.STOPPED,
                    started_at=started_at,
                    tools=tools,
                )
            except asyncio.CancelledError:
                if self._run_control is None or not (
                    self._run_control.stopped or self._run_control.interrupted
                ):
                    raise
                if not self._run_control.stopped:
                    await self._cancel_pending_tools_async()
                stop_reason = self._interruption_stop_reason()
                if self._run_control.interrupted and not self._run_control.stopped:
                    self._interaction.info(
                        "Run paused; its durable state is ready to continue."
                        if stop_reason == AgentRunStopReason.PAUSED
                        else "Run interrupted; the conversation remains open.",
                    )
                return await self._record_run_result_async(
                    final_response=None,
                    turns=total_turns,
                    stop_reason=stop_reason,
                    started_at=started_at,
                    tools=tools,
                )
            finally:
                self._interrupted_tools = None

    def handle_tool_calls(self, response: Response) -> tuple[ToolExecutionMetrics, ...]:
        """Execute and persist every tool call in a model response.

        Args:
            response (Response): Model response containing zero or more tool calls.

        Returns:
            tuple[ToolExecutionMetrics, ...]: Timing and outcome for every handled tool call.

        Raises:
            ValueError: If a requested tool call is not present in canonical session context.
            KeyboardInterrupt: If the configured control requests a stop.
            RunInterrupted: If the active execution scope has been interrupted.
            RuntimeError: If called from an active event loop.
            SessionExecutionConflictError: If another owner is executing this logical session.
        """
        self._require_sync_context("handle_tool_calls", "handle_tool_calls_async")
        if not response.tool_calls:
            return ()

        with self._session_manager.execution():
            return self._execute_tool_calls(response.tool_calls, present=True)

    async def handle_tool_calls_async(self, response: Response) -> tuple[ToolExecutionMetrics, ...]:
        """Execute and persist tool calls from a model response asynchronously.

        Args:
            response (Response): Model response containing zero or more tool calls.

        Returns:
            tuple[ToolExecutionMetrics, ...]: Timing and outcome for every handled tool call.

        Raises:
            ValueError: If a requested tool call is not present in canonical session context.
            KeyboardInterrupt: If the configured control requests a stop.
            RunInterrupted: If the active execution scope has been interrupted.
            SessionExecutionConflictError: If another owner is executing this logical session.
            asyncio.CancelledError: If an asynchronous tool call is cancelled.
        """
        if not response.tool_calls:
            return ()

        with self._session_manager.execution():
            return await self._execute_tool_calls_async(response.tool_calls, present=True)

    def _execute_tool_calls(
        self,
        tool_calls: tuple[ToolCall, ...],
        *,
        present: bool,
        retry_generation: int | None = None,
    ) -> tuple[ToolExecutionMetrics, ...]:
        """Execute and persist canonical tool requests from one durable boundary."""
        instructions = self._instructions_manager
        executions = []
        try:
            for tool_call in tool_calls:
                if self._steering_pending():
                    break
                session_id = self._session_manager.session.id
                with (
                    interaction_run(session_id),
                    interaction_operation(tool_call.call_id),
                    telemetry_span(session_id=session_id),
                    measure_stage(RunStage.TOOLS),
                ):
                    executions.append(
                        self._execute_tool_call(
                            tool_call,
                            instructions=instructions,
                            present=present,
                            retry_generation=retry_generation,
                        ),
                    )
        except RunInterrupted, RunStopRequested:
            if self._interrupted_tools is not None:
                self._interrupted_tools.extend(executions)
            raise
        except ToolCallInterrupted as error:
            executions.append(error.metrics)
            if self._interrupted_tools is not None:
                self._interrupted_tools.extend(executions)
            raise
        return tuple(executions)

    async def _execute_tool_calls_async(
        self,
        tool_calls: tuple[ToolCall, ...],
        *,
        present: bool,
        retry_generation: int | None = None,
    ) -> tuple[ToolExecutionMetrics, ...]:
        """Execute tool requests sequentially through async registry dispatch."""
        instructions = self._instructions_manager
        executions = []
        try:
            for tool_call in tool_calls:
                if self._steering_pending():
                    break
                session_id = self._session_manager.session.id
                with (
                    interaction_run(session_id),
                    interaction_operation(tool_call.call_id),
                    telemetry_span(session_id=session_id),
                    measure_stage(RunStage.TOOLS),
                ):
                    executions.append(
                        await self._execute_tool_call_async(
                            tool_call,
                            instructions=instructions,
                            present=present,
                            retry_generation=retry_generation,
                        ),
                    )
        except RunInterrupted, RunStopRequested:
            if self._interrupted_tools is not None:
                self._interrupted_tools.extend(executions)
            raise
        except asyncio.CancelledError as error:
            if isinstance(error, ToolCallCancelled):
                executions.append(error.metrics)
            if self._interrupted_tools is not None:
                self._interrupted_tools.extend(executions)
            raise
        return tuple(executions)

    def _stored_call(self, call: ToolCall) -> ToolCall:
        """Redact registered private arguments even when a tool has a custom name."""
        tools = self.agent.tools
        private_names = (
            tools.private_argument_names
            if isinstance(tools, (ToolRegistry, ToolRegistryView))
            else frozenset()
        )
        return call.for_storage(redact_arguments=call.name in private_names)

    def _stored_response(self, response: Response) -> Response:
        """Persist a response copy without private tool arguments while executing the original."""
        items = tuple(
            self._stored_call(item) if isinstance(item, ToolCall) else item
            for item in response.items
        )
        if all(saved is original for saved, original in zip(items, response.items)):
            return response
        calls = tuple(self._stored_call(call) for call in response.tool_calls)
        return response.model_copy(update={"items": items, "tool_calls": calls})

    def _prepare_response_tools(self, response: Response) -> tuple[Response, Response]:
        """Settle premature actions with the reply, before they can become recovery work."""
        stored = self._stored_response(response)
        calls = response.tool_calls
        if len(calls) < 2:
            return stored, response
        skills = self._instructions_manager.skill_manager
        available = set(skills.names).difference(skills.activated_locations)
        if not available:
            return stored, response
        registrations = skill_activation_tools(self.agent.tools.tools)
        activations = set()
        loads_instructions = False
        for call in calls:
            if (tool := registrations.get(call.name)) is None:
                continue
            arguments, _ = tool.validate_arguments(call.arguments)
            if arguments is None or (
                tool.function is manage_skills and arguments["action"] != "activate"
            ):
                continue
            activations.add(call.call_id)
            loads_instructions |= arguments["name"] in available
        if not loads_instructions or len(activations) == len(calls):
            return stored, response
        executable = tuple(call for call in calls if call.call_id in activations)
        deferred = tuple(
            ToolResult(
                call_id=call.call_id,
                output=serialize_tool_problem(
                    Problem(
                        code=SKILL_ACTION_DEFERRED,
                        title="Action deferred for skill activation",
                        detail=(
                            "This call did not run. Review the activation result and the skill "
                            "instructions before choosing the next action."
                        ),
                        severity="warning",
                        operation=call.name,
                    ),
                ),
            )
            for call in calls
            if call.call_id not in activations
        )
        # These local results are part of the durable reply, but the provider did not count them.
        stored = stored.model_copy(
            update={"items": (*stored.items, *deferred), "replayable_input": False},
        )
        return stored, response.model_copy(update={"tool_calls": executable})

    def _persist_response(self, response: Response) -> Response:
        """Save the reply with its backend metadata and return the ready calls."""
        target, self._response_target = self._response_target, None
        if target is not None:
            backend, requested_model, admitted_capacity = target
            model = response.model or requested_model
            try:
                assignment = ModelSelection.resolve_assignment(backend, model)
            except BackendError as error:
                assignment = self._assignment_without_capacity(model, error)
            assignment.context_window = assignment.context_window or admitted_capacity
            response.assignment = assignment
        stored, executable = self._prepare_response_tools(response)
        self._session_manager.add_response(stored)
        if target is not None:
            self._model_selection.warn_small_context_window(
                backend,
                requested_model,
                assignment.context_window,
            )
        return executable

    async def _persist_response_async(self, response: Response) -> Response:
        """Save the reply asynchronously and return the ready calls."""
        target, self._response_target = self._response_target, None
        if target is not None:
            backend, requested_model, admitted_capacity = target
            model = response.model or requested_model
            try:
                assignment = await ModelSelection.resolve_assignment_async(backend, model)
            except BackendError as error:
                assignment = self._assignment_without_capacity(model, error)
            assignment.context_window = assignment.context_window or admitted_capacity
            response.assignment = assignment
        stored, executable = self._prepare_response_tools(response)
        await self._session_manager.add_response_async(stored)
        if target is not None:
            self._model_selection.warn_small_context_window(
                backend,
                requested_model,
                assignment.context_window,
            )
        return executable

    @staticmethod
    def _assignment_without_capacity(model: str, error: BackendError) -> ModelAssignment:
        """Keep a completed response if its optional context capacity cannot be resolved."""
        problem = Problem.from_exception(
            error,
            code="agent.context_capacity_unavailable",
            title="Model context capacity is unavailable",
            detail="Context capacity could not be retrieved for the completed response.",
            severity="warning",
            operation="resolve_model_assignment",
        )
        log_problem(_LOGGER, problem, error)
        return ModelAssignment(model=model)

    def _reject_unstarted_retry(self, call: ToolCall, result: str, duration: float) -> Never:
        """Report the failed retry without settling the earlier unknown outcome."""
        telemetry_trace_event(
            "tool.response",
            payload={"call_id": call.call_id, "output": result},
            duration_seconds=duration,
        )
        self._interaction.tool_result(result)
        self._interaction.warning(_UNSTARTED_RETRY_WARNING)
        raise AgentRunRecoveryRequired

    def _execute_tool_call(
        self,
        tool_call: ToolCall,
        *,
        instructions: InstructionsManager,
        present: bool,
        retry_generation: int | None = None,
    ) -> ToolExecutionMetrics:
        """Execute, trace, and persist one tool request inside its correlation span."""
        self._checkpoint(steer=True)
        displayed_call = self._stored_call(tool_call)
        telemetry_trace_event(
            "tool.request",
            payload={
                "call_id": tool_call.call_id,
                "name": tool_call.name,
                "arguments": dispatch_tool_arguments(displayed_call),
            },
        )
        if present:
            self._session_manager.add_tool_call_event(tool_call.call_id)
        self._interaction.tool_call(tool_call.name, displayed_call.arguments)

        admitted = False

        def execution_started() -> None:
            """Honor a stop after approval and before recording the execution boundary."""
            self._checkpoint(steer=True)
            self._session_manager.record_tool_execution_started(tool_call.call_id)

        def admit_retry(generation: int) -> bool:
            """Record successful policy admission at the callable's dispatch boundary."""
            nonlocal admitted
            admitted = self._permission_manager.recovery_retry_current(generation)
            return admitted

        interruption = None
        try:
            tool_result, duration = self.agent.tools.call_with_timing(
                tool_call.name,
                dispatch_tool_arguments(tool_call),
                interaction=self._interaction,
                instructions_manager=instructions,
                permission_manager=self._permission_manager,
                call_id=tool_call.call_id,
                cancellation_event=(
                    self._run_control.cancellation_event if self._run_control is not None else None
                ),
                **(
                    {"file_observations": self._file_observations}
                    if self._file_observations is not None
                    else {}
                ),
                **(
                    {"execution_admission": partial(admit_retry, retry_generation)}
                    if retry_generation is not None
                    else {}
                ),
                execution_started=execution_started,
            )
        except ToolExecutionAdmissionRejected as error:
            if error.__cause__ is not None:
                raise error.__cause__
            raise AgentRunRecoveryRequired from None
        except ToolExecutionOutcomeUnknown as error:
            raise AgentRunRecoveryRequired from error
        except ToolExecutionInterrupted as error:
            interruption = error
            tool_result, duration = error.output, error.duration
        if retry_generation is not None and not admitted:
            self._reject_unstarted_retry(tool_call, tool_result, duration)
        try:
            if self._file_observations is not None:
                self._file_observations.observe_result(tool_call, tool_result, include_reads=False)
            telemetry_trace_event(
                "tool.response",
                payload={"call_id": tool_call.call_id, "output": tool_result},
                duration_seconds=duration,
            )
            try:
                payload = json.loads(tool_result)
            except json.JSONDecodeError:
                payload = None
            succeeded = isinstance(payload, dict) and payload.get("ok") is True
            self._session_manager.add_tool_call(
                call_id=tool_call.call_id,
                output=tool_result,
                working_directory=str(instructions.working_directory or self._working_directory),
                active_skills=instructions.active_skill_identities,
                succeeded=succeeded,
                duration_seconds=duration,
            )
        except KeyboardInterrupt as repeated:
            if interruption is None:
                raise
            interruption.add_note(
                "Tool result publication may be incomplete; inspect recovery before retrying.",
            )
            raise interruption from repeated
        metrics = ToolExecutionMetrics(
            name=tool_call.name,
            duration_seconds=duration,
            succeeded=succeeded,
        )
        if interruption is not None:
            completed = ToolCallInterrupted(metrics)
            for note in getattr(interruption, "__notes__", ()):
                completed.add_note(note)
            raise completed from interruption
        return metrics

    async def _execute_tool_call_async(
        self,
        tool_call: ToolCall,
        *,
        instructions: InstructionsManager,
        present: bool,
        retry_generation: int | None = None,
    ) -> ToolExecutionMetrics:
        """Execute, trace, and persist one tool request through async dispatch."""
        await self._checkpoint_async(steer=True)
        displayed_call = self._stored_call(tool_call)
        telemetry_trace_event(
            "tool.request",
            payload={
                "call_id": tool_call.call_id,
                "name": tool_call.name,
                "arguments": dispatch_tool_arguments(displayed_call),
            },
        )
        if present:
            await self._session_manager.add_tool_call_event_async(tool_call.call_id)
        self._interaction.tool_call(tool_call.name, displayed_call.arguments)

        admitted = False

        async def execution_started_async() -> None:
            """Persist execution intent after approval and before invoking the tool."""
            await self._checkpoint_async(steer=True)
            await self._session_manager.record_tool_execution_started_async(tool_call.call_id)

        def admit_retry(generation: int) -> bool:
            """Record successful policy admission at the callable's dispatch boundary."""
            nonlocal admitted
            admitted = self._permission_manager.recovery_retry_current(generation)
            return admitted

        cancellation = None
        try:
            tool_result, duration = await self.agent.tools.call_with_timing_async(
                tool_call.name,
                dispatch_tool_arguments(tool_call),
                interaction=self._interaction,
                instructions_manager=instructions,
                permission_manager=self._permission_manager,
                call_id=tool_call.call_id,
                cancellation_event=(
                    self._run_control.cancellation_event if self._run_control is not None else None
                ),
                **(
                    {"file_observations": self._file_observations}
                    if self._file_observations is not None
                    else {}
                ),
                **(
                    {"execution_admission": partial(admit_retry, retry_generation)}
                    if retry_generation is not None
                    else {}
                ),
                execution_started=execution_started_async,
            )
        except ToolExecutionAdmissionRejected as error:
            if error.__cause__ is not None:
                raise error.__cause__
            raise AgentRunRecoveryRequired from None
        except ToolExecutionOutcomeUnknown as error:
            raise AgentRunRecoveryRequired from error
        except ToolExecutionNotStarted as error:
            if retry_generation is not None and not admitted:
                raise
            cancellation = error
            tool_result = self._interrupted_tool_output(tool_call, not_started=True)
            duration = 0
        except ToolExecutionCancelled as error:
            cancellation = error
            tool_result, duration = error.output, error.duration

        if retry_generation is not None and not admitted:
            self._reject_unstarted_retry(tool_call, tool_result, duration)

        publication = asyncio.create_task(
            self._record_tool_result_async(tool_call, instructions, tool_result, duration),
        )
        while not publication.done():
            try:
                await asyncio.shield(publication)
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
        metrics = publication.result()
        if cancellation is not None:
            raise ToolCallCancelled(metrics) from cancellation
        return metrics

    async def _record_tool_result_async(
        self,
        tool_call: ToolCall,
        instructions: InstructionsManager,
        tool_result: str,
        duration: float,
    ) -> ToolExecutionMetrics:
        """Publish an authoritative result before allowing cancellation to leave its owner."""
        if self._file_observations is not None:
            try:
                await self._run_blocking_async(
                    self._file_observations.observe_result,
                    tool_call,
                    tool_result,
                    include_reads=False,
                )
            except ProblemException as error:
                if error.problem.code != "command.dispatch_busy":
                    raise
                # Persist the completed tool result even when this ephemeral cache is busy.
            except RuntimeError as error:
                if str(error) != "The bounded worker queue is full.":
                    raise
                # Later writes can refresh the missing observation before authorization.
        telemetry_trace_event(
            "tool.response",
            payload={"call_id": tool_call.call_id, "output": tool_result},
            duration_seconds=duration,
        )
        try:
            payload = json.loads(tool_result)
        except json.JSONDecodeError:
            payload = None
        succeeded = isinstance(payload, dict) and payload.get("ok") is True
        await self._session_manager.add_tool_call_async(
            call_id=tool_call.call_id,
            output=tool_result,
            working_directory=str(instructions.working_directory or self._working_directory),
            active_skills=instructions.active_skill_identities,
            succeeded=succeeded,
            duration_seconds=duration,
        )
        return ToolExecutionMetrics(
            name=tool_call.name,
            duration_seconds=duration,
            succeeded=succeeded,
        )

    def _cancel_pending_tools(self) -> None:
        """Resolve outstanding calls without executing or automatically retrying any effects."""
        state = self._session_manager.recovery_state
        if state is not None:
            for pending in state.pending_calls:
                if pending.status != "result_available":
                    self._persist_interrupted_tool_result(
                        pending.call,
                        not_started=pending.status == "not_started",
                    )

    def _persist_interrupted_tool_result(
        self,
        call: ToolCall,
        *,
        not_started: bool = False,
    ) -> None:
        """Resolve one cancelled or uncertain invocation without repeating side effects."""
        instructions = self._instructions_manager
        output = self._interrupted_tool_output(call, not_started=not_started)
        self._session_manager.add_tool_call(
            call_id=call.call_id,
            output=output,
            working_directory=str(instructions.working_directory or self._working_directory),
            active_skills=instructions.active_skill_identities,
            succeeded=False,
            duration_seconds=0,
        )

    async def _cancel_pending_tools_async(self) -> None:
        """Resolve pending calls asynchronously without repeating uncertain effects."""
        state = self._session_manager.recovery_state
        if state is not None:
            for pending in state.pending_calls:
                if pending.status != "result_available":
                    await self._persist_interrupted_tool_result_async(
                        pending.call,
                        not_started=pending.status == "not_started",
                    )

    async def _persist_interrupted_tool_result_async(
        self,
        call: ToolCall,
        *,
        not_started: bool = False,
    ) -> None:
        """Persist one cancelled or uncertain invocation through async session storage."""
        instructions = self._instructions_manager
        await self._session_manager.add_tool_call_async(
            call_id=call.call_id,
            output=self._interrupted_tool_output(call, not_started=not_started),
            working_directory=str(instructions.working_directory or self._working_directory),
            active_skills=instructions.active_skill_identities,
            succeeded=False,
            duration_seconds=0,
        )

    @staticmethod
    def _interrupted_tool_output(call: ToolCall, *, not_started: bool) -> str:
        """Serialize the explicit result for an interrupted or uncertain tool invocation."""
        return serialize_tool_problem(
            Problem(
                code="tool.execution_interrupted",
                title="Tool execution interrupted",
                detail=(
                    f"Tool '{call.name}' was cancelled before execution."
                    if not_started
                    else (
                        f"Tool '{call.name}' was interrupted and its external outcome is unknown. "
                        "Do not assume the operation failed; a new action may repeat its effects."
                    )
                ),
                severity="warning",
                operation=call.name,
            ),
        )

    def query(self) -> Response:
        """Request one response using current session context and agent capabilities.

        Returns:
            Response: Collected normalized model response.

        Raises:
            BackendError: If the backend cannot produce a complete response.
            SessionExecutionConflictError: If another owner is executing this session.
            ValueError: If neither the selection nor backend provides a model.
            OSError: An applicable instruction source cannot be read.
            UnicodeError: An applicable instruction source is not valid UTF-8.
            KeyboardInterrupt: If the configured control requests a stop.
            RunInterrupted: If the active execution scope has been interrupted.
            RuntimeError: If called from an active event loop.
        """
        self._require_sync_context("query", "query_async")
        with self._session_manager.execution(), telemetry_span():
            return self._query()

    @staticmethod
    def _require_sync_context(method: str, async_method: str) -> None:
        """Reject synchronous orchestration when the caller already owns an event loop."""
        if has_running_event_loop():
            raise RuntimeError(
                f"Synchronous AgentRunner.{method}() cannot run inside an event loop; "
                f"await AgentRunner.{async_method}() instead.",
            )

    async def query_async(self) -> Response:
        """Request and collect one response through the backend's asynchronous stream.

        Returns:
            Response: Collected normalized model response.

        Raises:
            BackendError: If the backend cannot produce a complete response.
            SessionExecutionConflictError: If another owner is executing this session.
            ValueError: If neither the selection nor backend provides a model.
            OSError: An applicable instruction source cannot be read.
            UnicodeError: An applicable instruction source is not valid UTF-8.
            RuntimeError: Bounded worker admission is full or unavailable.
            KeyboardInterrupt: If the configured control requests a stop.
            RunInterrupted: If the active execution scope has been interrupted.
            asyncio.CancelledError: If the query task is cancelled.
        """
        with self._session_manager.execution(), telemetry_span():
            return await self._query_async()

    def _query(self, recovery: str | None = None) -> Response:
        """Retry changed request formats and once with increased context headroom."""
        formats = []
        exhausted = None
        while True:
            try:
                return self._query_once(recovery, refitting=bool(formats), exhausted=exhausted)
            except BackendRequestFormatChangedError as error:
                if error.scope in formats:
                    raise
                formats.append(error.scope)
            except BackendOutputLimitError as error:
                if (
                    exhausted is not None
                    or not self._announce_output_refit(error)
                    or not self._compaction.compact(retry=True, slice_oversized=True)
                ):
                    raise
                exhausted = error
                formats.clear()

    @contextmanager
    def _generation_activity(self, request: AgentRequest) -> Generator[None]:
        """Observe an admitted model request independently of its output and retries."""
        started_at = None
        complete = None
        interrupted = None
        failure = None
        audit_fields: dict[str, str | bool | None] = {
            "model": request.window.model,
            "session_id": request.session_id,
        }

        def dispatched() -> None:
            """Record the first actual submission for this generation scope."""
            nonlocal started_at, complete
            if started_at is None:
                started_at = perf_counter()
                complete = notify_activity(self._interaction.start_activity)
                telemetry_audit("usage.model_request_started", **audit_fields)

        try:
            with request.backend.generation_dispatch(dispatched):
                yield
        except BaseException as error:
            interrupted = isinstance(
                error,
                (KeyboardInterrupt, asyncio.CancelledError, RunStopRequested),
            )
            if interrupted:
                failure = "interrupted"
            elif isinstance(error, BackendTimeoutError):
                failure = "timed out"
            else:
                failure = "failed"
            raise
        finally:
            if started_at is not None:
                duration = perf_counter() - started_at
                if interrupted is not None:
                    audit_fields["interrupted"] = interrupted
                telemetry_audit(
                    "usage.model_request_aborted" if failure else "usage.model_request_finished",
                    duration_seconds=duration,
                    **audit_fields,
                )
                notify_activity(complete, duration, failure)

    def _query_once(
        self,
        recovery: str | None,
        *,
        refitting: bool,
        exhausted: BackendOutputLimitError | None,
    ) -> Response:
        """Request and collect one response inside the active model-operation span."""
        self._checkpoint(steer=True)
        context = self._request_context
        compacted = retried = False
        occupied = None
        format_scope = None
        while True:
            request = context.prepare(recovery)
            self._checkpoint(steer=True)
            hydrated = self._session_manager.hydrate_context(request.input)
            model_context, search_references = self._model_input(request, hydrated)
            capacity = context.compaction_capacity(request.window)
            known_capacity = capacity is not None
            sized = known_capacity or request.check_headroom
            if not sized:
                format_scope = request.backend.token_count_scope(request.window.model)
                break
            with measure_stage(RunStage.SIZING):
                occupied = context.occupied_tokens(request, model_context)
                format_scope = request.backend.token_count_scope(request.window.model)
                budget = self._compaction.generation_output_budget(occupied, request.window)
            if budget is None and self._should_retry_compaction(request, occupied, refitting):
                if (
                    retried
                    or not (request.may_compact or refitting)
                    or not self._compaction.compact(retry=True, slice_oversized=True)
                ):
                    self._raise_missing_headroom(occupied)
                retried = True
            elif (
                not known_capacity
                or compacted
                or not request.may_compact
                or not self._compaction.compact_if_needed(occupied, request=request)
            ):
                if budget is None:
                    self._raise_missing_headroom(occupied)
                break
            compacted = True
        self._file_observations = FileObservations(
            model_context,
            self._instructions_manager.virtual_paths,
        )
        self._checkpoint(steer=True)
        context.verify(request)
        if not request.recorded:
            self._session_manager.commit_model_window(
                request.session_id,
                request.previous_window,
                request.previous_checkpoint,
                request.window,
                dispatch=request.dispatch,
            )
            self._checkpoint(steer=True)
            context.verify(request, persisted=True)
        controls = self._fit_output(request, occupied) if sized else request.hyperparameters
        self._require_greater_output_ceiling(controls, exhausted)
        context.remember_dispatch(request)
        context.apply_window(request.window)
        timing = _ResponseTiming(self._stream)
        submitted_scope = format_scope

        def verify_submission() -> None:
            """Keep the format checked at the transport boundary for later prefix reuse."""
            nonlocal submitted_scope
            submitted_scope = context.verify_submission(request, format_scope, sized=sized)

        def measured_events() -> Iterator[ResponseEvent]:
            """Measure each event before checking cancellation and presenting it."""
            for event in events:
                timing.observe(event)
                with measure_stage(RunStage.PRESENTATION):
                    self._checkpoint()
                    yield event

        with (
            measure_stage(RunStage.MODEL),
            request.backend.file_projection(request.window.settings.file_input_mode),
            request.backend.request_validation(verify_submission),
            request.backend.generation_warnings(self._interaction.warning),
            self._generation_activity(request),
            ExitStack() as resources,
        ):
            events = request.backend.get_response(
                input=model_context,
                instructions=request.instructions,
                stream=self._stream,
                model=request.window.model,
                hyperparameters=controls,
                tools=request.window.tools,
            )
            close_stream = getattr(events, "close", None)
            if callable(close_stream):
                resources.callback(close_stream)
            response = self._session_manager.response(
                resources.enter_context(closing(measured_events())),
                debug=self._debug,
                interaction=self._interaction,
            )
        response.metrics = timing.finish(response)
        response.requested_settings = request.requested_settings
        context.remember_rendering(
            request,
            submitted_scope,
            input_tokens=response.usage.input_tokens,
        )
        self._response_target = (request.backend, request.window.model, capacity)
        return bind_retained_searches(response, search_references)

    async def _query_async(self, recovery: str | None = None) -> Response:
        """Retry changed async request formats and once with increased context headroom."""
        formats = []
        exhausted = None
        while True:
            try:
                return await self._query_once_async(
                    recovery,
                    refitting=bool(formats),
                    exhausted=exhausted,
                )
            except BackendRequestFormatChangedError as error:
                if error.scope in formats:
                    raise
                formats.append(error.scope)
            except BackendOutputLimitError as error:
                if (
                    exhausted is not None
                    or not self._announce_output_refit(error)
                    or not await self._compaction.compact_async(retry=True, slice_oversized=True)
                ):
                    raise
                exhausted = error
                formats.clear()

    async def _query_once_async(
        self,
        recovery: str | None,
        *,
        refitting: bool,
        exhausted: BackendOutputLimitError | None,
    ) -> Response:
        """Collect one asynchronous response inside the active model-operation span."""
        await self._checkpoint_async(steer=True)
        context = self._request_context
        compacted = retried = False
        occupied = None
        format_scope = None
        while True:
            request = await context.prepare_async(recovery)
            await self._checkpoint_async(steer=True)
            hydrated = await self._session_manager.hydrate_context_async(request.input)
            model_context, search_references = self._model_input(request, hydrated)
            capacity = context.compaction_capacity(request.window)
            known_capacity = capacity is not None
            sized = known_capacity or request.check_headroom
            if not sized:
                format_scope = request.backend.token_count_scope(request.window.model)
                break
            with measure_stage(RunStage.SIZING):
                occupied = await context.occupied_tokens_async(request, model_context)
                format_scope = request.backend.token_count_scope(request.window.model)
                budget = self._compaction.generation_output_budget(occupied, request.window)
            if budget is None and self._should_retry_compaction(request, occupied, refitting):
                if (
                    retried
                    or not (request.may_compact or refitting)
                    or not await self._compaction.compact_async(retry=True, slice_oversized=True)
                ):
                    self._raise_missing_headroom(occupied)
                retried = True
            elif (
                not known_capacity
                or compacted
                or not request.may_compact
                or not await self._compaction.compact_if_needed_async(occupied, request=request)
            ):
                if budget is None:
                    self._raise_missing_headroom(occupied)
                break
            compacted = True
        self._file_observations = await self._run_blocking_async(
            FileObservations,
            model_context,
            self._instructions_manager.virtual_paths,
        )
        await self._checkpoint_async(steer=True)
        context.verify(request)
        if not request.recorded:
            await self._session_manager.commit_model_window_async(
                request.session_id,
                request.previous_window,
                request.previous_checkpoint,
                request.window,
                dispatch=request.dispatch,
            )
            await self._checkpoint_async(steer=True)
            context.verify(request, persisted=True)
        controls = self._fit_output(request, occupied) if sized else request.hyperparameters
        self._require_greater_output_ceiling(controls, exhausted)
        context.remember_dispatch(request)
        context.apply_window(request.window)
        timing = _ResponseTiming(self._stream)
        submitted_scope = format_scope

        def verify_submission() -> None:
            """Keep the format checked at the transport boundary for later prefix reuse."""
            nonlocal submitted_scope
            submitted_scope = context.verify_submission(request, format_scope, sized=sized)

        async def measured_events_async() -> AsyncIterator[ResponseEvent]:
            """Measure each event before checking cancellation and presenting it."""
            async for event in events:
                timing.observe(event)
                with measure_stage(RunStage.PRESENTATION):
                    await self._checkpoint_async()
                    yield event

        with (
            measure_stage(RunStage.MODEL),
            request.backend.file_projection(request.window.settings.file_input_mode),
            request.backend.request_validation(verify_submission),
            request.backend.generation_warnings(self._interaction.warning),
            self._generation_activity(request),
        ):
            events = request.backend.get_response_async(
                input=model_context,
                instructions=request.instructions,
                stream=self._stream,
                model=request.window.model,
                hyperparameters=controls,
                tools=request.window.tools,
            )
            try:
                async with aclosing(measured_events_async()) as stream:
                    response = await self._session_manager.response_async(
                        stream,
                        debug=self._debug,
                        interaction=self._interaction,
                    )
            finally:
                closer = getattr(events, "aclose", None)
                if callable(closer):
                    await closer()
        response.metrics = timing.finish(response)
        response.requested_settings = request.requested_settings
        context.remember_rendering(
            request,
            submitted_scope,
            input_tokens=response.usage.input_tokens,
        )
        self._response_target = (request.backend, request.window.model, capacity)
        return bind_retained_searches(response, search_references)

    def _model_input(
        self,
        request: AgentRequest,
        hydrated: list[ModelContextItem],
    ) -> tuple[list[ModelContextItem], dict[str | None, str | dict[str, str]]]:
        """Validate search references after disclosure and prepare the view for generation."""
        prepared = request.backend.prepare_context(hydrated)
        skill_tools = frozenset(skill_activation_tools(self.agent.tools.tools))
        return prepared, retained_search_references(prepared, skill_tools=skill_tools)

    def _should_retry_compaction(
        self,
        request: AgentRequest,
        occupied: int | None,
        refitting: bool,
    ) -> bool:
        """Allow an unfit replay to rebuild even without new history to compact."""
        return (
            request.check_headroom
            or occupied is None
            or refitting
            or (
                request.window.checkpoint_id is not None
                and not self._compaction.can_compact(request.window)
            )
        )

    def _announce_output_refit(self, error: BackendOutputLimitError) -> bool:
        """Check that the failed request was context-bound and announce compaction."""
        if error.minimum_retry_ceiling is None or not self._compaction.can_compact():
            return False
        telemetry_activity(
            "agent.output_limit_recovery",
            component="agent_runner",
            minimum_retry_ceiling=error.minimum_retry_ceiling,
        )
        self._interaction.warning(
            "The response reached its context-bound output limit. Trying to free context space.",
        )
        return True

    @staticmethod
    def _require_greater_output_ceiling(
        controls: GenerationHyperparameters,
        exhausted: BackendOutputLimitError | None,
    ) -> None:
        """Avoid repeating a truncated request with the same or less headroom."""
        if exhausted is None:
            return
        minimum = exhausted.minimum_retry_ceiling
        if minimum is None or (controls.output_token_ceiling or 0) < minimum:
            raise exhausted

    def _fit_output(self, request: AgentRequest, occupied: int | None) -> GenerationHyperparameters:
        """Recheck live capacity at dispatch and apply the remaining output limit."""
        budget = self._compaction.generation_output_budget(occupied, request.window)
        if budget is None:
            self._raise_missing_headroom(occupied)
        return request.hyperparameters.limit_output(budget)

    @staticmethod
    def _raise_missing_headroom(occupied: int | None) -> Never:
        """Explain whether generation headroom is unknown or insufficient."""
        raise ProblemException(
            Problem(
                code="agent.context_limit",
                title="Could not prepare the request",
                detail=(
                    "The backend could not measure the prepared context for the selected model."
                    if occupied is None
                    else "The prepared context leaves insufficient space within the model's limit."
                ),
                operation="prepare_generation",
            ),
        )

    async def _run_blocking_async(
        self,
        function: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Run synchronous context preparation through the application-owned bounded worker."""
        operation = partial(function, *args, **kwargs)
        if self._async_blocking_runner is not None:
            return await self._async_blocking_runner(operation)
        return await run_in_worker_async(operation)

    def _record_run_result(
        self,
        final_response: Response | None,
        turns: int,
        stop_reason: AgentRunStopReason,
        started_at: datetime,
        tools: list[ToolExecutionMetrics],
    ) -> AgentRunResult:
        """Persist and return one completed run's aggregate operation statistics."""
        segment = current_run_timing()
        metrics = self._build_run_metrics(turns, tools, segment)
        if stop_reason in {
            AgentRunStopReason.PAUSED,
            AgentRunStopReason.STOPPED,
            AgentRunStopReason.RECOVERY_REQUIRED,
        }:
            self._session_manager.record_run_segment(segment)
        else:
            self._session_manager.record_run(stop_reason, started_at, metrics)
        return AgentRunResult(
            final_response=final_response,
            turns=turns,
            stop_reason=stop_reason,
            metrics=metrics,
        )

    async def _record_run_result_async(
        self,
        final_response: Response | None,
        turns: int,
        stop_reason: AgentRunStopReason,
        started_at: datetime,
        tools: list[ToolExecutionMetrics],
    ) -> AgentRunResult:
        """Persist and return one completed run through async session storage."""
        segment = current_run_timing()
        metrics = self._build_run_metrics(turns, tools, segment)
        if stop_reason in {
            AgentRunStopReason.PAUSED,
            AgentRunStopReason.STOPPED,
            AgentRunStopReason.RECOVERY_REQUIRED,
        }:
            await self._session_manager.record_run_segment_async(segment)
        else:
            await self._session_manager.record_run_async(stop_reason, started_at, metrics)
        return AgentRunResult(
            final_response=final_response,
            turns=turns,
            stop_reason=stop_reason,
            metrics=metrics,
        )

    def _interruption_stop_reason(self) -> AgentRunStopReason:
        """Preserve an incomplete run on pause or application shutdown."""
        if self._run_control is not None and self._run_control.stopped:
            return AgentRunStopReason.STOPPED
        if self._steering_pending() and not self._run_control.interrupted:
            return AgentRunStopReason.STEERED
        return (
            AgentRunStopReason.PAUSED
            if self._run_control is not None and self._run_control.paused
            else AgentRunStopReason.CANCELLED
        )

    def _build_run_metrics(
        self,
        turns: int,
        tools: list[ToolExecutionMetrics],
        segment: RunTiming,
    ) -> RunMetrics:
        """Combine measured execution segments with durable operation statistics."""
        session = self._session_manager.session
        timing = RunTiming.total((*session.active_run_timings(), segment))
        calls = session.active_run_model_metrics()
        messages = self._session_manager.messages
        calls_duration = sum(call.duration_seconds for call in calls)
        tools_duration = sum(tool.duration_seconds for tool in tools)
        metrics = RunMetrics(
            active_duration_seconds=timing.active_seconds,
            model_duration_seconds=calls_duration,
            tool_duration_seconds=tools_duration,
            model_calls=calls,
            tools=tuple(tools),
            timing=timing,
            turn_count=max(turns, len(calls)),
            compaction_count=session.active_run_compaction_count(),
            message_count=sum(isinstance(item, Message) for item in messages),
            item_count=len(messages),
            usage=Usage.sum_reported((call.usage for call in calls), require_all=True),
            model=self._session_manager.model,
            context_tokens=session.context_tokens,
            context_window=self._session_manager.context_window,
        )
        telemetry_trace_event(
            "agent.run.timing",
            active_seconds=metrics.active_duration_seconds,
            turns=metrics.turn_count,
            compactions=metrics.compaction_count,
            **{f"{stage}_seconds": seconds for stage, seconds in timing.model_dump().items()},
        )
        return metrics

    def _query_with_recovery(self) -> Response | None:
        """Request one response while escalating exhausted failures to the user."""
        self._response_target = None
        recovery = None
        yolo_retries = 0
        while True:
            self._checkpoint(steer=True)
            try:
                if recovery is None:
                    return self.query()
                with telemetry_span():
                    return self._query(recovery)
            except BackendModelNotFoundError:
                self._interaction.warning("The selected model is not available.")
                if not self._model_selection.select_fallback(self._interaction):
                    return None
            except (InstructionBudgetExceededError, ModelSelectionError) as error:
                problem = Problem.from_exception(
                    error,
                    code="agent.query_failed",
                    title="Could not prepare the request",
                    detail=(
                        "The request could not be prepared, for example because no model is "
                        "selected or applicable instructions exceed the configured budget. "
                        "Fix the underlying condition before sending another message."
                    ),
                    operation="query",
                )
                log_problem(_LOGGER, problem, error)
                self._interaction.report(problem)
                return None
            except ProblemException as error:
                log_problem(_LOGGER, error.problem, error)
                self._interaction.report(error.problem)
                return None
            except BackendError as error:
                if isinstance(error, BackendRepetitionError) and recovery is None:
                    telemetry_activity("agent.repetition_recovery", component="agent_runner")
                    self._interaction.warning(
                        "The model response was stopped after repetitive output. Retrying once...",
                    )
                    recovery = "repetition"
                    continue
                self._report_backend_error(error)
                if not error.recoverable or not self._prompt_on_recoverable_error:
                    return None
                prompt = "Retry the complete response?"
                if error.response_started:
                    prompt = "Partial output was discarded. Retry the complete response?"
                if error.retry_after is not None and error.retry_after > 0:
                    prompt = f"{prompt[:-1]} after at least {error.retry_after:g} seconds?"
                if self._permission_manager.yolo is True and yolo_retries:
                    self._permission_manager.confirmation_decision(certain=False)
                    self._session_manager.record_run_failure()
                    raise AgentRunRecoveryRequired from error
                if self._confirm(prompt, default=False) is not True:
                    self._session_manager.record_run_failure()
                    raise AgentRunRecoveryRequired from error
                if self._permission_manager.yolo is True:
                    yolo_retries += 1
                if error.retry_after is not None and error.retry_after > 0:
                    delay = min(error.retry_after, 60.0)
                    self._interaction.info(f"Retrying in {delay:g} seconds...")
                    with measure_stage(RunStage.RETRY_WAIT):
                        if self._run_control is None:
                            sleep(delay)
                        else:
                            self._run_control.wait(delay)

    async def _query_with_recovery_async(self) -> Response | None:
        """Request an asynchronous response while preserving existing recovery decisions.

        Returns:
            Response | None: Completed response, or ``None`` when recovery is declined or
                request preparation cannot continue.

        Raises:
            KeyboardInterrupt: If the configured control requests shutdown.
            RunInterrupted: If the configured control interrupts the active run.
            asyncio.CancelledError: If an async query or user interaction is cancelled.
        """
        self._response_target = None
        recovery = None
        yolo_retries = 0
        while True:
            await self._checkpoint_async(steer=True)
            try:
                if recovery is None:
                    return await self.query_async()
                with telemetry_span():
                    return await self._query_async(recovery)
            except BackendModelNotFoundError:
                self._interaction.warning("The selected model is not available.")
                if not await self._model_selection.select_fallback_async(self._interaction):
                    return None
            except (InstructionBudgetExceededError, ModelSelectionError) as error:
                problem = Problem.from_exception(
                    error,
                    code="agent.query_failed",
                    title="Could not prepare the request",
                    detail=(
                        "The request could not be prepared, for example because no model is "
                        "selected or applicable instructions exceed the configured budget. "
                        "Fix the underlying condition before sending another message."
                    ),
                    operation="query",
                )
                log_problem(_LOGGER, problem, error)
                self._interaction.report(problem)
                return None
            except ProblemException as error:
                log_problem(_LOGGER, error.problem, error)
                self._interaction.report(error.problem)
                return None
            except BackendError as error:
                if isinstance(error, BackendRepetitionError) and recovery is None:
                    telemetry_activity("agent.repetition_recovery", component="agent_runner")
                    self._interaction.warning(
                        "The model response was stopped after repetitive output. Retrying once...",
                    )
                    recovery = "repetition"
                    continue
                self._report_backend_error(error)
                if not error.recoverable or not self._prompt_on_recoverable_error:
                    return None
                prompt = "Retry the complete response?"
                if error.response_started:
                    prompt = "Partial output was discarded. Retry the complete response?"
                if error.retry_after is not None and error.retry_after > 0:
                    prompt = f"{prompt[:-1]} after at least {error.retry_after:g} seconds?"
                if self._permission_manager.yolo is True and yolo_retries:
                    self._permission_manager.confirmation_decision(certain=False)
                    await self._session_manager.record_run_failure_async()
                    raise AgentRunRecoveryRequired from error
                if await self._confirm_async(prompt, default=False) is not True:
                    await self._session_manager.record_run_failure_async()
                    raise AgentRunRecoveryRequired from error
                if self._permission_manager.yolo is True:
                    yolo_retries += 1
                if error.retry_after is not None and error.retry_after > 0:
                    delay = min(error.retry_after, 60.0)
                    self._interaction.info(f"Retrying in {delay:g} seconds...")
                    with measure_stage(RunStage.RETRY_WAIT):
                        if self._run_control is None:
                            await asyncio.sleep(delay)
                        else:
                            await self._run_control.wait_async(delay)

    def _confirm(self, prompt: str, *, default: bool) -> bool:
        """Request confirmation and exclude the wait from active elapsed time."""
        with measure_stage(RunStage.USER_WAIT):
            return self._interaction.confirm(prompt, default=default)

    async def _confirm_async(self, prompt: str, *, default: bool) -> bool:
        """Require native asynchronous confirmation without blocking the owner loop."""
        interaction = require_async_interaction(self._interaction, "agent confirmation")
        with measure_stage(RunStage.USER_WAIT):
            return await interaction.confirm_async(prompt, default=default)

    def _checkpoint(self, *, steer: bool = False) -> None:
        """Honor optional cooperative stop requests before a new execution boundary."""
        if self._run_control is not None:
            self._run_control.checkpoint()
            if steer and self._steering_pending():
                raise RunInterrupted

    async def _checkpoint_async(self, *, steer: bool = False) -> None:
        """Honor run-control state at an asynchronous execution boundary."""
        if self._run_control is not None:
            await self._run_control.checkpoint_async()
            if steer and self._steering_pending():
                raise RunInterrupted

    def _steering_pending(self) -> bool:
        """Commit to steering before stopping work at a safe boundary."""
        return self._run_control is not None and self._run_control.commit_steering() is True

    def _report_backend_error(self, error: BackendError) -> None:
        """Display a normalized backend failure and useful diagnostic identifiers."""
        problem = error.to_problem()
        log_problem(_LOGGER, problem, error)
        self._interaction.report(problem)
