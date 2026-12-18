"""Select canonical opening, middle, and recent context before compaction."""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cache
from typing import Self

from ..backend import estimate_context
from ..models import ConversationItem, Message, ModelContextItem, Reasoning, ToolCall, ToolResult
from ..session import CompactionCoverage, Session

_OPENING_TOKENS = 1024
_RECENT_COMPLETE_TURNS = 4
_RECENT_CONTEXT_TOKENS = 20_000


class CompactionLimitError(ValueError):
    """Report history that cannot be compacted safely within the available context."""


@dataclass(frozen=True)
class RetainedContext:
    """Capture a compactable range and canonical references to retained history.

    Args:
        end (int): Exclusive history frontier at capture.
        coverage (CompactionCoverage): Cut and ordered retained indices.
        replay_end (int | None): Last dispatched history boundary when it contains complete
            tool rounds.
        active_request (range): Canonical indices of the consecutive user messages kept together.
    """

    end: int
    coverage: CompactionCoverage
    replay_end: int | None = None
    active_request: range = range(0)

    @property
    def middle(self) -> tuple[int, ...]:
        """Return the eligible canonical indices before the cut.

        Returns:
            tuple[int, ...]: Older indices not retained in the opening or tail.
        """
        retained = set(self.coverage.opening) | set(self.coverage.tail)
        return tuple(index for index in range(self.coverage.cut) if index not in retained)

    @classmethod
    def candidates(
        cls,
        session: Session,
        budget: int | None,
        *,
        replay_end: int | None = None,
        discarded_coverage: CompactionCoverage | None = None,
    ) -> tuple[Self, ...]:
        """Plan shorter tails while retaining the current request and unfinished rounds.

        Args:
            session (Session): Canonical history and run state to capture.
            budget (int | None): Estimated space for retained items. None selects the smallest
                legal tail for provider measurement.
            replay_end (int | None): End of the last dispatched history to check for replay.
            discarded_coverage (CompactionCoverage | None): Coverage of a reusable empty checkpoint.

        Returns:
            tuple[Self, ...]: Layouts at the captured frontier, longest tail first.

        Raises:
            CompactionLimitError: The unfinished turn cannot fit even at a tool-round boundary.
        """
        messages = session.messages
        end = len(messages)
        users = [
            index
            for index, item in enumerate(messages)
            if _user_message(item) and (index == 0 or not _user_message(messages[index - 1]))
        ]

        @cache
        def cost(index: int) -> int:
            """Estimate only messages considered for retention."""
            return estimate_context((messages[index],))

        legal = _complete_boundaries(messages)
        minimum_cut = discarded_coverage.cut if discarded_coverage is not None else 0
        if minimum_cut not in legal:
            raise CompactionLimitError(
                "Prior checkpoint coverage crosses an unfinished tool round.",
            )
        replay_end = replay_end if replay_end in legal else None
        active_start = _active_start(session, users)
        active_request = range(0)
        completed_rounds = []
        cut = max(legal)
        pinned = ()
        remaining = budget or 0
        if active_start is not None:
            user_end = active_start + 1
            while user_end < end and _user_message(messages[user_end]):
                user_end += 1
            active_request = range(active_start, user_end)
            completed_rounds = [
                index
                for index in range(user_end, end + 1)
                if index > minimum_cut
                and index in legal
                and isinstance(messages[index - 1], ToolResult)
            ]
            cut, remaining = _retain_active(
                end,
                cost,
                legal,
                active_request,
                completed_rounds,
                budget,
                minimum_cut,
            )
            pinned = tuple(range(active_start, min(user_end, cut)))

        if budget is None:
            coverage = CompactionCoverage(cut=cut, opening=(), tail=(*pinned, *range(cut, end)))
            return (cls(end, coverage, replay_end, active_request),)

        opening = []
        opening_budget = min(_OPENING_TOKENS, max(0, remaining))
        previously_retained = (
            set(discarded_coverage.opening) | set(discarded_coverage.tail)
            if discarded_coverage is not None
            else set()
        )
        if users:
            for index in range(users[0], cut):
                if not _user_message(messages[index]):
                    break
                if index in pinned or (index < minimum_cut and index not in previously_retained):
                    continue
                tokens = cost(index)
                if tokens > opening_budget:
                    break
                opening.append(index)
                opening_budget -= tokens
                remaining -= tokens

        recent = [index for index in users if minimum_cut <= index < cut and index != active_start]
        retained_opening = set(opening)
        recent_budget = min(remaining, _RECENT_CONTEXT_TOKENS)
        cuts = [cut]
        for start in reversed(recent[-_RECENT_COMPLETE_TURNS:]):
            if start not in legal:
                continue
            if active_start is not None and cut > active_start:
                break
            turn_cost = sum(
                cost(index) for index in range(start, cut) if index not in retained_opening
            )
            if turn_cost > recent_budget:
                break
            recent_budget -= turn_cost
            cut = start
            cuts.append(cut)
        layouts = [(cut, pinned) for cut in reversed(cuts)]
        if completed_rounds and completed_rounds[-1] > cuts[0]:
            # A provider count can reject the locally fitting active tail after dropping old turns.
            layouts.append((completed_rounds[-1], tuple(active_request)))
        return tuple(
            cls(
                end=end,
                replay_end=replay_end,
                active_request=active_request,
                coverage=CompactionCoverage(
                    cut=cut,
                    opening=tuple(index for index in opening if index < cut),
                    tail=(*pinned, *range(cut, end)),
                ),
            )
            for cut, pinned in layouts
        )


@dataclass(slots=True)
class PortableBatch:
    """Hold history for a summary request that can be split if the prepared input is too large.

    Args:
        items (list[ConversationItem]): Ordered, complete messages and tool rounds.
    """

    items: list[ConversationItem]
    _replacement: tuple[list[ConversationItem], list[ConversationItem]] | None = field(
        default=None,
        init=False,
    )

    def split(self) -> bool:
        """Retry this batch at a complete boundary that balances estimated input size.

        Returns:
            bool: Whether the batch can be divided without splitting a tool round.
        """
        size = len(self.items)
        cuts = sorted(_complete_boundaries(self.items) - {0, size})
        cut = _balanced_boundary(self.items, [*cuts, size])
        if cut is None:
            return False
        self._replacement = self.items[:cut], self.items[cut:]
        return True

    @classmethod
    def _attempts(cls, items: list[ConversationItem]) -> Iterable[Self]:
        """Yield the batch and process its requested splits in history order."""
        pending = [items]
        while pending:
            batch = cls(pending.pop())
            yield batch
            if batch._replacement is not None:
                pending.extend(reversed(batch._replacement))


def portable_batches(
    items: Iterable[ConversationItem],
    budget: int,
    *,
    summary_tokens: Callable[[], int],
    split_full: bool = False,
) -> Iterable[PortableBatch]:
    """Batch semantic history without dividing a completed tool round.

    Args:
        items (Iterable[ConversationItem]): Canonical middle history.
        budget (int): Estimated context target used to pack portable summary requests.
        summary_tokens (Callable[[], int]): Estimated cost of the rolling summary before each
            batch, after the caller has processed the previous batch.
        split_full (bool): Separate a request already known to exceed the provider's limit.

    Yields:
        PortableBatch: A candidate batch or requested split for backend validation.

    Raises:
        CompactionLimitError: If a tool round is unresolved or a rejected request is indivisible.
    """
    messages = list(items)
    boundaries = _complete_boundaries(messages)
    if len(messages) not in boundaries:
        raise CompactionLimitError("An unresolved tool round cannot be summarized.")
    ends = sorted(boundaries - {0})
    split_at = _balanced_boundary(messages, ends) if split_full else None
    if split_full and split_at is None:
        raise CompactionLimitError("A historical tool round or message exceeds the summary limit.")
    batch = []
    cost = 0
    available = budget - summary_tokens()
    start = 0
    for end in ends:
        group = messages[start:end]
        group_cost = estimate_context(group)
        if batch and (start == split_at or cost + group_cost > available):
            yield from PortableBatch._attempts(batch)
            batch = []
            cost = 0
            available = budget - summary_tokens()
        # A complete round can exceed the planning target. The backend checks its actual input.
        batch.extend(group)
        cost += group_cost
        start = end
    if batch:
        yield from PortableBatch._attempts(batch)


def _balanced_boundary(messages: list[ConversationItem], boundaries: list[int]) -> int | None:
    """Choose the complete boundary closest to half the estimated context size."""
    if len(boundaries) < 2:
        return None
    costs = {}
    total = start = 0
    for end in boundaries:
        total += estimate_context(messages[start:end])
        costs[end] = total
        start = end
    return min(boundaries[:-1], key=lambda end: abs(2 * costs[end] - total))


def _user_message(item: ConversationItem) -> bool:
    """Identify new user text, including consecutive additions to an opening."""
    return isinstance(item, Message) and item.role == "user"


def _active_start(session: Session, users: list[int]) -> int | None:
    """Find the latest actual request from the session's current execution state."""
    if not users:
        return None
    if session.active_run is not None:
        return users[-1]
    recovery = session.recovery_state()
    if recovery is not None and recovery.action != "finalize_run":
        return users[-1]
    return None


def retained_replay_end(items: list[ModelContextItem], start: int) -> int:
    """Keep the retained prefix up to the last complete round before protected data.

    Args:
        items (list[ModelContextItem]): Projected prefix ending at a complete tool boundary.
        start (int): Complete boundary between summary history and optional retained items.

    Returns:
        int: Exclusive end of the prefix that can be sent for summarization.
    """
    for index in range(start, len(items)):
        item = items[index]
        if (isinstance(item, Message) and item.context) or (
            isinstance(item, Reasoning) and item.encrypted_content is not None
        ):
            return start + max(_complete_boundaries(items[start:index]))
    return len(items)


def _complete_boundaries(messages: Iterable[ModelContextItem]) -> set[int]:
    """Find boundaries that cannot separate a call occurrence from its result."""
    pending: Counter[str] = Counter()
    boundaries = {0}
    for index, item in enumerate(messages):
        if isinstance(item, ToolCall):
            pending[item.call_id] += 1
        elif isinstance(item, ToolResult) and pending[item.call_id]:
            pending[item.call_id] -= 1
            if not pending[item.call_id]:
                del pending[item.call_id]
        if not pending:
            boundaries.add(index + 1)
    return boundaries


def _retain_active(
    end: int,
    cost: Callable[[int], int],
    boundaries: set[int],
    request: range,
    completed_rounds: list[int],
    budget: int | None,
    minimum_cut: int,
) -> tuple[int, int]:
    """Keep the active request and its latest evidence within the available context."""
    cut = max(minimum_cut, max(boundary for boundary in boundaries if boundary <= request.start))
    if budget is None:
        return (completed_rounds[-1] if completed_rounds else cut), 0
    total = sum(cost(index) for index in range(cut, end)) + sum(
        cost(index) for index in range(request.start, min(request.stop, cut))
    )
    pin_cost = sum(cost(index) for index in request)
    target = min(budget, pin_cost + _RECENT_CONTEXT_TOKENS)
    # Keep the latest completed round when it fits. With only one round, this keeps the whole turn.
    latest_round_start = completed_rounds[-2] if len(completed_rounds) > 1 else cut
    if total <= budget and (total <= target or latest_round_start == cut):
        return cut, budget - total
    start = max(cut, request.stop)
    tail_cost = total - pin_cost - sum(cost(index) for index in range(cut, request.start))
    for boundary in completed_rounds:
        tail_cost -= sum(cost(index) for index in range(start, boundary))
        required = pin_cost + tail_cost
        if required <= budget and (required <= target or boundary >= latest_round_start):
            return boundary, budget - required
        start = boundary
    raise CompactionLimitError("The active request and its tool round exceed the context limit.")
