"""Select canonical opening, middle, and recent context before compaction."""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from typing import Self

from ..backend import estimate_context
from ..models import ConversationItem, Message, ToolCall, ToolResult
from ..session import CompactionCoverage, Session

_OPENING_TOKENS = 1024
_RECENT_COMPLETE_TURNS = 4


class CompactionLimitError(ValueError):
    """Report history that cannot be compacted safely within the available context."""


@dataclass(frozen=True)
class RetainedContext:
    """Capture a compactable range and canonical references to retained history.

    Args:
        end (int): Exclusive history frontier at capture.
        coverage (CompactionCoverage): Cut and ordered retained indices.
    """

    end: int
    coverage: CompactionCoverage

    @property
    def middle(self) -> tuple[int, ...]:
        """Return the eligible canonical indices before the cut.

        Returns:
            tuple[int, ...]: Older indices not retained in the opening or tail.
        """
        retained = set(self.coverage.opening) | set(self.coverage.tail)
        return tuple(index for index in range(self.coverage.cut) if index not in retained)

    @classmethod
    def candidates(cls, session: Session, budget: int) -> tuple[Self, ...]:
        """Plan shorter tails while retaining the current request and unfinished rounds.

        Args:
            session (Session): Canonical history and run state to capture.
            budget (int): Portion of the generation context available for retained items.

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
        active_start = _active_start(session, users)
        active_request = range(0)
        completed_rounds = []
        cut = end
        pinned = ()
        remaining = budget
        if active_start is not None:
            user_end = active_start + 1
            while user_end < end and _user_message(messages[user_end]):
                user_end += 1
            active_request = range(active_start, user_end)
            completed_rounds = [
                index
                for index in range(user_end, end + 1)
                if index in legal and isinstance(messages[index - 1], ToolResult)
            ]
            cut, remaining = _retain_active(
                end,
                cost,
                legal,
                active_request,
                completed_rounds,
                budget,
            )
            if cut > active_start:
                pinned = tuple(active_request)

        opening = []
        opening_budget = min(_OPENING_TOKENS, max(0, remaining))
        if users:
            for index in range(users[0], cut):
                if not _user_message(messages[index]):
                    break
                if index in pinned:
                    continue
                tokens = cost(index)
                if tokens > opening_budget:
                    break
                opening.append(index)
                opening_budget -= tokens
                remaining -= tokens

        recent = [index for index in users if index < cut and index != active_start]
        retained_opening = set(opening)
        cuts = [cut]
        for start in reversed(recent[-_RECENT_COMPLETE_TURNS:]):
            if start not in legal:
                continue
            if active_start is not None and cut > active_start:
                break
            turn_cost = sum(
                cost(index) for index in range(start, cut) if index not in retained_opening
            )
            if turn_cost > remaining:
                break
            remaining -= turn_cost
            cut = start
            cuts.append(cut)
        layouts = [(cut, pinned) for cut in reversed(cuts)]
        if completed_rounds and completed_rounds[-1] > cuts[0]:
            # A provider count can reject the locally fitting active tail after dropping old turns.
            layouts.append((completed_rounds[-1], tuple(active_request)))
        return tuple(
            cls(
                end=end,
                coverage=CompactionCoverage(
                    cut=cut,
                    opening=tuple(index for index in opening if index < cut),
                    tail=(*pinned, *range(cut, end)),
                ),
            )
            for cut, pinned in layouts
        )


def portable_batches(
    items: Iterable[ConversationItem],
    budget: int,
) -> Iterable[list[ConversationItem]]:
    """Batch semantic history without dividing a completed tool round.

    Args:
        items (Iterable[ConversationItem]): Canonical middle history.
        budget (int): Allowed estimated context per portable summary request.

    Yields:
        list[ConversationItem]: One bounded batch.

    Raises:
        CompactionLimitError: An indivisible item or unresolved round prevents summarization.
    """
    messages = list(items)
    boundaries = _complete_boundaries(messages)
    batch = []
    cost = 0
    start = 0
    for end in sorted(boundaries - {0}):
        group = messages[start:end]
        group_cost = estimate_context(group)
        if group_cost > budget:
            raise CompactionLimitError(
                "A historical tool round or message exceeds the summary limit.",
            )
        if batch and cost + group_cost > budget:
            yield batch
            batch = []
            cost = 0
        batch.extend(group)
        cost += group_cost
        start = end
    if start < len(messages):
        raise CompactionLimitError("An unresolved tool round cannot be summarized.")
    if batch:
        yield batch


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


def _complete_boundaries(messages: list[ConversationItem]) -> set[int]:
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
    budget: int,
) -> tuple[int, int]:
    """Retain an unfinished turn or split it at a completed parallel tool round."""
    cut = max(boundary for boundary in boundaries if boundary <= request.start)
    total = sum(cost(index) for index in range(cut, end))
    if total <= budget:
        return cut, budget - total
    pin_cost = sum(cost(index) for index in request)
    start = request.stop
    tail_cost = total - sum(cost(index) for index in range(cut, start))
    for boundary in completed_rounds:
        tail_cost -= sum(cost(index) for index in range(start, boundary))
        required = pin_cost + tail_cost
        if required <= budget:
            return boundary, budget - required
        start = boundary
    raise CompactionLimitError("The active request and its tool round exceed the context limit.")
