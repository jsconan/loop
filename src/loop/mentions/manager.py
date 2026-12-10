"""Coordinate independently injected mention handlers."""

from collections.abc import Iterable

from ..completion import CompletionAdapter
from ..models import ContextReference
from .handlers import MentionHandler
from .models import Mention
from .parser import parse_mentions


class MentionManager:
    """Parse and dispatch unique mention targets through an injected handler registry.

    Args:
        handlers (Iterable[MentionHandler]): Independently owned mention capabilities. Their
            markers are fixed at registration and must be unique. At most one handler may
            accept ordinary Markdown links.

    Raises:
        ValueError: If handlers declare duplicate markers or multiple Markdown-link owners.
    """

    _handlers: dict[str, MentionHandler]
    _link_marker: str | None
    _fragment_markers: frozenset[str]

    def __init__(self, handlers: Iterable[MentionHandler] = ()) -> None:
        registered = tuple(handlers)
        self._handlers = {handler.marker: handler for handler in registered}
        if len(self._handlers) != len(registered):
            raise ValueError("Mention handler markers must be unique.")
        link_markers = tuple(
            marker for marker, handler in self._handlers.items() if handler.accepts_markdown_links
        )
        if len(link_markers) > 1:
            raise ValueError("Only one mention handler may accept ordinary Markdown links.")
        self._link_marker = link_markers[0] if link_markers else None
        self._fragment_markers = frozenset(
            marker for marker, handler in self._handlers.items() if handler.accepts_path_fragments
        )

    @property
    def markers(self) -> frozenset[str]:
        """Return the markers reserved by the registered mention handlers.

        Returns:
            frozenset[str]: Marker characters accepted by this registry.
        """
        return frozenset(self._handlers)

    @property
    def completion_adapters(self) -> tuple[CompletionAdapter, ...]:
        """Return completion adapters declared by registered handlers.

        Returns:
            tuple[CompletionAdapter, ...]: Injected mention completion capabilities.
        """
        return tuple(handler.completion_adapter for handler in self._handlers.values())

    def resolve(self, content: str) -> tuple[ContextReference, ...]:
        """Resolve one user message through every matching handler.

        Args:
            content (str): Submitted user text.

        Returns:
            tuple[ContextReference, ...]: Context produced by all uniquely mentioned capabilities.

        Raises:
            OSError: A handler cannot read its referenced resource.
            UnicodeError: Referenced content is not valid UTF-8.
            ValueError: A handler rejects a mention or cannot complete its operation.
        """
        mentions = parse_mentions(
            content,
            {marker: handler.candidates() for marker, handler in self._handlers.items()},
            optional_link_marker=self._link_marker,
            fragment_markers=self._fragment_markers,
        )
        references = []
        for marker, handler in self._handlers.items():
            required, optional = self._values_for(marker, mentions)
            if required:
                references.extend(handler.resolve(required))
            if optional:
                references.extend(handler.resolve_optional(optional))
        return tuple(references)

    async def resolve_async(self, content: str) -> tuple[ContextReference, ...]:
        """Resolve mentions while awaiting handlers that isolate blocking leaf reads.

        Args:
            content (str): Submitted user text.

        Returns:
            tuple[ContextReference, ...]: Context produced by all uniquely mentioned capabilities.

        Raises:
            OSError: A handler cannot read its referenced resource.
            UnicodeError: Referenced content is not valid UTF-8.
            ValueError: A handler rejects a mention or cannot complete its operation.
            asyncio.CancelledError: The awaiting task is cancelled.
        """
        candidates = {}
        for marker, handler in self._handlers.items():
            candidates[marker] = await handler.candidates_async()
        mentions = parse_mentions(
            content,
            candidates,
            optional_link_marker=self._link_marker,
            fragment_markers=self._fragment_markers,
        )
        references = []
        for marker, handler in self._handlers.items():
            required, optional = self._values_for(marker, mentions)
            if required:
                references.extend(await handler.resolve_async(required))
            if optional:
                references.extend(await handler.resolve_optional_async(optional))
        return tuple(references)

    @staticmethod
    def _values_for(
        marker: str,
        mentions: tuple[Mention, ...],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return unique required and optional values for a registered marker."""
        required = dict.fromkeys(
            mention.value for mention in mentions if mention.marker == marker and mention.required
        )
        optional = dict.fromkeys(
            mention.value
            for mention in mentions
            if mention.marker == marker and not mention.required and mention.value not in required
        )
        return tuple(required), tuple(optional)
