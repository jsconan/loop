"""Define interactive completion models and command grammar metadata."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, Self

from ..models import CommandCapability

if TYPE_CHECKING:
    from pydantic import BaseModel

_COMPLETION_ATTRIBUTE = "__completion__"


@dataclass(frozen=True)
class CompletionValue:
    """Describe one insertable completion value.

    Args:
        value (str): Text inserted into the input.
        description (str): Optional explanation displayed beside the value.
        display (str | None): Optional label displayed instead of the inserted value.
        sort_order (int | None): Optional provider-controlled order overriding relevance sorting.
        required_capabilities (frozenset[CommandCapability]): Runtime capabilities needed to show
            this candidate. Defaults to no additional requirement.
    """

    value: str
    description: str = ""
    display: str | None = None
    sort_order: int | None = None
    required_capabilities: frozenset[CommandCapability] = frozenset()


type CompletionProvider = Callable[[], Iterable[CompletionValue]]
type SchemaCompletionProvider = Callable[[tuple[str, ...]], type[BaseModel] | None]


@dataclass(frozen=True)
class CompletionProviderRegistration:
    """Associate a dynamic value provider with its grammar-facing name.

    Args:
        name (str): Name referenced by command completion grammars.
        provider (CompletionProvider): Lazy source of completion candidates.
    """

    name: str
    provider: CompletionProvider


@dataclass(frozen=True)
class SchemaCompletionProviderRegistration:
    """Associate a dynamic schema provider with its grammar-facing name.

    Args:
        name (str): Name referenced by command completion grammars.
        provider (SchemaCompletionProvider): Lazy source of argument models.
    """

    name: str
    provider: SchemaCompletionProvider


type CompletionProviderRegistrationLike = (
    CompletionProviderRegistration | SchemaCompletionProviderRegistration
)


class CompletionProvidersProvider(Protocol):
    """Provide named completion sources for one application capability."""

    def get_completion_providers(self) -> Iterable[CompletionProviderRegistrationLike]:
        """Return named completion sources contributed by this provider.

        Returns:
            Iterable[CompletionProviderRegistrationLike]: Named value and schema providers.
        """


@dataclass(frozen=True)
class CompletionMatch:
    """Describe an adapter activation at the current cursor.

    Args:
        fragment (str): Candidate fragment used for matching and ranking.
        replaced (str): Text before the cursor replaced by a selected candidate.
        prefix (str): Text prepended to each inserted and displayed candidate.
        state (object | None): Adapter-private state captured while matching.
        limit_results (bool): Whether this match uses the shared suggestion limit.
    """

    fragment: str
    replaced: str
    prefix: str = ""
    state: object | None = None
    limit_results: bool = True


@dataclass(frozen=True)
class CommandCompletion:
    """Describe one level of a shell-like command completion grammar.

    Args:
        values (tuple[CompletionValue, ...]): Static values accepted at this level.
        provider (CompletionProvider | str | None): Runtime value provider or adapter-local
            provider name for this level.
        children (Mapping[str, CommandCompletion]): Next completion level selected by a value.
        next (CommandCompletion | None): Unconditional next completion level.
        schema_provider (SchemaCompletionProvider | str | None): Runtime model provider selected
            from tokens consumed before this level.
        limit_results (bool): Whether suggestions at this level use the shared limit.
    """

    values: tuple[CompletionValue, ...] = ()
    provider: CompletionProvider | str | None = None
    children: Mapping[str, CommandCompletion] = field(default_factory=dict)
    next: CommandCompletion | None = None
    schema_provider: SchemaCompletionProvider | str | None = None
    limit_results: bool = True

    @staticmethod
    def set_completion(target: object, completion: Self) -> None:
        """Attach a completion grammar to a target object.

        Args:
            target (object): Object to which the completion grammar is attached.
            completion (CommandCompletion): Completion grammar to attach.
        """
        setattr(target, _COMPLETION_ATTRIBUTE, completion)

    @staticmethod
    def get_completion(target: object) -> CommandCompletion | None:
        """Retrieve a completion grammar from a target object.

        Args:
            target (object): Object from which the completion grammar is retrieved.

        Returns:
            CommandCompletion | None: Completion grammar attached to the target, or None if not set.
        """
        return getattr(target, _COMPLETION_ATTRIBUTE, None)


@dataclass(frozen=True)
class SchemaCompletionState:
    """Describe schema-derived completion state for one command field.

    Args:
        grammar (CommandCompletion): Completion grammar for the active field.
        prefix (str): Named-argument prefix prepended to completed values.
    """

    grammar: CommandCompletion
    prefix: str = ""
