"""Provider-neutral evidence from an observed generation transport."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..models import ModelCallMetrics


@dataclass(frozen=True, slots=True)
class GenerationExchange:
    """Project one real exchange onto comparable prompt and tool-call evidence.

    Args:
        route (str): Credential-free transport route for this exchange.
        model (str | None): Model sent on the wire, if observable.
        succeeded (bool): Whether the provider accepted the exchange without an explicit error.
        settings (bytes): Ordered non-history request fields, including the history field marker.
        history (tuple[bytes, ...]): Canonical ordered items from the submitted prompt.
        prompt (bytes): Cache-relevant instructions, tools, settings and history for byte estimates.
        active_user (int | None): Index of the last submitted user item, if observable.
        instructions (bytes): Separate instruction field, if used by this route.
        tools (bytes): Submitted tool definitions.
        proposals (tuple[tuple[str, dict], ...]): Tools proposed before dispatch or validation.
        reported_model (str | None): Model identifier returned by the service.
        deployment_fingerprint (str | None): Identity of the served deployment, when returned.
        compaction (bool): The exchange was submitted by a compaction operation.
        compaction_metrics (ModelCallMetrics | None): Receipt for a completed compaction request.
        prefix_bytes_without_tail (int | None): Byte length of the stable prompt when the
            renderer replaces the final request-local guidance message. None keeps the full prompt.
    """

    route: str
    model: str | None
    succeeded: bool
    settings: bytes
    history: tuple[bytes, ...]
    prompt: bytes
    active_user: int | None
    instructions: bytes
    tools: bytes
    proposals: tuple[tuple[str, dict], ...] = ()
    reported_model: str | None = None
    deployment_fingerprint: str | None = None
    compaction: bool = False
    compaction_metrics: ModelCallMetrics | None = None
    prefix_bytes_without_tail: int | None = None


class GenerationTrace(Protocol):
    """Read observations and export wire evidence using the backend that owns it."""

    def __len__(self) -> int:
        """Return the number of observed exchanges."""
        ...

    def exchanges(self) -> tuple[GenerationExchange, ...]:
        """Return the comparable exchanges in submission order."""
        ...

    def save(self, directory: Path) -> None:
        """Save raw bodies and their correlation to a caller-owned private directory."""
        ...
