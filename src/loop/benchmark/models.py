"""Define the bounded launch settings and public provenance of an assessment."""

from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, BaseModel, Field

from ..configuration import ApplicationSettings

REPEAT_COUNTS = range(1, 11)
BenchmarkFormat = Literal["markdown", "json"]
REPORT_EXTENSIONS: dict[str, BenchmarkFormat] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
}
type BenchmarkRepeats = Annotated[
    int,
    Field(strict=True, ge=REPEAT_COUNTS.start, le=REPEAT_COUNTS[-1]),
]


class BenchmarkRequest(BaseModel):
    """Carry one isolated benchmark launch across the worker boundary.

    Args:
        settings (ApplicationSettings): Effective model and runtime configuration.
        started_at (AwareDatetime): Time when the benchmark was requested.
        repeats (BenchmarkRepeats | None): Occurrences per case, or the asset default.
    """

    settings: ApplicationSettings
    started_at: AwareDatetime
    repeats: BenchmarkRepeats | None = None

    def report_header(self) -> dict:
        """Describe the requested model configuration using public fields.

        Returns:
            dict: Selected model, service endpoint, generation settings, and run time.
        """
        try:
            url = urlsplit(self.settings.backend.base_url)
            authority = url.netloc.rsplit("@", 1)[-1]
            endpoint = f"{url.scheme}://{authority}{url.path}" if url.scheme and authority else None
        except ValueError:
            endpoint = None
        return {
            "model": self.settings.app.model,
            "endpoint": endpoint,
            "reasoning_effort": self.settings.app.reasoning_effort,
            "streaming": self.settings.app.stream,
            "started_at": self.started_at.isoformat(),
        }


def report_model_label(report: dict) -> str:
    """Choose the model label for a benchmark score and automatic report name.

    Args:
        report (dict): Completed or incomplete assessment with its observations.

    Returns:
        str: The sole tested model reported by the provider or a label for multiple or
            unreported models.
    """
    tested = report.get("model_identity", {}).get("tested_models", [])
    if len(tested) > 1:
        return "multiple models"
    return tested[0] if tested else "model unreported"
