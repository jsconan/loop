"""Verify the model provenance safe to include in a benchmark report."""

from datetime import UTC, datetime

import pytest

from loop.benchmark.models import BenchmarkRequest
from loop.configuration import ApplicationSettings, AppSettings, BackendSettings


@pytest.mark.parametrize(
    ("base_url", "endpoint"),
    [
        ("https://user:secret@example.test/v1?token=hidden#hidden", "https://example.test/v1"),
        ("https://[malformed", None),
        ("opaque:secret", None),
        ("//user:secret@example.test/v1", None),
    ],
)
def test_report_header_excludes_url_credentials_and_rejects_malformed_endpoints(base_url, endpoint):
    """Keep enough provenance to identify the run without copying URL credentials."""
    request = BenchmarkRequest(
        settings=ApplicationSettings(
            backend=BackendSettings(base_url=base_url),
            app=AppSettings(model="team/model", stream=False, reasoning_effort="low"),
        ),
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert request.report_header() == {
        "endpoint": endpoint,
        "model": "team/model",
        "reasoning_effort": "low",
        "started_at": "2026-01-01T00:00:00+00:00",
        "streaming": False,
    }
