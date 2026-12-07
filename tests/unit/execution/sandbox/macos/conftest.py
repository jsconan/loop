"""Provide portable doubles for the macOS backend's native dependencies."""

import pytest

from loop.execution.sandbox.macos import backend


@pytest.fixture
def portable_directory_inventory(monkeypatch):
    """Use ordinary directory metadata when simulating the macOS backend."""

    def fallback(_descriptor, _details) -> None:
        """Report that native bulk metadata is unavailable for this directory."""
        return

    monkeypatch.setattr(backend, "directory_inventory", lambda _deadline, _monotonic: fallback)
    monkeypatch.setattr(backend, "closing_inventory", lambda *_options: None)
