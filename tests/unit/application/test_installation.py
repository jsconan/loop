"""Verify installation status from portable Python distribution metadata."""

from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock

from loop.application import installation


def test_installation_reports_distribution_metadata(monkeypatch):
    """A distribution supplies the version and installed state."""
    version = Mock(return_value="1.2.3")
    monkeypatch.setattr(installation, "version", version)

    installed = installation.Installation.discover()

    assert installed.version == "1.2.3"
    assert installed.state == "installed distribution"
    version.assert_called_once_with("loop")


def test_installation_reports_a_source_checkout_without_distribution_metadata(monkeypatch):
    """The CLI can also run without installed distribution metadata."""
    monkeypatch.setattr(installation, "version", Mock(side_effect=PackageNotFoundError))

    installed = installation.Installation.discover()

    assert installed.version == "development"
    assert installed.state == "source checkout"
