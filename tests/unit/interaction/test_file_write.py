"""Verify error handling for shared user output destinations."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from loop.interaction import ConsoleInteraction, write_user_file_async


def test_numbered_copy_propagates_unexpected_filesystem_errors(tmp_path, monkeypatch):
    """An inaccessible numbered candidate is reported as an error without another write."""
    destination = tmp_path / "report.md"
    destination.write_text("original", encoding="utf-8")
    inaccessible = tmp_path / "report-1.md"
    original_lstat = Path.lstat

    def lstat(path):
        """Model a permission failure while checking the numbered candidate."""
        if path == inaccessible:
            raise PermissionError("Cannot inspect the numbered output path.")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async.return_value = "numbered"
    write = AsyncMock(side_effect=FileExistsError("Output exists."))

    with pytest.raises(PermissionError, match="Cannot inspect the numbered output path"):
        asyncio.run(write_user_file_async(interaction, destination, write))

    write.assert_awaited_once_with(destination.resolve(), False)
    interaction.prompt_async.assert_awaited_once()
    assert destination.read_text(encoding="utf-8") == "original"
