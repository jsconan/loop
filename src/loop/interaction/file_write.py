"""Resolve output file collisions for user-initiated writes."""

from collections.abc import Awaitable, Callable, Iterator
from errno import ENAMETOOLONG
from pathlib import Path
from typing import Any

from ..utils import ChoiceLabel, run_in_worker_async
from .interaction import Interaction, prompt_with_context_async

_MAX_NUMBERED_COPIES = 100


async def write_user_file_async[Result](
    interaction: Interaction,
    destination: Path,
    write: Callable[[Path, bool], Awaitable[Result]],
    *,
    overwrite: bool = False,
    directory: Path | None = None,
    run_blocking: Callable[..., Awaitable[Any]] = run_in_worker_async,
) -> tuple[Path, Result] | None:
    """Write a user-selected file, resolving collisions through the input owner.

    Args:
        interaction (Interaction): Owner of the destination prompts.
        destination (Path): Initial output path.
        write (Callable[[Path, bool], Awaitable[Result]]): Validate and write one candidate.
            With replacement disabled, publish exclusively and raise ``FileExistsError`` for a
            collision. With replacement enabled, retain all destination-specific protections.
        overwrite (bool): Whether the user already authorized replacing the initial destination.
        directory (Path | None): Base for relative names. Defaults to the current directory.
        run_blocking (Callable[..., Awaitable[Any]]): Worker for path resolution and collision
            checks.

    Returns:
        tuple[Path, Result] | None: The published path and writer result, or None on cancellation.

    Raises:
        OSError: If writing fails or an authorized replacement still collides.
        ValueError: If a destination is invalid.
        ProblemException: If a collision requires input but the async input owner is unavailable.
        asyncio.CancelledError: If the owning command is cancelled.
    """
    directory = Path.cwd() if directory is None else directory
    target = await run_blocking(_destination, directory, destination)
    numbered = None
    while True:
        if numbered is not None:
            candidate = await run_blocking(next, numbered, None)
            if candidate is None:
                numbered = None
                candidate = await _choose_path_async(
                    interaction,
                    notice="No numbered output path is available.",
                )
                if candidate is None:
                    return None
                candidate = await run_blocking(_destination, directory, candidate)
            target = candidate
        try:
            return target, await write(target, overwrite)
        except FileExistsError:
            if overwrite:
                raise
            existing = await run_blocking(_destination_identity, target)
            if existing is None:
                raise
            if numbered is not None:
                continue

        action = await prompt_with_context_async(
            interaction,
            "Replace the existing file?",
            intro=f"Destination already exists: {target}",
            choices={
                "cancel": "No",
                "replace": "Yes",
                "numbered": ChoiceLabel("Save a numbered copy", "Numbered copy"),
                "path": ChoiceLabel("Choose a different path", "New path"),
            },
            index={"cancel": "N", "replace": "Y", "numbered": "A", "path": "P"},
            default="cancel",
            operation="output destination",
            recorded_question=f"Replace the existing file at '{target}'?",
        )
        if action == "replace":
            overwrite = await run_blocking(_destination_identity, target) == existing
            if not overwrite:
                interaction.warning("The destination changed during review.")
        elif action == "numbered":
            numbered = _numbered_destinations(target)
        elif action == "path":
            path = await _choose_path_async(interaction)
            if path is None:
                return None
            target = await run_blocking(_destination, directory, path)
        else:
            return None


async def _choose_path_async(interaction: Interaction, *, notice: str = "") -> Path | None:
    """Read an alternate destination without inheriting overwrite consent."""
    intro = "Press Ctrl+C or Enter on an empty line to cancel."
    if notice:
        intro = f"{notice}\n{intro}"
    path = await prompt_with_context_async(
        interaction,
        "New output path:",
        intro=intro,
        operation="output destination",
        default="",
    )
    return Path(path) if isinstance(path, str) and path.strip() else None


def _destination(directory: Path, path: Path) -> Path:
    """Resolve the parent while treating an existing symlink as a destination entry."""
    path = directory / path.expanduser()
    return path.parent.resolve() / path.name


def _destination_identity(path: Path) -> tuple[int, int, int] | None:
    """Identify the current destination entry without following a symbolic link."""
    try:
        status = path.lstat()
    except FileNotFoundError:
        return None
    return status.st_dev, status.st_ino, status.st_ctime_ns


def _numbered_destinations(path: Path) -> Iterator[Path]:
    """Find free siblings without following occupied symbolic links."""
    for number in range(1, _MAX_NUMBERED_COPIES + 1):
        candidate = path.with_name(f"{path.stem}-{number}{path.suffix}")
        try:
            candidate.lstat()
        except FileNotFoundError:
            yield candidate
        except OSError as error:
            if error.errno == ENAMETOOLONG:
                return
            raise
