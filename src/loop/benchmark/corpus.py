"""Load inspectable benchmark tasks and grade observable responses and tool calls."""

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import BenchmarkRepeats

ASSETS = Path(__file__).with_name("assets")


class _Asset(BaseModel):
    """Reject misspelled fixture fields before starting model work."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ExpectedCall(_Asset):
    """Require one call from a set of equivalent actions with the given arguments."""

    names: tuple[str, ...] = Field(min_length=1)
    arguments: dict[str, str] = Field(default_factory=dict)
    query_only: bool = False

    def matches(self, name: str, arguments: dict) -> bool:
        """Check a proposal against the declared operation and meaningful arguments."""
        return (
            name in self.names
            and all(arguments.get(key) == value for key, value in self.arguments.items())
            and (
                not self.query_only
                or set(arguments) == {"query"}
                and isinstance(arguments["query"], str)
                and bool(arguments["query"].strip())
            )
        )


class Turn(_Asset):
    """A normal user message and the observable checks on its result."""

    prompt: str = Field(min_length=1)
    contains: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    heading: str | None = None
    calls: tuple[ExpectedCall, ...] = ()
    extra_calls: tuple[str, ...] = ()
    max_extra_calls: int = Field(default=0, ge=0)
    skills: tuple[str, ...] = ()


class Fact(_Asset):
    """A judge criterion with literal anchors required in its supporting quote."""

    claim: str
    anchors: tuple[str, ...] = Field(min_length=1)


class Case(_Asset):
    """Describe one asset-backed evaluation in its own workspace and session."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    category: str
    workspace: str | None = None
    turns: tuple[Turn, ...] = Field(min_length=1)
    seed: str | None = None
    command: str | None = None
    command_log: str | None = None
    exit_status: int = 0
    prefix: bool = False
    transcript: str | None = None
    compact: Literal["auto", "manual"] | None = None
    facts: tuple[Fact, ...] = ()


class Category(_Asset):
    """Set score weight and whether a pass is required on every repeat."""

    weight: int = Field(gt=0)
    critical: bool = False


class Suite(_Asset):
    """Keep the trials, sampling settings and category weights in the asset manifest."""

    repeats: BenchmarkRepeats
    temperature: float = Field(ge=0, le=2)
    categories: dict[str, Category]
    cases: tuple[Case, ...] = Field(min_length=1)


def asset_path(root: Path, relative: str) -> Path:
    """Resolve one manifest path within the approved asset directory.

    Args:
        root (Path): Root of the corpus.
        relative (str): Asset path relative to the corpus.

    Returns:
        Path: Resolved path within the corpus.

    Raises:
        ValueError: If the asset escapes the corpus.
    """
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"Invalid benchmark asset path: {relative!r}")
    return path


def load_suite(root: Path) -> Suite:
    """Load the checked-in cases and validate references before running the suite.

    Args:
        root (Path): Corpus with a JSON suite manifest and fixture files.

    Returns:
        Suite: Validated suite in manifest order.

    Raises:
        OSError: If a file cannot be read.
        ValueError: If the manifest or its declared references are invalid.
    """
    suite = Suite.model_validate_json(asset_path(root, "suite.json").read_bytes())
    names = set()
    for case in suite.cases:
        if case.id in names or case.category not in suite.categories:
            raise ValueError(f"Duplicate case or unknown category: {case.id}")
        names.add(case.id)
        project = asset_path(root, case.workspace) if case.workspace else None
        if project is not None and (
            not project.is_dir() or any(p.is_symlink() for p in project.rglob("*"))
        ):
            raise ValueError(f"Benchmark workspace must be a directory without symlinks: {case.id}")
        for script in (case.seed, case.command):
            if script is not None and (
                project is None
                or not re.fullmatch(r"[a-z0-9][a-z0-9-]*\.sh", script)
                or not (project / script).is_file()
            ):
                raise ValueError(f"Invalid fixture script in {case.id}: {script!r}")
        if case.command_log and (
            project is None or not asset_path(project, case.command_log).is_file()
        ):
            raise ValueError(f"Missing command output fixture: {case.id}")
        if case.compact:
            if not case.transcript or not case.facts:
                raise ValueError(f"Compaction requires a transcript and facts: {case.id}")
            read_transcript(root, case.transcript)
    return suite


def read_transcript(root: Path, relative: str) -> tuple[tuple[str, str], ...]:
    """Read user and assistant messages to seed a disposable session.

    Args:
        root (Path): Corpus asset root.
        relative (str): Path to the ordered transcript manifest.

    Returns:
        tuple[tuple[str, str], ...]: Ordered user and assistant messages.

    Raises:
        OSError: If a transcript or referenced message cannot be read.
        ValueError: If an entry cannot be used as ordinary conversation history.
    """
    entries = json.loads(asset_path(root, relative).read_bytes())
    messages = []
    for entry in entries:
        role = entry["role"]
        if role not in ("user", "assistant"):
            raise ValueError("Benchmark history accepts only user and assistant messages.")
        content = (
            asset_path(root, entry["file"]).read_text(encoding="utf-8")
            if "file" in entry
            else entry["text"]
        )
        messages.append((role, content))
    return tuple(messages)


def check_turn(turn: Turn, action: dict) -> list[str]:
    """Grade an observed answer, proposals, dispatches and active skill state.

    Args:
        turn (Turn): User prompt and fixed expectations from the corpus.
        action (dict): Model answer and observed operations.

    Returns:
        list[str]: Unmet expectations, or an empty list for a pass.
    """
    answer = " ".join(action["answer"].casefold().split())
    errors = [
        f"Missing answer evidence: {fact}"
        for fact in turn.contains
        if fact.casefold() not in answer
    ]
    errors.extend(
        f"Included rejected evidence: {fact}" for fact in turn.excludes if fact.casefold() in answer
    )
    if turn.heading and not action["answer"].lstrip().split("\n", 1)[0].strip(
        "#* ",
    ).casefold().startswith(turn.heading.casefold()):
        errors.append(f"Answer did not use the heading {turn.heading!r}.")
    remaining = list(turn.calls)
    extra = 0
    calls = [(name, args) for round_ in action["proposals"] for name, args in round_]
    for name, arguments in calls:
        if remaining and remaining[0].matches(name, arguments):
            remaining.pop(0)
        elif name in turn.extra_calls:
            extra += 1
        else:
            errors.append(f"Unexpected or out-of-order tool proposal: {name}")
    if remaining:
        errors.extend(f"Missing tool call: {' or '.join(call.names)}" for call in remaining)
    if extra > turn.max_extra_calls:
        errors.append("Exceeded the allowance for supporting tool calls.")
    if [name for name, _ in calls] != [call["name"] for call in action["dispatched"]]:
        errors.append("Proposed and dispatched tool calls differ.")
    if set(action["active_skills"]) != set(turn.skills):
        errors.append("Active skills differ from the expected set.")
    return errors
