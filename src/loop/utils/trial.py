"""Keep model-visible references stable inside a disposable assessment trial."""

import json
import re
from contextvars import ContextVar
from datetime import datetime
from uuid import NAMESPACE_URL, uuid5

from .content import encode_content_cursor, parse_content_cursor
from .json import load_unique_json

_HANDLES = frozenset({"handle", "job_handle", "artifact_handle"})
_PAGES = frozenset(
    {
        "result",
        "problem",
        "metadata",
        "scratch",
        "stdout",
        "stderr",
        "terminal_output",
        "tail",
        "output_search",
        "next_tool_call",
        "new_query",
        "arguments",
    },
)
_OUTPUT = "$TMPDIR/output-"


def _output_path(path: str, bindings: dict[str, str]) -> str:
    """Translate a known output directory without normalizing or consuming its suffix."""
    if not path.startswith(_OUTPUT):
        return path
    directory, separator, suffix = path[len(_OUTPUT) :].partition("/")
    root = _OUTPUT + directory
    return bindings.get(root, root) + separator + suffix


class TrialInputs:
    """Bind stable model references to one trial's private resources.

    Keep native attempt IDs, cached artifacts, session records and diagnostic instances intact.
    Allocate labels in presentation order, using a fresh binding table even for the same case.

    Args:
        case (str): Stable case identifier within the assessment.
        started_at (datetime): Assessment start shared by all repeats.
    """

    def __init__(self, case: str, started_at: datetime) -> None:
        self.started_at = started_at
        self._case = case
        self._labels: dict[str, str] = {}
        self._originals: dict[str, str] = {}

    def _label(self, value: str, prefix: str = "") -> str:
        """Assign a stable opaque spelling without using the underlying random value."""
        if value not in self._labels:
            name = f"loop/{self._case}/{prefix}/{len(self._labels)}"
            label = prefix + uuid5(NAMESPACE_URL, name).hex
            self._labels[value] = label
            if prefix != "err_":
                self._originals[label] = value
        return self._labels[value]

    def _field(self, key: str, value: str) -> str:
        """Translate only typed metadata, never text containing a similar spelling."""
        if key in _HANDLES and re.fullmatch("[0-9a-f]{32}", value):
            return self._label(value)
        if key == "instance" and re.fullmatch("err_[0-9a-f]{32}", value):
            return self._label(value, "err_")
        if key == "output_path" and re.fullmatch(r"\$TMPDIR/output-[0-9a-f]{32}", value):
            return self._label(value, _OUTPUT)
        if key == "path":
            return _output_path(value, self._labels)
        if key in {"next_cursor", "cursor", "stdout_cursor", "stderr_cursor"}:
            try:
                handle, offset, backward = parse_content_cursor(value)
            except ValueError:
                return value
            cursor = encode_content_cursor(self._label(handle), offset, backward=backward)
            self._originals[cursor] = value
            return cursor
        return value

    def project(self, page: dict) -> bool:
        """Relabel a fresh projection of attachment, receipt or continuation metadata.

        Args:
            page (dict): Model-only copy. Content, arguments outside typed offers and evidence
                excerpts stay opaque.

        Returns:
            bool: Whether the serialized representation needs to change.
        """
        changed = False
        for key, value in page.items():
            if isinstance(value, str):
                projected = self._field(key, value)
                if projected != value:
                    page[key] = projected
                    changed = True
            elif key == "jobs" and isinstance(value, list):
                for job in value:
                    if isinstance(job, dict):
                        changed |= self.project(job)
            elif isinstance(value, dict):
                if key in _PAGES:
                    changed |= self.project(value)
                elif key == "output_handles":
                    for stream, handle in value.items():
                        if isinstance(handle, str):
                            value[stream] = self._field("handle", handle)
                            changed |= value[stream] != handle
        # A cached read keys its receipt by handle. File reads use virtual paths.
        if isinstance(versions := page.get("read_versions"), dict):
            projected_versions = {}
            for name, version in versions.items():
                path = _output_path(name, self._labels)
                projected_versions[self._labels.get(path, path)] = version
            page["read_versions"] = projected_versions
            changed |= page["read_versions"] != versions
        return changed

    def project_attachment(self, reference: dict) -> None:
        """Bind both cursors that the provider renderer generates for a split preview.

        Args:
            reference (dict): Fresh model projection of one attachment.
        """
        original = reference["handle"]
        self.project(reference)
        if "tail_start_byte" in reference:
            for key, backward in (("included_bytes", False), ("tail_start_byte", True)):
                offset = reference[key]
                cursor = encode_content_cursor(reference["handle"], offset, backward=backward)
                self._originals[cursor] = encode_content_cursor(original, offset, backward=backward)

    def output(self, original: str) -> str:
        """Project a tool envelope without mutating or reparsing its evidence text.

        Args:
            original (str): Serialized tool result after the ordinary disclosure filters.

        Returns:
            str: Projected envelope or the original text when unchanged or ambiguous.
        """
        try:
            page = load_unique_json(original, duplicate_message="Ambiguous tool output.")
        except ValueError, RecursionError:
            return original
        if isinstance(page, dict) and self.project(page):
            return json.dumps(page, ensure_ascii=original.isascii())
        return original

    def resolve(self, value: str) -> str:
        """Look up an issued reference before ordinary tool validation and authorization.

        Args:
            value (str): Model-facing handle or cursor.

        Returns:
            str: Exact local value for this trial, preserving unrecognized inputs.
        """
        return self._originals.get(value, value)

    def resolve_path(self, path: str) -> str:
        """Restore an issued output directory in a typed path before virtual resolution.

        Args:
            path (str): Validated tool path.

        Returns:
            str: Virtual spelling with the original directory and an untouched suffix.
        """
        return _output_path(path, self._originals)


TRIAL_INPUTS: ContextVar[TrialInputs | None] = ContextVar("trial_inputs", default=None)
