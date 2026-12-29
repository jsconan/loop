"""Tests for bounded selected-file text search utilities."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop import constants
from loop.utils import search as search_module
from loop.utils.process import ProcessCapture, ProcessCaptureStatus
from loop.utils.search import (
    StreamSearchBudget,
    ripgrep_path,
    search_text_paths,
    search_text_stream,
)


@pytest.mark.parametrize("native", [False, True])
def test_search_skips_binary_content_from_bound_descriptors(tmp_path, native):
    """Binary candidates produce no matches or native subprocess input."""
    source = tmp_path / "binary"
    source.write_bytes(b"match\0content")
    runner = Mock(side_effect=AssertionError("Binary input must not start ripgrep."))
    assert search_text_paths(
        [source],
        "match",
        root=tmp_path,
        native_runner=runner if native else None,
    ) == ([], False)
    runner.assert_not_called()


def test_search_validates_regex_when_all_selected_content_is_binary(tmp_path):
    """An invalid expression still fails when binary filtering leaves no searchable files."""
    source = tmp_path / "binary"
    source.write_bytes(b"match\0content")
    runner = Mock(side_effect=AssertionError("Binary input must not start ripgrep."))

    with pytest.raises(RuntimeError, match="regex parse error"):
        search_text_paths([source], "(", root=tmp_path, regex=True, native_runner=runner)

    runner.assert_not_called()


def test_ripgrep_path_uses_host_lookup_order(tmp_path, monkeypatch):
    """The locator preserves shell lookup order without launching the result."""
    hostile = tmp_path / "hostile"
    hostile.mkdir()
    (hostile / "rg").write_bytes(b"untrusted executable")
    (hostile / "rg").chmod(0o755)
    monkeypatch.setenv("PATH", str(hostile))

    assert ripgrep_path() == str(hostile / "rg")


def test_ripgrep_path_reports_missing_binary(monkeypatch):
    """Search falls back when fixed installation locations contain no ripgrep."""
    monkeypatch.setattr("loop.utils.search.shutil.which", lambda *_args, **_kwargs: None)
    with pytest.raises(FileNotFoundError, match="not installed"):
        ripgrep_path()


def test_stream_search_budget_requires_positive_limits():
    """Require at least one stream and room for serialized excerpts."""
    with pytest.raises(ValueError, match="at least one share"):
        StreamSearchBudget(shares=0)
    with pytest.raises(ValueError, match="positive result byte limit"):
        StreamSearchBudget(result_bytes=0)


def test_stream_search_budget_shares_scan_bytes_and_deadline(tmp_path, monkeypatch):
    """Each stream has a bounded share and subsequent scans keep the original deadline."""
    source = tmp_path / "output"
    source.write_bytes(b"line\n" * 8 + b"match\n")
    clock = Mock(return_value=0)
    monkeypatch.setattr(search_module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(search_module, "_STREAM_SCAN_BYTES", 60)
    budget = StreamSearchBudget(shares=2)

    with source.open("rb") as stream:
        first = search_text_stream(stream, "match", start_byte=0, max_results=20, budget=budget)
        clock.return_value = budget.deadline
        second = search_text_stream(stream, "match", start_byte=0, max_results=20, budget=budget)

    assert first["matches"] == [] and first["end_byte"] == 30
    assert first["truncation_reason"] == "scan_limit"
    assert second["end_byte"] == 0 and second["truncation_reason"] == "time_limit"


def test_stream_search_finds_a_literal_across_chunks_with_utf8_excerpt_boundaries(tmp_path):
    """Search matches across read boundaries and clips long excerpts to whole characters."""
    query = "item[7]"
    prefix = "𐍈" * (constants.DEFAULT_STREAM_CHUNK_SIZE // 4 - 1) + "x"
    data = (prefix + query + "y" + "𐍈" * 300).encode()
    path = tmp_path / "output"
    path.write_bytes(data)

    with path.open("rb") as stream:
        result = search_text_stream(stream, query, start_byte=0, max_results=20)

    (hit,) = result["matches"]
    assert hit["match_byte"] == len(prefix.encode())
    assert hit["text"] == data[hit["start_byte"] : hit["end_byte"]].decode()
    assert hit["start_byte"] > 0
    assert hit["end_byte"] < len(data)
    assert result["end_byte"] == len(data)
    assert result["truncated"] is False


@pytest.mark.parametrize(
    ("case", "query", "found"),
    [
        ("sensitive", "ledger", False),
        ("insensitive", "ledger", True),
        ("smart", "ledger", True),
        ("smart", "LEDGER", False),
    ],
)
def test_stream_search_preserves_source_byte_ranges_for_case_equivalent_text(
    tmp_path,
    case,
    query,
    found,
):
    """Case modes keep exact offsets across chunks, including a wider UTF-8 character."""
    prefix = b"x" * (constants.DEFAULT_STREAM_CHUNK_SIZE - 2)
    evidence = "LEDGer K\n".encode()
    path = tmp_path / "output"
    path.write_bytes(prefix + evidence)

    with path.open("rb") as stream:
        result = search_text_stream(stream, query, start_byte=0, max_results=1, case=case)
        wide = search_text_stream(stream, "k", start_byte=0, max_results=1, case="insensitive")

    assert bool(result["matches"]) is found
    if found:
        [match] = result["matches"]
        assert match["match_byte"] == len(prefix)
    [hit] = wide["matches"]
    assert hit["match_byte"] == len(prefix) + len(b"LEDGer ")
    assert hit["end_byte"] == len(prefix + evidence) - 1
    assert hit["text"].endswith("LEDGer K")


def test_stream_search_skips_partial_neighbors_at_excerpt_boundaries(tmp_path):
    """Keep complete neighboring lines while excluding clipped UTF-8 before and after."""
    data = "𐍈" * 800 + "\ncontext before: vérifié\nmarker\ncontext after: résumé\n" + "𐍈" * 800
    path = tmp_path / "output"
    path.write_text(data, encoding="utf-8")

    with path.open("rb") as stream:
        result = search_text_stream(stream, "marker", start_byte=0, max_results=20)

    (hit,) = result["matches"]
    assert hit["text"] == "marker"
    for side, expected in (
        ("before", "context before: vérifié"),
        ("after", "context after: résumé"),
    ):
        excerpt = hit["context"][side]
        assert excerpt["text"] == expected
        assert data.encode()[excerpt["start_byte"] : excerpt["end_byte"]] == expected.encode()


def test_stream_search_budgets_context_after_matching_excerpts(tmp_path, monkeypatch):
    """Both matches survive when their surrounding lines would exceed the JSON budget."""
    data = "example hit one\nnearby evidence\nexample hit two\nfinal context"
    path = tmp_path / "output"
    path.write_text(data, encoding="utf-8")
    expected = [
        {
            "text": line,
            "start_byte": data.index(line),
            "end_byte": data.index(line) + len(line),
            "match_byte": data.index(line) + line.index("hit"),
        }
        for line in ("example hit one", "example hit two")
    ]
    monkeypatch.setattr(constants, "MAX_TOOL_CONTENT_BYTES", len(json.dumps(expected)) + 2)

    with path.open("rb") as stream:
        result = search_text_stream(stream, "hit", start_byte=0, max_results=20)

    assert result["matches"] == expected
    assert result["truncated"] is False


def test_stream_search_reports_a_scan_limit_and_resumes_at_its_byte_boundary(tmp_path, monkeypatch):
    """A scan with zero results can still have unsearched bytes and a match in the next range."""
    monkeypatch.setattr("loop.utils.search._STREAM_SCAN_BYTES", 8)
    path = tmp_path / "output"
    path.write_bytes(b"0123456789\nkey: fixture\n")

    with path.open("rb") as stream:
        first = search_text_stream(stream, "key", start_byte=0, max_results=20)
        next_page = search_text_stream(
            stream,
            "key",
            start_byte=first["end_byte"],
            max_results=20,
        )

    assert first["matches"] == []
    assert first["truncation_reason"] == "scan_limit"
    assert first["end_byte"] == 8
    assert next_page["matches"] == [
        {
            "text": "key: fixture",
            "start_byte": 11,
            "end_byte": 23,
            "match_byte": 11,
            "context": {
                "before": {"text": "0123456789", "start_byte": 0, "end_byte": 10},
            },
        },
    ]


@pytest.mark.parametrize("limit", [None, "scan", "result", "common"])
def test_stream_search_can_follow_rare_parts_of_a_literal(tmp_path, monkeypatch, limit):
    """Related hits expand a sparse phrase while preserving the original literal and bounds."""
    evidence = "transfer requires a destination\n"
    text = evidence + "notes\n" * 10 + "transfer stopped\n"
    if limit == "common":
        text = "transfer progress\n" * 5 + text
    elif limit == "scan":
        monkeypatch.setattr(search_module, "_STREAM_SCAN_BYTES", len(text))
    elif limit == "result":
        monkeypatch.setattr(search_module, "_RELATED_RESULT_BYTES", 1)
    path = tmp_path / "captured.txt"
    path.write_text(text)

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            "transfer stopped",
            start_byte=0,
            max_results=20,
            related="query",
        )

    assert [match["text"] for match in result["matches"]] == ["transfer stopped"]
    assert result["end_byte"] == len(text)
    assert result["truncated"] is False
    if limit is None:
        (match,) = result["related_matches"]
        assert match["term"] == "transfer"
        assert match["text"] == evidence.rstrip("\n")
        assert match["start_byte"] == 0
    else:
        assert "related_matches" not in result


def test_stream_search_uses_the_matching_line_to_expand_a_single_term(tmp_path):
    """The terms in a lone status match can find an earlier distinct line."""
    path = tmp_path / "captured.txt"
    path.write_text("transfer requires a destination\n" + "notes\n" * 10 + "transfer stopped\n")

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            "stopped",
            start_byte=0,
            max_results=20,
            related="query",
        )

    assert result["matches"][0]["text"] == "transfer stopped"
    assert result["related_matches"][0]["text"] == "transfer requires a destination"
    assert result["related_matches"][0]["term"] == "transfer"


def test_related_stream_search_uses_only_spare_result_budget(tmp_path):
    """Optional expansion cannot spend the bytes needed for a literal match."""
    path = tmp_path / "captured.txt"
    preceding = "transfer started\n" + "notes\n" * 10
    query = "transfer stopped"
    path.write_text(preceding + query + "\n")
    expected = {
        "text": query,
        "start_byte": len(preceding),
        "end_byte": len(preceding + query),
        "match_byte": len(preceding),
    }
    budget = StreamSearchBudget(result_bytes=len(json.dumps([expected])) + 2)

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            query,
            start_byte=0,
            max_results=2,
            related="query",
            budget=budget,
        )

    assert result["matches"] == [expected]
    assert result["truncated"] is False
    assert "related_matches" not in result


def test_stream_search_preserves_a_literal_hit_with_an_oversized_expansion_term(tmp_path):
    """Keep the literal result when a captured word exceeds the query limit."""
    path = tmp_path / "captured.txt"
    text = "a" * 300 + "marker" + "b" * 300 + "\n"
    path.write_text(text)

    with path.open("rb") as stream:
        result = search_text_stream(stream, "marker", start_byte=0, max_results=10, related="query")

    (match,) = result["matches"]
    assert match["match_byte"] == 300
    assert match["text"] == text[match["start_byte"] : match["end_byte"]]
    assert result["truncated"] is False
    assert "related_matches" not in result


def test_related_stream_search_keeps_the_original_snapshot_when_capture_grows(tmp_path):
    """Exclude bytes appended after the literal scan captured its stream size."""
    path = tmp_path / "captured.txt"
    original = "transfer stopped\n"
    path.write_text(original)
    checks = 0

    def publish_more_output():
        """Grow the underlying stream while search is in progress."""
        nonlocal checks
        checks += 1
        if checks == 2:
            with path.open("a") as writer:
                writer.write("transfer output published later\n")
        return False

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            "transfer stopped",
            start_byte=0,
            max_results=10,
            cancelled=publish_more_output,
            related="query",
        )

    assert path.stat().st_size > len(original)
    assert result["size_bytes"] == result["end_byte"] == len(original)
    assert [match["text"] for match in result["matches"]] == ["transfer stopped"]
    assert "related_matches" not in result


def test_stream_search_keeps_a_missing_single_term_empty(tmp_path):
    """The search can only expand a single query word when it has a matching line."""
    path = tmp_path / "captured.txt"
    path.write_text("transfer stopped\n")

    with path.open("rb") as stream:
        result = search_text_stream(stream, "absent", start_byte=0, max_results=20, related="query")

    assert result["matches"] == []
    assert "related_matches" not in result


@pytest.mark.parametrize("ending", ["distinct", "scan_limit", "deadline", "long", "query_hit"])
def test_stream_search_uses_an_unmatched_ending_within_the_same_budget(
    tmp_path,
    monkeypatch,
    ending,
):
    """Look for earlier evidence from a stream's closing line when the query misses."""
    earlier = "transfer requires a destination"
    text = earlier + "\n" + "middle row\n" * 50 + "transfer stopped\n"
    if ending == "long":
        text += "note " * 100
    path = tmp_path / "captured.txt"
    path.write_text(text)
    if ending == "scan_limit":
        monkeypatch.setattr(search_module, "_STREAM_SCAN_BYTES", len(text) * 2)
    if ending == "deadline":
        clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 31]))
        monkeypatch.setattr(search_module, "time", clock)
    query = "transfer missing" if ending == "query_hit" else "relay"

    with path.open("rb") as stream:
        result = search_text_stream(stream, query, start_byte=0, max_results=20, related="ending")

    assert result["matches"] == []
    assert not result["truncated"]
    if ending == "distinct":
        (excerpt,) = result["related_matches"]
        assert excerpt["term"] == "transfer"
        assert excerpt["from_stream_ending"] is True
        assert excerpt["match_byte"] == 0
        assert excerpt["text"] == earlier
        assert excerpt["start_byte"] == 0
    elif ending == "query_hit":
        assert [hit["text"] for hit in result["related_matches"]] == [earlier, "transfer stopped"]
        assert all("from_stream_ending" not in hit for hit in result["related_matches"])
    else:
        assert "related_matches" not in result


def test_stream_search_checks_cancellation_before_using_the_ending(tmp_path):
    """Honor cancellation after the literal scan and before the additional range read."""
    path = tmp_path / "captured.txt"
    path.write_text("transfer stopped\n")
    cancelled = Mock(side_effect=[False, True])

    with path.open("rb") as stream, pytest.raises(InterruptedError, match="search cancelled"):
        search_text_stream(
            stream,
            "absent",
            start_byte=0,
            max_results=20,
            cancelled=cancelled,
            related="ending",
        )


def test_stream_search_preserves_matches_when_its_deadline_expires(tmp_path, monkeypatch):
    """Deadline expiry yields existing matches with a position for further searching."""
    path = tmp_path / "output"
    path.write_bytes(b"key: first\nkey: second\n")
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 31]))
    monkeypatch.setattr("loop.utils.search.time", clock)

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            "key",
            start_byte=0,
            max_results=20,
            cancelled=lambda: False,
        )

    assert [match["text"] for match in result["matches"]] == ["key: first"]
    assert result["truncation_reason"] == "time_limit"
    assert result["start_byte"] < result["end_byte"] < result["size_bytes"]


@pytest.mark.parametrize(
    ("query", "start_byte", "max_results", "message"),
    [
        ("", 0, 1, "characters on one line"),
        ("x" * 257, 0, 1, "characters on one line"),
        ("x\ny", 0, 1, "characters on one line"),
        ("x", 5, 1, "outside the cached content"),
        ("x", 0, 0, "positive result limit"),
    ],
)
def test_stream_search_rejects_invalid_queries_and_ranges(
    tmp_path,
    query,
    start_byte,
    max_results,
    message,
):
    """Invalid literals, ranges, and match limits produce specific diagnostics."""
    path = tmp_path / "output"
    path.write_bytes(b"x\n")

    with path.open("rb") as stream, pytest.raises(ValueError, match=message):
        search_text_stream(stream, query, start_byte=start_byte, max_results=max_results)


def test_stream_search_rejects_a_binary_source_even_after_seeking(tmp_path):
    """A resumed search still checks the original artifact's binary content policy."""
    path = tmp_path / "output"
    path.write_bytes(b"\0\ntext\n")

    with path.open("rb") as stream, pytest.raises(ValueError, match="appears to be binary"):
        search_text_stream(stream, "text", start_byte=2, max_results=20)


@pytest.mark.parametrize("replacement", [b"", b"other words\n"])
def test_stream_search_rejects_a_rewritten_match_during_excerpt_read(tmp_path, replacement):
    """Search never returns a stale match if the selected stream changes during capture."""
    path = tmp_path / "output"
    path.write_bytes(b"noise match\n")

    with path.open("rb", buffering=0) as stream:

        def mutate_after_read(size):
            """Replace the bytes immediately after the search reads the original block."""
            data = stream.read(size)
            path.write_bytes(replacement)
            return data

        selected = Mock(wraps=stream)
        selected.read.side_effect = mutate_after_read
        with pytest.raises(ValueError, match="Text stream changed during search"):
            search_text_stream(selected, "match", start_byte=0, max_results=20)


def test_search_text_paths_matches_unicode_context_and_case(tmp_path):
    """Search returns deterministic Unicode columns and adjacent lines with smart case."""
    source = tmp_path / "source.txt"
    source.write_text("before\n€ match\nafter\nMATCH\nmatch\n", encoding="utf-8")
    assert search_text_paths([], "match", root=tmp_path) == ([], False)
    matches, truncated = search_text_paths([source], "match", root=tmp_path, context_lines=1)
    assert not truncated
    assert [(item["line"], item["column"]) for item in matches] == [(2, 3), (4, 1), (5, 1)]
    assert matches[0]["context"] == [{"line": 1, "text": "before"}, {"line": 3, "text": "after"}]
    sensitive, _ = search_text_paths([source], "MATCH", root=tmp_path)
    assert [item["line"] for item in sensitive] == [4]
    insensitive, _ = search_text_paths([source], "MATCH", root=tmp_path, case="insensitive")
    assert len(insensitive) == 3
    isolated = tmp_path / "isolated.txt"
    isolated.write_text("match\n", encoding="utf-8")
    no_context, _ = search_text_paths([isolated], "match", root=tmp_path, context_lines=1)
    assert "context" not in no_context[0]
    mixed, _ = search_text_paths([source, isolated], "match", root=tmp_path, context_lines=1)
    assert mixed[0]["path"] == "isolated.txt" and "context" not in mixed[0]


def test_search_text_paths_regex_and_limits(tmp_path):
    """Regex matching and both global output bounds stop retained results."""
    source = tmp_path / "source.txt"
    source.write_text("token 1\ntoken 2\ntoken 3\n", encoding="utf-8")
    matches, truncated = search_text_paths(
        [source],
        r"token \d",
        root=tmp_path,
        regex=True,
        max_results=2,
    )
    assert len(matches) == 2 and truncated
    matches, truncated = search_text_paths([source], "token", root=tmp_path, max_bytes=1)
    assert not matches and truncated
    with pytest.raises(RuntimeError, match="regex parse error"):
        search_text_paths([source], "(", root=tmp_path, regex=True)
    with pytest.raises(RuntimeError, match="length limit"):
        search_text_paths([source], "x" * 1001, root=tmp_path)
    source.write_text("x" * 2000, encoding="utf-8")
    matches, truncated = search_text_paths([source], "x", root=tmp_path)
    assert not matches and truncated


def test_search_text_paths_bounds_pathological_regex(tmp_path, monkeypatch):
    """A matcher timeout is forwarded as a bounded-search failure without real backtracking."""
    source = tmp_path / "source.txt"
    source.write_text("a" * 900 + "!\n", encoding="utf-8")
    pattern = Mock()
    pattern.search.side_effect = TimeoutError("regex budget exhausted")
    compile_pattern = Mock(return_value=pattern)
    monkeypatch.setattr("loop.utils.search.re.compile", compile_pattern)
    with pytest.raises(RuntimeError, match="pattern exceeded its time limit"):
        search_text_paths([source], r"(a+)+$", root=tmp_path, regex=True)
    compile_pattern.assert_called_once()
    assert compile_pattern.call_args.args[0] == r"(a+)+$"
    pattern.search.assert_called_once_with("a" * 900 + "!", timeout=0.1)


def test_search_text_paths_continues_after_overlong_line_and_file(tmp_path):
    """A skipped oversized line does not hide later matches in either selected file."""
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("x" * 2000 + "\nneedle\n", encoding="utf-8")
    second.write_text("needle\n", encoding="utf-8")

    matches, truncated = search_text_paths([first, second], "needle", root=tmp_path)

    assert [(match["path"], match["line"]) for match in matches] == [
        ("first.txt", 2),
        ("second.txt", 1),
    ]
    assert truncated


def test_search_text_paths_observes_total_deadline(tmp_path, monkeypatch):
    """A search that outlives its total budget stops before further matching."""
    source = tmp_path / "source.txt"
    source.write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(
        "loop.utils.search.time",
        SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 31])),
    )
    with pytest.raises(RuntimeError, match="Search exceeded its time limit"):
        search_text_paths([source], "needle", root=tmp_path)


@pytest.mark.parametrize("second_file", [False, True])
def test_search_rejects_expired_native_preparation(tmp_path, monkeypatch, second_file):
    """Stop admitting files and refuse native dispatch when preparation spends the budget."""
    first = tmp_path / "first.txt"
    first.write_bytes(b"needle\r\n")
    candidates = [first]
    if second_file:
        second = tmp_path / "second.txt"
        second.write_bytes(b"needle\r\n")
        candidates.append(second)
    clock = SimpleNamespace(monotonic=Mock(return_value=0.0))
    monkeypatch.setattr("loop.utils.search.time", clock)

    def open_file(path):
        """Advance the clock during the first descriptor admission."""
        clock.monotonic.return_value = 31.0
        return os.open(path, os.O_RDONLY)

    opener = Mock(side_effect=open_file)
    runner = Mock(return_value=ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1))
    with pytest.raises(RuntimeError, match="Search exceeded its time limit"):
        search_text_paths(candidates, "needle", root=tmp_path, opener=opener, native_runner=runner)

    opener.assert_called_once_with(first)
    runner.assert_not_called()


def test_search_rejects_results_delivered_after_the_deadline(tmp_path, monkeypatch):
    """Reject a completed capture delivered after the shared search budget expires."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\n")
    clock = SimpleNamespace(monotonic=Mock(return_value=0.0))
    monkeypatch.setattr("loop.utils.search.time", clock)

    def run(_arguments, _descriptors, deadline):
        """Deliver an empty capture as its deadline elapses."""
        clock.monotonic.return_value = deadline
        return ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1)

    with pytest.raises(RuntimeError, match="Search exceeded its time limit"):
        search_text_paths([source], "needle", root=tmp_path, native_runner=run)


@pytest.mark.parametrize("expiry", ["first-batch", "late-fallback", "literal-revalidation"])
def test_search_text_paths_shares_the_deadline_with_fallback(
    tmp_path,
    monkeypatch,
    expiry,
):
    """The fallback spends the native search's remaining budget, including revalidation."""
    completed_batch = expiry != "first-batch"
    source = tmp_path / "source.txt"
    source.write_bytes(b"unchanged\n" if completed_batch else b"needle\r\n")
    candidates = [source]
    if completed_batch:
        monkeypatch.setattr("loop.utils.search._NATIVE_BATCH_SIZE", 1)
        next_file = tmp_path / "subsequent.txt"
        next_file.write_bytes(b"needle\r\n")
        candidates.append(next_file)
    opener = Mock(side_effect=lambda path: os.open(path, os.O_RDONLY))
    now = 0.0
    deadline = 0.0
    native_calls = 0
    monkeypatch.setattr("loop.utils.search.time", SimpleNamespace(monotonic=lambda: now))

    def decline(_arguments, _descriptors, native_deadline):
        """Report unavailability when the clock reaches the configured stage."""
        nonlocal now, deadline, native_calls
        deadline = native_deadline
        native_calls += 1
        if completed_batch and native_calls == 1:
            return ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1)
        if expiry != "literal-revalidation":
            now = deadline
        return None

    def expire_during_revalidation(_path, _descriptor):
        """Spend the rest of the budget checking the completed file's authority."""
        nonlocal now
        now = deadline

    revalidate = Mock(side_effect=expire_during_revalidation)
    with pytest.raises(RuntimeError, match="Search exceeded its time limit"):
        search_text_paths(
            candidates,
            "needle",
            root=tmp_path,
            opener=opener,
            native_runner=decline,
            revalidate=revalidate,
        )

    assert [item.args[0] for item in opener.call_args_list] == candidates
    if expiry == "literal-revalidation":
        revalidate.assert_called_once_with(source, None)
    else:
        revalidate.assert_not_called()


def test_search_text_paths_bounds_drain_of_oversized_line(tmp_path, monkeypatch):
    """An oversized line cannot hold the search past its total deadline."""
    source = tmp_path / "source.txt"
    source.write_text("x" * 2000, encoding="utf-8")
    monkeypatch.setattr(
        "loop.utils.search.time",
        SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 31])),
    )
    with pytest.raises(RuntimeError, match="Search exceeded its time limit"):
        search_text_paths([source], "needle", root=tmp_path)


def test_search_text_paths_rejects_outside_and_unreadable_files(tmp_path, monkeypatch):
    """Explicit files remain inside the selected root and read errors are surfaced."""
    source = tmp_path / "source.txt"
    source.write_text("text", encoding="utf-8")
    outside = tmp_path.parent / (tmp_path.name + "-outside.txt")
    outside.write_text("text", encoding="utf-8")
    with pytest.raises(RuntimeError, match="escaped"):
        search_text_paths([outside], "text", root=tmp_path)
    monkeypatch.setattr(
        "loop.utils.search.os.open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )
    with pytest.raises(RuntimeError, match="Could not search"):
        search_text_paths([source], "text", root=tmp_path)


@pytest.mark.parametrize("replacement", ["symlink", "regular"])
@pytest.mark.parametrize("native", [False, True])
def test_search_text_paths_rejects_replaced_nested_file(tmp_path, monkeypatch, replacement, native):
    """A file changed after selection cannot redirect in-process reads outside the root."""
    nested = tmp_path / "nested"
    nested.mkdir()
    source = nested / "source.txt"
    source.write_text("needle", encoding="utf-8")
    outside = tmp_path.parent / (tmp_path.name + "-private.txt")
    outside.write_text("secret", encoding="utf-8")
    original_open = os.open

    def replace_on_open(path, flags, *args, **kwargs):
        """Replace the selected file just before its final descriptor opens."""
        if path == source.name:
            source.rename(nested / "original-source")
            if replacement == "symlink":
                source.symlink_to(outside)
            else:
                source.write_text("secret", encoding="utf-8")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr("loop.utils.search.os.open", replace_on_open)
    with pytest.raises(RuntimeError, match="Could not search"):
        search_text_paths(
            [source],
            "needle",
            root=tmp_path,
            native_runner=(lambda *_: None) if native else None,
        )
    assert outside.read_text(encoding="utf-8") == "secret"


def test_search_text_paths_never_executes_workspace_path_program(tmp_path, monkeypatch):
    """A workspace-selected rg cannot run during text search."""
    source = tmp_path / "source.txt"
    source.write_text("needle\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "rg"
    fake.write_text("#!/bin/sh\nprintf bypass > ../outside\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    matches, truncated = search_text_paths([source], "needle", root=tmp_path)
    assert not truncated and matches[0]["text"] == "needle"
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("with_binary", [False, True])
def test_small_literal_search_uses_the_authorized_snapshot_once(tmp_path, monkeypatch, with_binary):
    """A single searchable ASCII file can return bounded matches without a helper."""
    source = tmp_path / "source.txt"
    source.write_text("before\n  NEEDLE\nafter\nneedle\n", encoding="ascii")
    candidates = [source]
    if with_binary:
        binary = tmp_path / "binary"
        binary.write_bytes(b"needle\0")
        candidates.append(binary)
    opener = Mock(side_effect=lambda path: os.open(path, os.O_RDONLY))
    native = Mock(side_effect=AssertionError("small literal search spawned a process"))
    rewind = Mock(side_effect=AssertionError("small literal search rewound a finished read"))
    monkeypatch.setattr("loop.utils.search.os.lseek", rewind)

    matches, truncated = search_text_paths(
        candidates,
        "needle",
        root=tmp_path,
        context_lines=1,
        max_results=1,
        opener=opener,
        native_runner=native,
    )

    assert matches == [
        {
            "path": "source.txt",
            "line": 2,
            "column": 3,
            "text": "  NEEDLE",
            "context": [{"line": 1, "text": "before"}, {"line": 3, "text": "after"}],
        },
    ]
    assert truncated
    assert [item.args[0] for item in opener.call_args_list] == sorted(candidates)
    rewind.assert_not_called()
    native.assert_not_called()


@pytest.mark.parametrize("inline", [False, True])
def test_search_context_omits_lines_already_returned_as_matches(tmp_path, inline):
    """Adjacent matches retain surrounding context within the same result budget as ripgrep."""
    source = tmp_path / "source.txt"
    source.write_text("before\nneedle\nNEEDLE\nafter\n", encoding="ascii")
    native = Mock(side_effect=AssertionError("small literal search spawned a process"))

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=2,
        max_bytes=290,
        native_runner=native if inline else None,
    )

    assert not truncated
    assert [match["line"] for match in matches] == [2, 3]
    expected_context = [{"line": 1, "text": "before"}, {"line": 4, "text": "after"}]
    assert [match["context"] for match in matches] == [expected_context, expected_context]
    native.assert_not_called()


@pytest.mark.parametrize("query", ["needle", "needle\n", "néedle", "needle\0"])
def test_small_literal_search_leaves_partial_input_or_other_patterns_to_native(
    tmp_path,
    monkeypatch,
    query,
):
    """The native runner still gets the selected descriptor for ineligible searches."""
    source = tmp_path / "source.txt"
    source.write_text("needle\n", encoding="ascii")
    original = os.read

    def prefix(descriptor, size):
        """Read a short prefix only for the otherwise eligible query."""
        return original(descriptor, min(2, size) if query == "needle" else size)

    monkeypatch.setattr("loop.utils.search.os.read", prefix)
    native = Mock(return_value=ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1))

    result = search_text_paths([source], query, root=tmp_path, native_runner=native)

    assert result == ([], False)
    native.assert_called_once()


def test_native_search_refuses_a_descriptor_that_cannot_be_rewound(tmp_path, monkeypatch):
    """A failed rewind is reported before invoking the native helper."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\n")
    rewind = Mock(side_effect=OSError("Cannot rewind"))
    monkeypatch.setattr("loop.utils.search.os.lseek", rewind)
    runner = Mock()

    with pytest.raises(RuntimeError, match="Could not search selected file"):
        search_text_paths([source], "needle", root=tmp_path, native_runner=runner)

    runner.assert_not_called()


def test_native_literal_search_binds_selected_fds_unicode_context_and_case(tmp_path):
    """Native JSON events retain selected paths, Unicode columns, context, and literal flags."""
    source = tmp_path / "source.txt"
    source.write_text("before\n€ needle\nafter\n", encoding="utf-8")
    invocations = []

    def run(arguments, descriptors, deadline):
        """Return ripgrep-shaped events for the selected live descriptor."""
        invocations.append((arguments, descriptors, deadline))
        assert os.lseek(descriptors[0], 0, os.SEEK_CUR) == 0
        selected = f"/dev/fd/{descriptors[0]}"
        events = [
            {"type": "begin", "data": {"path": {"text": selected}}},
            {
                "type": "context",
                "data": {
                    "path": {"text": selected},
                    "lines": {"text": "before\n"},
                    "line_number": 1,
                },
            },
            {
                "type": "match",
                "data": {
                    "path": {"text": selected},
                    "lines": {"text": "€ needle\n"},
                    "line_number": 2,
                    "submatches": [{"start": 4, "end": 10}],
                },
            },
            {
                "type": "context",
                "data": {
                    "path": {"text": selected},
                    "lines": {"text": "after\n"},
                    "line_number": 3,
                },
            },
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=1,
        native_runner=run,
    )

    assert not truncated
    assert matches == [
        {
            "path": "source.txt",
            "line": 2,
            "column": 3,
            "text": "€ needle",
            "context": [{"line": 1, "text": "before"}, {"line": 3, "text": "after"}],
        },
    ]
    assert "--fixed-strings" in invocations[0][0]
    assert "--smart-case" in invocations[0][0]
    assert "--context" in invocations[0][0]
    assert invocations[0][0][-3] == "needle"
    assert search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=1,
        max_bytes=1,
        native_runner=run,
    ) == ([], True)
    limited, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=1,
        max_bytes=128,
        native_runner=run,
    )
    assert truncated and limited[0]["context"] == [{"line": 1, "text": "before"}]
    sensitive, _ = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        case="sensitive",
        context_lines=1,
        native_runner=run,
    )
    assert sensitive[0]["column"] == 3
    assert "--case-sensitive" in invocations[-1][0]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(("max_bytes", "truncated"), [(200, True), (260, False)])
def test_search_reserves_result_bytes_for_matches_and_counts_shared_context(
    tmp_path,
    monkeypatch,
    native,
    max_bytes,
    truncated,
):
    """Reuse a measured context entry while charging each occurrence in match order."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\nshared\r\nneedle\r\n")

    def run(_arguments, descriptors, _deadline):
        """Supply the shared line once in the native event stream."""
        events = [
            {
                "type": "context" if line == "shared" else "match",
                "data": {
                    "path": {"text": f"/dev/fd/{descriptors[0]}"},
                    "line_number": number,
                    "lines": {"text": line},
                    "submatches": [{"start": 0}],
                },
            }
            for number, line in enumerate(("needle", "shared", "needle"), 1)
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    serialize = Mock(wraps=json.dumps)
    monkeypatch.setattr(
        "loop.utils.search.json",
        SimpleNamespace(loads=json.loads, dumps=serialize),
    )
    matches, omitted = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=1,
        max_bytes=max_bytes,
        native_runner=run if native else None,
    )

    shared = {"line": 2, "text": "shared"}
    assert omitted is truncated
    assert [match["line"] for match in matches] == [1, 3]
    assert [match.get("context") for match in matches] == [
        [shared],
        None if truncated else [shared],
    ]
    measured = [call.args[0] for call in serialize.call_args_list if call.args[0] == shared]
    assert measured == [shared]
    assert all(match["context"][0] is measured[0] for match in matches if "context" in match)
    if not truncated:
        assert matches[0]["context"] is not matches[1]["context"]


@pytest.mark.parametrize("context_lines", [1, 2])
@pytest.mark.parametrize(("max_bytes", "retained"), [(68, 0), (114, 1), (143, 1), (144, 2)])
def test_search_context_truncates_in_neighbor_order(tmp_path, context_lines, max_bytes, retained):
    """Apply the same byte cutoffs in both narrow and wider context windows."""
    source = tmp_path / "source.txt"
    source.write_text("before\nneedle\nafter\n", encoding="utf-8")

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=context_lines,
        max_bytes=max_bytes,
    )

    neighbors = [{"line": 1, "text": "before"}, {"line": 3, "text": "after"}]
    assert truncated is (retained < len(neighbors))
    [match] = matches
    assert match.get("context") == (neighbors[:retained] or None)


def test_search_one_line_context_skips_gaps_and_exhausted_lines(tmp_path):
    """Keep adjacent context in order when some matches have no neighbor."""
    source = tmp_path / "source.txt"
    source.write_text(
        "before\nneedle\nneedle\nneedle\nshared\nneedle\nneedle\nneedle\n",
        encoding="utf-8",
    )

    matches, truncated = search_text_paths([source], "needle", root=tmp_path, context_lines=1)

    assert not truncated
    shared = [{"line": 5, "text": "shared"}]
    assert [match["line"] for match in matches] == [2, 3, 4, 6, 7, 8]
    assert [match.get("context") for match in matches] == [
        [{"line": 1, "text": "before"}],
        None,
        shared,
        shared,
        None,
        None,
    ]


def test_search_keeps_overlapping_context_separate_across_files(tmp_path):
    """Share context within a file and keep equal line numbers distinct across files."""
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("needle\nfirst context\nneedle\n", encoding="utf-8")
    second.write_text("needle\nsecond context\nneedle\n", encoding="utf-8")

    matches, truncated = search_text_paths(
        [second, first],
        "needle",
        root=tmp_path,
        context_lines=1,
    )

    assert not truncated
    assert [(match["path"], match["line"], match["context"]) for match in matches] == [
        (first.name, 1, [{"line": 2, "text": "first context"}]),
        (first.name, 3, [{"line": 2, "text": "first context"}]),
        (second.name, 1, [{"line": 2, "text": "second context"}]),
        (second.name, 3, [{"line": 2, "text": "second context"}]),
    ]
    assert matches[0]["context"][0] is matches[1]["context"][0]
    assert matches[2]["context"][0] is matches[3]["context"][0]


def test_search_context_advances_through_overlapping_and_disjoint_windows(tmp_path):
    """Keep shared context and drop lines that fall out of later windows."""
    source = tmp_path / "source.txt"
    source.write_text(
        "before\nneedle\nshared\nneedle\nafter\ntail\noutside\noutside\n"
        "far before\nfar edge\nneedle\nfar after\nfar tail\n",
        encoding="utf-8",
    )

    matches, truncated = search_text_paths([source], "needle", root=tmp_path, context_lines=2)

    assert not truncated
    assert [match["line"] for match in matches] == [2, 4, 11]
    assert [[item["line"] for item in match["context"]] for match in matches] == [
        [1, 3],
        [3, 5, 6],
        [9, 10, 12, 13],
    ]
    assert matches[0]["context"][-1] is matches[1]["context"][0]


def test_search_context_truncates_inside_an_overlapping_window(tmp_path, monkeypatch):
    """Use the remaining bytes for the earliest repeated lines in a partial window."""
    source = tmp_path / "source.txt"
    source.write_text("before\nneedle\nshared one\nshared two\nneedle\nafter\n", encoding="utf-8")
    serialize = Mock(wraps=json.dumps)
    monkeypatch.setattr(
        "loop.utils.search.json",
        SimpleNamespace(loads=json.loads, dumps=serialize),
    )

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=3,
        max_bytes=300,
    )

    assert truncated
    assert [match["line"] for match in matches] == [2, 5]
    assert [[line["line"] for line in match["context"]] for match in matches] == [[1, 3, 4], [3]]
    assert matches[0]["context"][1] is matches[1]["context"][0]
    assert [
        call.args[0]["line"] for call in serialize.call_args_list if "path" not in call.args[0]
    ] == [1, 3, 4]


def test_search_context_truncates_after_earlier_windows_expire(tmp_path):
    """Keep the shared neighbor and charge each copy after earlier windows expire."""
    source = tmp_path / "source.txt"
    source.write_text("neighbor\n" + "needle\nneighbor\n" * 12, encoding="utf-8")

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=1,
        max_bytes=1506,
    )

    assert truncated
    assert [match["line"] for match in matches] == list(range(2, 25, 2))
    complete_windows = [[line - 1, line + 1] for line in range(2, 17, 2)]
    assert [[line["line"] for line in match.get("context", ())] for match in matches] == [
        *complete_windows,
        [17],
        [],
        [],
        [],
    ]
    assert matches[5]["context"][-1] is matches[6]["context"][0]


@pytest.mark.parametrize(
    ("earlier_match", "context_lines", "budget"),
    [(False, 1, None), (True, 1, None), (False, 3, None), (True, 3, None), (True, 3, 366)],
)
def test_native_search_bounds_and_orders_sparse_context(
    tmp_path,
    earlier_match,
    context_lines,
    budget,
):
    """Keep sparse context within each window and apply the budget in line order."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\n")
    match_line = 6
    distant_match = 15
    lines = {
        13: "distant context",
        10: "outside after",
        9: "right edge",
        8: "after",
        match_line: "needle",
        3: "left edge",
        2: "outside before",
    }

    def run(_arguments, descriptors, _deadline):
        """Supply sparse context in reverse order and repeat the match as context."""
        positions = [(number, "context") for number in lines]
        if earlier_match:
            positions.append((match_line - 1, "match"))
        positions.extend(((match_line, "match"), (distant_match, "match")))
        events = [
            {
                "type": kind,
                "data": {
                    "path": {"text": f"/dev/fd/{descriptors[0]}"},
                    "line_number": number,
                    "lines": {"text": "needle" if kind == "match" else lines[number]},
                    "submatches": [{"start": 0}] if kind == "match" else [],
                },
            }
            for number, kind in positions
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=context_lines,
        max_bytes=constants.MAX_TOOL_CONTENT_BYTES if budget is None else budget,
        native_runner=run,
    )

    assert truncated is (budget is not None)
    assert [match["line"] for match in matches] == ([match_line - 1] if earlier_match else []) + [
        match_line,
        distant_match,
    ]
    if context_lines == 1 or budget is not None:
        assert "context" not in matches[-2]
        assert "context" not in matches[-1]
    else:
        assert matches[-2]["context"] == [
            {"line": number, "text": lines[number]} for number in (3, 8, 9)
        ]
        assert matches[-1]["context"] == [{"line": 13, "text": lines[13]}]
    if earlier_match:
        assert [item["line"] for item in matches[0]["context"]] == (
            [6] if context_lines == 1 else [2, 3, 6, 8]
        )


@pytest.mark.parametrize("native", [False, True])
def test_search_context_counts_json_escaping(tmp_path, native):
    """Both matchers keep escaped context within the serialized result byte budget."""
    source = tmp_path / 'quote " and symbol 🦉.txt'
    lines = ["needle", *['"\\🦉' * 300] * 20]
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(_arguments, descriptors, _deadline):
        """Supply the actual text as a synthetic native search result."""
        events = [
            {
                "type": "match" if number == 1 else "context",
                "data": {
                    "path": {"text": f"/dev/fd/{descriptors[0]}"},
                    "line_number": number,
                    "lines": {"text": line},
                    "submatches": [{"start": 0}],
                },
            }
            for number, line in enumerate(lines, 1)
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=20,
        native_runner=run if native else None,
    )
    assert truncated and len(matches) == 1
    assert matches[0]["text"] == "needle"
    assert 0 < len(matches[0]["context"]) < 20
    assert len(json.dumps(matches).encode()) <= constants.MAX_TOOL_CONTENT_BYTES


def test_native_literal_search_falls_back_and_reports_output_limits(tmp_path):
    """Unavailable native execution falls back, while bounded native output reports omissions."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\n")
    assert (
        search_text_paths([source], "needle", root=tmp_path, native_runner=lambda *_: None)[0][0][
            "path"
        ]
        == "source.txt"
    )

    def run(_arguments, descriptors, _deadline):
        """Return one valid match followed by a bounded partial event."""
        selected = f"/dev/fd/{descriptors[0]}"
        match = {
            "type": "match",
            "data": {
                "path": {"text": selected},
                "lines": {"text": "needle\n"},
                "line_number": 1,
                "submatches": [{"start": 0}],
            },
        }
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout=json.dumps(match) + "\n{partial",
            stdout_discarded=1,
        )

    matches, truncated = search_text_paths([source], "needle", root=tmp_path, native_runner=run)
    assert len(matches) == 1 and truncated
    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        max_bytes=1,
        native_runner=run,
    )
    assert matches == [] and truncated


@pytest.mark.parametrize("completed_batch", [False, True])
def test_native_fallback_only_reopens_files_that_need_to_be_replayed(
    tmp_path,
    monkeypatch,
    completed_batch,
):
    """Keep the pending descriptors and use the in-process matcher for the whole search."""
    monkeypatch.setattr("loop.utils.search._NATIVE_BATCH_SIZE", 2)
    binary = tmp_path / "a.bin"
    first = tmp_path / "b.txt"
    last = tmp_path / "c.txt"
    binary.write_bytes(b"needle\0binary")
    first.write_bytes(b"needle first\r\n")
    last.write_bytes(b"needle last\r\n")
    opener = Mock(side_effect=lambda path: os.open(path, os.O_RDONLY))
    borrowed = []

    def run(_arguments, descriptors, _deadline):
        """Consume the selected descriptor before declining a batch."""
        [descriptor] = descriptors
        assert b"needle" in os.read(descriptor, 100)
        borrowed.append(descriptor)
        if completed_batch and len(borrowed) == 1:
            return ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1)
        return None

    matches, truncated = search_text_paths(
        [binary, first, last],
        "needle",
        root=tmp_path,
        opener=opener,
        native_runner=run,
    )

    assert not truncated
    assert [(match["path"], match["text"]) for match in matches] == [
        (first.name, "needle first"),
        (last.name, "needle last"),
    ]
    expected = [binary, first, last, first] if completed_batch else [binary, first, last]
    assert [item.args[0] for item in opener.call_args_list] == expected
    assert len(borrowed) == (2 if completed_batch else 1)
    for descriptor in borrowed:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(descriptor)


@pytest.mark.parametrize(
    "mode",
    ["literal", "regex", "changed", "changed-during-native", "removed", "result-limit", "mixed"],
)
def test_late_native_fallback_retains_equivalent_literal_results(tmp_path, monkeypatch, mode):
    """Keep stable literal results within the same result and context budget as fallback."""
    monkeypatch.setattr("loop.utils.search._NATIVE_BATCH_SIZE", 1)
    first = tmp_path / "first.txt"
    later = tmp_path / "later.txt"
    first.write_text("before\nNEEDLE first\nafter\n", encoding="ascii")
    later.write_bytes(b"needle later\r\n")
    middle = tmp_path / "incompatible.txt"
    candidates = [first, later]
    if mode == "mixed":
        middle.write_bytes(b"nothing to match\r\n")
        candidates.insert(1, middle)
    opener = Mock(side_effect=lambda path: os.open(path, os.O_RDONLY))
    call_count = 0

    def run(_arguments, descriptors, _deadline):
        """Return the complete first file and decline native matching for the second."""
        nonlocal call_count
        call_count += 1
        if mode == "mixed" and call_count == 2:
            return ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1)
        if call_count > 1:
            if mode == "changed":
                first.write_text("before\nNEEDLE changed\nafter\n", encoding="ascii")
            if mode == "removed":
                first.unlink()
            return None
        if mode == "changed-during-native":
            first.write_text("before\nNEEDLE changed\nafter\n", encoding="ascii")
        [descriptor] = descriptors
        events = [
            {
                "type": "context" if index != 2 else "match",
                "data": {
                    "path": {"text": f"/dev/fd/{descriptor}"},
                    "lines": {"text": line},
                    "line_number": index,
                    "submatches": [{"start": 0}],
                },
            }
            for index, line in enumerate(("before\n", "NEEDLE first\n", "after\n"), 1)
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    options = {
        "root": tmp_path,
        "regex": mode == "regex",
        "context_lines": 1,
        "max_results": 1 if mode == "result-limit" else 100,
    }
    if mode == "removed":
        with pytest.raises(RuntimeError, match="Could not search selected file"):
            search_text_paths(candidates, "needle", opener=opener, native_runner=run, **options)
        return
    result = search_text_paths(candidates, "needle", opener=opener, native_runner=run, **options)

    assert result == search_text_paths(candidates, "needle", **options)
    expected = candidates.copy()
    if mode in {"regex", "changed", "changed-during-native"}:
        expected.append(first)
    if mode == "mixed":
        expected.append(middle)
    assert [item.args[0] for item in opener.call_args_list] == expected


@pytest.mark.parametrize("limits", [{}, {"max_results": 3}, {"max_bytes": 260}])
def test_late_fallback_reuses_literal_results_after_an_incompatible_batch(
    tmp_path,
    monkeypatch,
    limits,
):
    """Keep later literal results in order and charge their measured sizes during fallback."""
    monkeypatch.setattr("loop.utils.search._NATIVE_BATCH_SIZE", 1)
    first = tmp_path / "a" / "first.txt"
    compatible = tmp_path / "a.txt"
    binary = tmp_path / "binary.dat"
    pending = tmp_path / "later.txt"
    first.parent.mkdir()
    first.write_bytes(b"head\nneedle a\rneedle b\n")
    compatible.write_text("before\nneedle third\nbetween\nneedle fourth\nafter\n", encoding="ascii")
    binary.write_bytes(b"needle hidden\0")
    pending.write_bytes(b"needle later\r\n")
    opener = Mock(side_effect=lambda path: os.open(path, os.O_RDONLY))
    revalidate = Mock()
    batches = iter(
        [
            [(1, "head\n", False), (2, "needle a\rneedle b\n", True)],
            [
                (1, "before\n", False),
                (2, "needle third\n", True),
                (3, "between\n", False),
                (4, "needle fourth\n", True),
                (5, "after\n", False),
            ],
        ],
    )

    def run(_arguments, descriptors, _deadline):
        """Return both completed batches, then report native search unavailable."""
        lines = next(batches, None)
        if lines is None:
            return None
        [descriptor] = descriptors
        events = [
            {
                "type": "match" if matched else "context",
                "data": {
                    "path": {"text": f"/dev/fd/{descriptor}"},
                    "lines": {"text": line},
                    "line_number": number,
                    "submatches": [{"start": 0}] if matched else [],
                },
            }
            for number, line, matched in lines
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    candidates = [pending, compatible, binary, first]
    options = {"root": tmp_path, "context_lines": 3, **limits}
    expected = search_text_paths(candidates, "needle", **options)
    serialize = Mock(wraps=json.dumps)
    monkeypatch.setattr(
        "loop.utils.search.json",
        SimpleNamespace(loads=json.loads, dumps=serialize),
    )
    result = search_text_paths(
        candidates,
        "needle",
        opener=opener,
        native_runner=run,
        revalidate=revalidate,
        **options,
    )

    assert result == expected
    assert [
        item["line"]
        for (item,) in (call.args for call in serialize.call_args_list)
        if item.get("path") == compatible.name
    ] == [2, 4]
    assert [item.args[0] for item in opener.call_args_list] == [
        first,
        compatible,
        binary,
        pending,
        first,
    ]
    checks = [
        (path, descriptor is None) for path, descriptor in (c.args for c in revalidate.mock_calls)
    ]
    assert checks == ([(compatible, True)] if limits else [(compatible, True), (pending, False)])


def test_native_literal_search_omits_empty_context_and_bounds_result_count(tmp_path):
    """Context is included only when emitted, and a result cap stops native parsing."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\nneedle\r\n")

    def run(_arguments, descriptors, _deadline):
        """Return two selected-file matches without neighboring context events."""
        selected = f"/dev/fd/{descriptors[0]}"
        events = [
            {
                "type": "match",
                "data": {
                    "path": {"text": selected},
                    "lines": {"text": "needle\n"},
                    "line_number": number,
                    "submatches": [{"start": 0}],
                },
            }
            for number in (1, 2)
        ]
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="\n".join(json.dumps(event) for event in events),
        )

    matches, truncated = search_text_paths(
        [source],
        "needle",
        root=tmp_path,
        context_lines=1,
        max_results=1,
        native_runner=run,
    )
    assert len(matches) == 1 and truncated
    assert "context" not in matches[0]


@pytest.mark.parametrize(
    "outcome",
    ("exit", "empty_exit_one", "timeout", "invalid", "wrong_path", "non_text"),
)
def test_native_literal_search_fails_safe_on_unusable_results(tmp_path, outcome):
    """Launcher errors, timeouts, and malformed events never become trusted matches."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"needle\r\n")

    def run(_arguments, descriptors, _deadline):
        """Supply one native failure mode through the public search boundary."""
        if outcome == "exit":
            return ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=2)
        if outcome == "empty_exit_one":
            return ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1)
        if outcome == "timeout":
            return ProcessCapture(ProcessCaptureStatus.TIMED_OUT)
        selected = f"/dev/fd/{descriptors[0]}"
        event = {
            "type": "match",
            "data": {
                "path": {"text": selected},
                "lines": {"text": "needle\n"},
                "line_number": 1,
                "submatches": [{"start": 0}],
            },
        }
        if outcome == "wrong_path":
            event["data"]["path"]["text"] = "/dev/fd/99999"
        if outcome == "non_text":
            event["data"]["lines"] = {"bytes": "abc"}
        return ProcessCapture(
            ProcessCaptureStatus.COMPLETED,
            exit_code=0,
            stdout="{invalid" if outcome == "invalid" else json.dumps(event),
        )

    if outcome == "empty_exit_one":
        assert search_text_paths([source], "needle", root=tmp_path, native_runner=run) == (
            [],
            False,
        )
    else:
        with pytest.raises(RuntimeError):
            search_text_paths([source], "needle", root=tmp_path, native_runner=run)


def test_related_stream_search_admits_distinct_hits_before_expensive_context(tmp_path):
    """Escaped neighbors cannot displace another exact related record from the result."""
    path = tmp_path / "captured.txt"
    filler = ('é"\\\t' * 24 + "\n") * 7
    status = "transfer stage stopped"
    start = "transfer began"
    condition = "transfer needs a destination"
    content = filler + start + "\n" + filler + condition + "\n" + filler + status + "\n"
    path.write_text(content)
    budget = StreamSearchBudget(shares=2)

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            status,
            start_byte=0,
            max_results=4,
            budget=budget,
            related="query",
        )

    assert result["matches"][0]["text"] == status
    related = result["related_matches"]
    assert [item["text"] for item in related] == [start, condition]
    data = content.encode()
    for item in related:
        assert data[item["start_byte"] : item["end_byte"]].decode() == item["text"]
    assert len(json.dumps(related)) <= 1024


def test_related_stream_search_returns_an_isolated_line_without_nearby_context(tmp_path):
    """The distinct hit remains usable when neither neighboring line fits the excerpt."""
    path = tmp_path / "captured.txt"
    cause = "transfer requires a destination"
    path.write_text(f"{cause}\n{'x' * 1000}\ntransfer stopped\n")

    with path.open("rb") as stream:
        result = search_text_stream(
            stream,
            "transfer stopped",
            start_byte=0,
            max_results=4,
            related="query",
        )

    [match] = result["related_matches"]
    assert match["text"] == cause
    assert "context" not in match
