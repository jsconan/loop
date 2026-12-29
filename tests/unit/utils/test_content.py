"""Tests for bounded text ranges and out-of-context content caching."""

import base64
import json
from copy import deepcopy
from hashlib import file_digest
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from loop import constants
from loop.utils import content as content_module
from loop.utils.content import (
    _ContentSpool,
    base64_decode,
    base64_encode,
    bound_tool_result,
    cached_metadata,
    cached_owner_allows,
    cached_path,
    content_digest,
    content_identity,
    content_owner,
    data_url,
    decode_content_cursor,
    encode_content_cursor,
    get_binary,
    read_bounded_text,
    read_bounded_text_stream,
    register_cached_metadata,
    store_content,
    store_text_stream,
)


def test_versioned_path_read_rejects_a_replaced_name(tmp_path, monkeypatch):
    """A complete descriptor read cannot certify a name rebound to another inode."""
    source = tmp_path / "source"
    source.write_text("original", encoding="utf-8")
    replacement = tmp_path / "replacement"
    replacement.write_text("changed", encoding="utf-8")
    read_stream = content_module.read_bounded_text_stream

    def replace_after_read(stream, **kwargs):
        """Replace the pathname after the bound descriptor's stream has been consumed."""
        result = read_stream(stream, **kwargs)
        replacement.replace(source)
        return result

    monkeypatch.setattr(content_module, "read_bounded_text_stream", replace_after_read)
    with pytest.raises(ValueError, match="File changed while reading"):
        read_bounded_text(source, include_version=True)


@pytest.mark.parametrize(
    ("content", "expected"),
    [("hello €", "hello €".encode()), (b"\x00\xff", b"\x00\xff")],
)
def test_get_binary_encodes_text_and_preserves_binary_content(content, expected):
    """Binary conversion UTF-8 encodes text and returns bytes unchanged."""
    result = get_binary(content)

    assert result == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("hello €", "aGVsbG8g4oKs"),
        (b"\x00\xff", "AP8="),
    ],
)
def test_base64_encode_encodes_text_and_binary_content(content, expected):
    """Base64 strings encode UTF-8 or raw bytes correctly."""
    assert base64_encode(content) == expected


@pytest.mark.parametrize(
    ("encoded", "expected", "binary"),
    [
        ("aGVsbG8g4oKs", "hello €", False),
        ("AP8=", b"\x00\xff", True),
    ],
)
def test_base64_decode_decodes_text_and_binary_content(encoded, expected, binary):
    """Base64 strings decode back to UTF-8 or raw bytes correctly."""
    assert base64_decode(encoded, binary=binary) == expected


@pytest.mark.parametrize(
    ("content", "media_type", "expected"),
    [
        ("hello €", "text/plain", "data:text/plain;base64,aGVsbG8g4oKs"),
        (b"\x00\xff", "application/octet-stream", "data:application/octet-stream;base64,AP8="),
    ],
)
def test_data_url_encodes_text_and_binary_content(content, media_type, expected):
    """Data URLs retain the declared MIME type and base64-encode UTF-8 or raw bytes."""
    assert data_url(content, media_type) == expected


def test_content_cache_round_trips_bytes_and_strings():
    """Opaque handles resolve both textual and raw cached content."""
    text_handle = store_content("text", "text source")
    byte_handle = store_content(b"bytes", "byte source")

    text_path, text_source = cached_path(text_handle)
    byte_path, byte_source = cached_path(byte_handle)

    assert (text_path.read_bytes(), text_source) == (b"text", "text source")
    assert (byte_path.read_bytes(), byte_source) == (b"bytes", "byte source")
    assert cached_metadata(text_handle) == {"source": "text source", "reloadable": False}
    assert cached_path("missing") is None
    assert cached_metadata("missing") is None


def test_content_cache_allocates_once_on_first_retention(tmp_path, monkeypatch):
    """A read-only process creates no cache and retained files share one private directory."""
    cleanup = Mock()
    directory = Mock(return_value=SimpleNamespace(name=str(tmp_path), cleanup=cleanup))
    register = Mock()
    monkeypatch.setattr(content_module, "_CACHE", None)
    monkeypatch.setattr(content_module, "TemporaryDirectory", directory)
    monkeypatch.setattr(content_module, "register", register)

    assert cached_path("missing") is None
    directory.assert_not_called()
    first = store_content("first", "source")
    second = store_content("second", "source")

    directory.assert_called_once_with(prefix=constants.TEMPORARY_CONTENT_DIRECTORY_PREFIX)
    register.assert_called_once_with(cleanup)
    assert cached_path(first) == (tmp_path / first, "source")
    assert cached_path(second) == (tmp_path / second, "source")


def test_content_identity_separates_random_capabilities_from_stable_digests():
    """Each reference gets an unguessable handle while equal bytes retain one identity."""
    first_handle, first_digest = content_identity("same")
    second_handle, second_digest = content_identity("same")

    assert first_handle != second_handle
    assert first_digest == second_digest == content_digest("same")


def test_cached_metadata_rejects_noncanonical_handles_and_invalid_values():
    """Session metadata registration rejects malformed handles and values."""
    handle = store_content("text", "source")

    assert cached_metadata(handle.upper()) is None
    with pytest.raises(ValueError, match="Invalid content handle"):
        register_cached_metadata(handle.upper(), "source", True)
    with pytest.raises(ValueError, match="Invalid cached content metadata"):
        register_cached_metadata(handle, 1, "yes")
    with pytest.raises(ValueError, match="Invalid cached content metadata"):
        register_cached_metadata(handle, "source", False, allow_nul="yes")


def test_scoped_artifact_requires_the_original_scratch_identity(tmp_path):
    """Keep retained output bound to its live scratch across replacement or loss."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    spool = _ContentSpool("command stdout", owner=content_owner(scratch))

    owned = cached_owner_allows(spool.handle, scratch)
    scratch.rename(tmp_path / "prior")
    missing = cached_owner_allows(spool.handle, scratch)
    scratch.mkdir()
    replaced = cached_owner_allows(spool.handle, scratch)
    spool.discard()

    assert owned is True
    assert missing is False
    assert replaced is False
    assert cached_owner_allows(spool.handle, scratch)


def test_content_budget_reserves_serialization_space_with_one_policy_limit():
    """The content ceiling derives from and remains below the complete result ceiling."""
    assert constants.MAX_TOOL_CONTENT_BYTES == constants.MAX_TOOL_RESULT_BYTES * 4 // 5


def test_text_stream_cache_validates_content_and_cleans_up_failures():
    """Streaming cache accepts split UTF-8 and rejects binary, invalid, and excessive input."""
    handle, size = store_text_stream([b"a\xe2", b"\x82\xac"], "stream", 4)

    assert size == 4
    assert cached_path(handle)[0].read_text(encoding="utf-8") == "a€"
    assert cached_metadata(handle) == {"source": "stream", "reloadable": False}
    with pytest.raises(ValueError, match="binary"):
        store_text_stream([b"a\0"], "binary", 4)
    with pytest.raises(UnicodeDecodeError):
        store_text_stream([b"\xff"], "invalid", 4)
    with pytest.raises(ValueError, match="download limit"):
        store_text_stream([b"12345"], "large", 4)


def test_tool_results_remain_unchanged_or_become_bounded_artifacts():
    """Tool-result bounding preserves small values and safely escapes large previews."""
    assert bound_tool_result("small", "tool") == ("small", None)

    output = "début" + "\0" * (constants.MAX_TOOL_RESULT_BYTES + 1) + "résumé"
    bounded, handle = bound_tool_result(output, "tool")
    payload = json.loads(bounded)

    assert handle == payload["handle"]
    assert len(bounded.encode()) <= constants.MAX_TOOL_RESULT_BYTES
    assert payload["truncated"] is True
    data = output.encode()
    head, tail = payload["content"], payload["tail"]
    assert data[: payload["included_bytes"]].decode() == head
    assert data[tail["start_byte"] : tail["end_byte"]].decode() == tail["content"]
    assert tail["content"].endswith("résumé")
    assert payload["omitted_bytes"] == tail["start_byte"] - payload["included_bytes"] > 0
    assert cached_path(handle)[0].read_bytes() == data
    assert cached_metadata(handle)["allow_nul"] is True
    assert decode_content_cursor(payload["next_cursor"], handle) == payload["included_bytes"]
    continuation = payload["next_tool_call"]
    assert continuation == {
        "name": "read_cached_content",
        "arguments": {"cursor": payload["next_cursor"]},
    }


@pytest.mark.parametrize(("multiline", "byte_mode"), [(False, False), (True, False), (False, True)])
def test_oversized_file_result_keeps_a_direct_resumable_page_and_cached_snapshot(
    tmp_path,
    multiline,
    byte_mode,
):
    """Serialization overhead preserves file receipts, byte continuation and the original output."""
    source = tmp_path / "escaped.txt"
    content = (
        '"\n' * (constants.MAX_TOOL_CONTENT_BYTES // 2 + 1)
        if multiline
        else '"' * constants.MAX_TOOL_CONTENT_BYTES
    )
    source.write_text(content, encoding="utf-8")
    page = read_bounded_text(
        source,
        start_byte=1 if byte_mode else None,
        start_line=None if byte_mode else 1,
        preserve_line_boundaries=True,
        include_version=True,
    )
    logical = "$WORKSPACE_ROOT/escaped.txt"
    if multiline:
        page["next_tool_call"] = {
            "name": "read_text_file",
            "arguments": {
                "path": logical,
                "start_line": page.get("next_start_line"),
                "start_byte": None,
                "max_lines": 12_000,
            },
        }
    output = json.dumps(
        {
            "ok": True,
            "result": {"path": logical, **page},
            "read_versions": {logical: page["version"]},
        },
        ensure_ascii=False,
    )
    assert len(output.encode()) > constants.MAX_TOOL_RESULT_BYTES

    bounded, handle = bound_tool_result(output, "synthetic")
    payload = json.loads(bounded)
    result = payload["result"]
    assert handle == payload["handle"]
    assert payload["cached_snapshot_format"] == "serialized_tool_result"
    assert cached_path(handle)[0].read_text(encoding="utf-8") == output
    assert len(bounded.encode()) <= constants.MAX_TOOL_RESULT_BYTES
    assert result["version"] == page["version"] == payload["read_versions"][logical]
    assert result["truncated"] is True
    assert result["truncation_reason"] == "result_limit"
    assert result["end_byte"] == result["next_start_byte"]
    assert result["end_byte"] == page["start_byte"] + len(result["content"].encode())
    assert result["next_tool_call"] == {
        "name": "read_text_file",
        "arguments": {
            "path": logical,
            "start_line": None,
            "start_byte": result["end_byte"],
            **({"max_lines": 12_000} if multiline else {}),
        },
    }
    assert "next_start_line" not in result
    if multiline:
        assert "next_start_line" in page
        assert result["end_line"] == result["start_line"] + result["content"].count("\n") - int(
            result["content"].endswith("\n"),
        )
    remaining = read_bounded_text(source, start_byte=result["next_start_byte"], start_line=None)
    assert result["content"] + remaining["content"] == content[page["start_byte"] :]
    source.write_text("changed", encoding="utf-8")
    assert cached_path(handle)[0].read_text(encoding="utf-8") == output


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("cache_mode", [None, "unread", "incomplete"])
@pytest.mark.parametrize("large_metadata", [False, True])
@pytest.mark.parametrize("user_only", [False, True])
def test_oversized_command_result_keeps_status_and_resumable_streams(
    tmp_path,
    failed,
    cache_mode,
    large_metadata,
    user_only,
):
    """Keep both streams resumable within the original scratch and visibility scope."""
    owner = content_owner(tmp_path)
    text = '"' * (constants.MAX_TOOL_CONTENT_BYTES // 2)
    stream = {
        "content": text,
        "captured_bytes": len(text),
        "included_bytes": len(text),
        "start_byte": 0,
        "end_byte": len(text),
        "truncated": False,
        "capture_complete": True,
        "discarded_characters": 0,
        "decoding_loss": "none",
    }
    if cache_mode == "unread":
        cached = text + "tail"
        stream["handle"] = store_content(
            cached,
            "synthetic stream",
            owner=owner,
            user_only=user_only,
        )
        stream["next_cursor"] = encode_content_cursor(stream["handle"], len(text))
        stream["continuation"] = "Use read_cached_content with this handle and cursor."
        stream["next_tool_call"] = {
            "name": "read_cached_content",
            "arguments": {"handle": stream["handle"], "cursor": stream["next_cursor"]},
        }
        stream["captured_bytes"] = len(cached)
        stream["truncated"] = True
    elif cache_mode == "incomplete":
        stream.update(
            handle=store_content(text, "synthetic stream", owner=owner, user_only=user_only),
            truncated=True,
            capture_complete=False,
            discarded_characters=None,
            decoding_loss="unknown",
        )
    body = {
        "boundary": "sandbox",
        "exit_code": 7 if failed else 0,
        "stdout": deepcopy(stream),
        "stderr": deepcopy(stream),
    }
    if large_metadata:
        body["diagnostic"] = "x" * (constants.MAX_TOOL_RESULT_BYTES // 2)
    payload = (
        {"ok": False, "problem": {"code": "process.nonzero_exit", "metadata": body}}
        if failed
        else {"ok": True, "result": body}
    )
    output = json.dumps(payload, ensure_ascii=False)
    assert len(output.encode()) > constants.MAX_TOOL_RESULT_BYTES

    bounded, handle = bound_tool_result(
        output,
        "synthetic command",
        directory=tmp_path,
        user_only=user_only,
    )
    delivered = json.loads(bounded)
    actual = delivered["problem"]["metadata"] if failed else delivered["result"]
    assert len(bounded.encode()) <= constants.MAX_TOOL_RESULT_BYTES
    assert cached_path(handle, user_command=user_only)[0].read_text(encoding="utf-8") == output
    assert cached_owner_allows(handle, tmp_path)
    assert not cached_owner_allows(handle, tmp_path.parent)
    assert (cached_path(handle) is None) is user_only
    assert actual["boundary"] == body["boundary"] and actual["exit_code"] == body["exit_code"]
    for name in ("stdout", "stderr"):
        item = actual[name]
        assert text.startswith(item["content"])
        assert item["end_byte"] == item["included_bytes"] == len(item["content"].encode())
        assert item["capture_complete"] is stream["capture_complete"]
        assert item["discarded_characters"] == stream["discarded_characters"]
        if len(item["content"]) < len(text):
            assert item["truncated"] is True
            assert (
                decode_content_cursor(item["next_cursor"], item["handle"]) == item["included_bytes"]
            )
            assert item["next_tool_call"]["arguments"] == {"cursor": item["next_cursor"]}
            path, _ = cached_path(item["handle"], user_command=user_only)
            assert path.read_text(encoding="utf-8").startswith(text)
            assert cached_owner_allows(item["handle"], tmp_path)
            assert not cached_owner_allows(item["handle"], tmp_path.parent)
            assert (cached_path(item["handle"]) is None) is user_only
    if large_metadata:
        assert actual["stdout"]["content"] == "" and actual["stdout"]["included_bytes"] == 0
        assert 0 < len(actual["stderr"]["content"]) < len(text)


@pytest.mark.parametrize(
    "change",
    [
        "bad_status",
        "bad_metadata",
        "bad_boundary",
        "bad_exit_code",
        "missing_stream",
        "bad_stream",
        "unsafe_unicode",
        "bad_captured",
        "bad_included",
        "not_a_prefix",
        "bad_end",
        "bad_truncated",
        "bad_complete",
        "bad_discarded",
        "bad_decoding",
        "missing_handle",
        "bad_handle",
        "invalid_handle",
        "unknown_cache",
        "missing_cache_file",
        "wrong_cache_size",
        "wrong_cache_content",
        "wrong_owner",
        "wrong_cursor",
        "invalid_cursor",
        "unsafe_metadata_unicode",
        "no_room",
        "no_room_empty_stream",
    ],
)
def test_oversized_unverified_command_results_keep_cache_fallback(change, tmp_path):
    """Malformed stream metadata never becomes an invented command continuation."""
    text = '"' * (constants.MAX_TOOL_CONTENT_BYTES // 2)
    stream = {
        "content": text,
        "captured_bytes": len(text),
        "included_bytes": len(text),
        "truncated": False,
        "capture_complete": True,
        "discarded_characters": 0,
        "decoding_loss": "none",
    }
    body = {
        "boundary": "sandbox",
        "exit_code": 0,
        "stdout": deepcopy(stream),
        "stderr": deepcopy(stream),
    }
    payload = {"ok": True, "result": body}
    if change == "bad_status":
        payload["ok"] = "invalid"
    elif change == "bad_metadata":
        payload = {"ok": False, "problem": {"metadata": "invalid"}, "padding": text * 2}
    elif change == "bad_boundary":
        body["boundary"] = []
    elif change == "bad_exit_code":
        body["exit_code"] = True
    elif change == "missing_stream":
        body.pop("stderr")
        body["padding"] = text
    elif change == "bad_stream":
        body["stdout"] = "invalid"
        body["padding"] = text
    elif change == "unsafe_unicode":
        body["stdout"]["content"] = "\ud800"
        body["padding"] = text
    elif change == "bad_captured":
        body["stdout"]["captured_bytes"] = True
    elif change == "bad_included":
        body["stdout"]["included_bytes"] -= 1
    elif change == "not_a_prefix":
        body["stdout"].update(start_byte=1, end_byte=len(text) + 1)
    elif change == "bad_end":
        body["stdout"]["end_byte"] = len(text) - 1
    elif change == "bad_truncated":
        body["stdout"]["truncated"] = None
    elif change == "bad_complete":
        body["stdout"]["capture_complete"] = None
    elif change == "bad_discarded":
        body["stdout"]["discarded_characters"] = -1
    elif change == "bad_decoding":
        body["stdout"]["decoding_loss"] = []
    elif change == "missing_handle":
        body["stdout"]["captured_bytes"] += 1
        body["stdout"]["truncated"] = True
    elif change == "bad_handle":
        body["stdout"]["handle"] = 4
    elif change == "invalid_handle":
        body["stdout"]["handle"] = "invalid"
    elif change in {
        "unknown_cache",
        "missing_cache_file",
        "wrong_cache_size",
        "wrong_cache_content",
        "wrong_owner",
        "wrong_cursor",
        "invalid_cursor",
    }:
        handle = (
            uuid4().hex
            if change == "unknown_cache"
            else store_content(
                "x" * len(text) if change == "wrong_cache_content" else text,
                "fixture",
                owner=content_owner(tmp_path.parent) if change == "wrong_owner" else None,
            )
        )
        body["stdout"]["handle"] = handle
        body["stdout"]["next_cursor"] = encode_content_cursor(
            handle,
            len(text) - int(change == "wrong_cursor"),
        )
        if change == "invalid_cursor":
            body["stdout"]["next_cursor"] = "invalid"
        if change == "missing_cache_file":
            cached_path(handle)[0].unlink()
        if change == "wrong_cache_size":
            body["stdout"]["captured_bytes"] += 1
            body["stdout"]["truncated"] = True
    elif change == "unsafe_metadata_unicode":
        body["padding"] = "\ud800"
    elif change in {"no_room", "no_room_empty_stream"}:
        body["padding"] = "x" * constants.MAX_TOOL_RESULT_BYTES
        if change == "no_room_empty_stream":
            body["stderr"].update(content="", included_bytes=0, captured_bytes=0)

    output = json.dumps(payload)
    assert len(output.encode()) > constants.MAX_TOOL_RESULT_BYTES
    bounded, handle = bound_tool_result(output, "synthetic", directory=tmp_path)
    assert json.loads(bounded)["truncation_reason"] == "tool_result_limit"
    assert cached_path(handle)[0].read_text(encoding="utf-8") == output
    assert cached_owner_allows(handle, tmp_path)
    assert not cached_owner_allows(handle, tmp_path.parent)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("path", None),
        ("version", None),
        ("content", ""),
        ("content", ["invalid"]),
        ("content", "\ud800"),
        ("start_byte", True),
        ("start_byte", -1),
        ("end_byte", 1),
        ("size_bytes", 1),
        ("start_line", 0),
        ("start_line", True),
    ],
)
def test_oversized_unverified_file_results_keep_the_existing_cache_fallback(field, value):
    """Malformed file metadata cannot be transformed into a trusted partial read."""
    content = '"' * constants.MAX_TOOL_CONTENT_BYTES
    logical, version = "$WORKSPACE_ROOT/file.txt", "sha256:synthetic"
    page = {
        "path": logical,
        "version": version,
        "content": content,
        "start_byte": 0,
        "end_byte": len(content),
        "size_bytes": len(content),
    }
    page[field] = value
    output = json.dumps(
        {"ok": True, "result": page, "read_versions": {logical: version}, "padding": content},
    )

    bounded, handle = bound_tool_result(output, "synthetic")
    assert json.loads(bounded)["handle"] == handle
    assert "result" not in json.loads(bounded)
    assert cached_path(handle)[0].read_text(encoding="utf-8") == output


@pytest.mark.parametrize(
    "change",
    [
        "invalid_json",
        "duplicate_field",
        "not_mapping",
        "failure",
        "existing_handle",
        "no_result",
        "invalid_receipts",
        "no_receipt",
        "no_room",
        "unsafe_unicode",
    ],
)
def test_oversized_results_without_a_safe_file_page_keep_cache_fallback(change):
    """Only a verified file page with room for content gets a structured continuation."""
    content = '"' * constants.MAX_TOOL_CONTENT_BYTES
    logical, version = "$WORKSPACE_ROOT/file.txt", "sha256:synthetic"
    page = {
        "path": logical,
        "version": version,
        "content": content,
        "start_byte": 0,
        "end_byte": len(content),
        "size_bytes": len(content),
    }
    payload = {"ok": True, "result": deepcopy(page), "read_versions": {logical: version}}
    if change == "failure":
        payload["ok"] = False
    elif change == "existing_handle":
        payload["handle"] = "existing"
    elif change == "no_result":
        payload["result"] = content
    elif change == "invalid_receipts":
        payload["read_versions"] = []
    elif change == "no_receipt":
        payload["read_versions"] = {}
    elif change == "no_room":
        payload["padding"] = "x" * constants.MAX_TOOL_RESULT_BYTES
    elif change == "unsafe_unicode":
        payload["metadata"] = "\ud800"
    if change == "invalid_json":
        output = "{" + content * 2
    elif change == "duplicate_field":
        output = '{"ok":true,"ok":true,"result":' + json.dumps(page) + "}"
    elif change == "not_mapping":
        output = json.dumps([content])
    else:
        output = json.dumps(payload)

    bounded, handle = bound_tool_result(output, "synthetic")
    assert json.loads(bounded)["handle"] == handle
    assert "result" not in json.loads(bounded)
    assert cached_path(handle)[0].read_text(encoding="utf-8") == output


def test_content_cursors_are_opaque_handle_bound_offsets():
    """Content cursors round-trip offsets and reject invalid inputs or other handles."""
    handle = store_content("text", "source")
    other_handle = store_content("other", "other source")
    cursor = encode_content_cursor(handle, 3)

    assert decode_content_cursor(cursor, handle) == 3
    with pytest.raises(ValueError, match="non-negative"):
        encode_content_cursor(handle, -1)
    with pytest.raises(ValueError, match="Invalid cached content cursor"):
        decode_content_cursor(cursor, other_handle)
    with pytest.raises(ValueError, match="Invalid cached content cursor"):
        decode_content_cursor("invalid", handle)


@pytest.mark.parametrize(
    "fields",
    [[1, None, 42], [True, "b" * 32, 42], [1, "b" * 32, False]],
)
def test_content_cursor_rejects_invalid_fields(fields):
    """A cursor requires a canonical handle and integer version and offset fields."""
    cursor = base64.urlsafe_b64encode(json.dumps(fields).encode()).decode().rstrip("=")
    with pytest.raises(ValueError, match="Invalid cached content cursor"):
        content_module.parse_content_cursor(cursor)


def test_content_spool_appends_pages_and_discards_its_capability(monkeypatch):
    """Spools preserve NUL and replacement text, reject invalid writes, and release handles."""
    spool = _ContentSpool("command stdout")
    assert spool.append("") is None
    spool.append("a\0�bc")
    assert spool.has_replacement is True
    assert spool.read_page(None, 3)["content"] == "a\0"
    assert spool.read_page(encode_content_cursor(spool.handle, 2), 10)["content"] == "�bc"
    assert spool.stream_result(capture_complete=True)["decoding_loss"] == "unknown"
    with pytest.raises(TypeError, match="must be text"):
        spool.append(b"binary")
    spool.discard()
    spool.discard()
    assert spool.retained is False
    with pytest.raises(OSError, match="no longer retained"):
        spool.append("later")


def test_content_spool_rolls_back_a_failed_write(monkeypatch):
    """A partial failed spool write cannot advance the readable byte count."""
    import loop.utils.content as content_module

    spool = _ContentSpool("command stdout")
    real_write = content_module.os.write
    writes = 0

    def fail_after_partial(descriptor, value):
        nonlocal writes
        writes += 1
        if writes == 1:
            return real_write(descriptor, value[:1])
        return 0

    monkeypatch.setattr(content_module.os, "write", fail_after_partial)
    with pytest.raises(OSError, match="stopped accepting"):
        spool.append("abcdef")
    assert spool.size_bytes == 0
    assert spool.read_page(None, 10)["content"] == ""


def test_content_spool_reports_failure_when_write_cannot_be_rolled_back(monkeypatch):
    """Rollback failure does not hide the original output capture error."""
    import loop.utils.content as content_module

    spool = _ContentSpool("command stdout")

    def fail_write(descriptor, value):
        raise OSError("write failed")

    def fail_truncate(descriptor, size):
        raise OSError("truncate failed")

    monkeypatch.setattr(content_module.os, "write", fail_write)
    monkeypatch.setattr(content_module.os, "ftruncate", fail_truncate)
    with pytest.raises(OSError, match="write failed"):
        spool.append("lost")
    assert spool.size_bytes == 0


def test_content_spool_tail_and_incomplete_capture_metadata(monkeypatch):
    """Large completed streams show disjoint ends with continuation at the first unread byte."""
    import loop.utils.content as content_module

    monkeypatch.setattr(content_module, "_COMMAND_STREAM_PREVIEW_BYTES", 12)
    monkeypatch.setattr(content_module, "_TEXT_TAIL_BYTES", 5)
    spool = _ContentSpool("command stdout")
    spool.append("begin--omitted detail--end")
    result = spool.stream_result(capture_complete=True)
    tail = result["tail"]
    assert (tail["content"], tail["start_byte"], tail["end_byte"]) == ("--end", 21, 26)
    assert content_module.parse_content_cursor(tail["next_cursor"]) == (result["handle"], 21, True)
    with pytest.raises(ValueError, match="Invalid cached content cursor"):
        decode_content_cursor(tail["next_cursor"], result["handle"])
    assert result["content"] == "begin--"
    assert decode_content_cursor(result["next_cursor"], result["handle"]) == 7
    assert list(result).index("content") < list(result).index("tail")
    assert "For needed text outside the preview" in result["continuation"]
    assert result["next_tool_call"] == {
        "name": "read_cached_content",
        "arguments": {"cursor": result["next_cursor"]},
    }
    incomplete = spool.stream_result(capture_complete=False)
    assert incomplete["capture_complete"] is False
    assert incomplete["decoding_loss"] == "unknown"
    assert "tail" not in incomplete


def test_content_spool_inlines_a_complete_stream_within_the_preview_budget(monkeypatch):
    """A stream that fits is included once and offers no redundant page."""
    import loop.utils.content as content_module

    monkeypatch.setattr(content_module, "_COMMAND_STREAM_PREVIEW_BYTES", 12)
    monkeypatch.setattr(content_module, "_TEXT_TAIL_BYTES", 5)
    spool = _ContentSpool("command stdout")
    spool.append("0123456789")

    result = spool.stream_result(capture_complete=True)

    assert result["content"] == "0123456789"
    assert result["truncated"] is False
    assert "tail" not in result
    assert "next_tool_call" not in result


def test_incomplete_capture_can_be_searched_without_offering_an_empty_continuation():
    """Even when all captured text fits, interrupted output retains a search handle."""
    spool = _ContentSpool("command stderr")
    spool.append("last observed status\n")

    result = spool.stream_result(capture_complete=False)

    assert result["truncated"] and not result["capture_complete"]
    assert "next_tool_call" not in result
    assert cached_path(result["handle"])[0].read_text() == result["content"]


@pytest.mark.parametrize("ending", ["tail!", "a fuller last line\n", "a fuller last line"])
def test_content_spool_previews_distinct_middle_lines_without_repeating_the_edges(
    ending,
    monkeypatch,
):
    """Repetitive output can show additional exact ranges without expanding its text budget."""
    monkeypatch.setattr(content_module, "_TEXT_TAIL_BYTES", 5)
    repeated = "regular progress with café ☕\rsettled\n"
    middle = "different input\ncondition changed\n"
    data = (repeated * 500 + middle + repeated * 400 + middle + repeated * 500 + ending).encode()
    if ending == "tail!":
        monkeypatch.setattr(content_module, "_MIDDLE_SCAN_LINES", data.count(b"\n"))
    spool = _ContentSpool("command stderr")
    spool.append(data.decode())

    standard = spool.stream_result(capture_complete=True)
    preview = spool.stream_result(capture_complete=True, include_middle=True)

    start = data.index(middle.encode())
    expected = [
        {"content": middle, "start_byte": start, "end_byte": start + len(middle.encode())},
    ]
    assert preview["middle_excerpts"] == expected
    assert preview["included_bytes"] < standard["included_bytes"]
    assert preview["tail"] == standard["tail"]
    assert decode_content_cursor(preview["next_cursor"], spool.handle) == preview["included_bytes"]
    assert (
        spool.read_page(encode_content_cursor(spool.handle, start), len(middle.encode()))["content"]
        == middle
    )


def test_middle_preview_does_not_duplicate_a_partially_visible_line(monkeypatch):
    """Use the ordinary preview when an excerpt would overlap a displayed edge."""
    monkeypatch.setattr(content_module, "_MIDDLE_EDGE_BYTES", 100)
    head = "x\n" * 33
    boundary = "required input is missing\n"
    spool = _ContentSpool("command stderr")
    spool.append(head + boundary + "x\n" * 5000)

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    assert preview["content"] == head + "r"
    assert "middle_excerpts" not in preview


@pytest.mark.parametrize(
    ("progress", "distinct"),
    [
        (
            "checkpoint [{number:08x}] accepted after validating inputs\n",
            "checkpoint [0283fe28] blocked after detecting an incompatible input\n",
        ),
        (
            "2024-01-02T03:04:05.{number:06d}Z worker checkpoint completed normally\n",
            "2024-01-02T03:04:05.000601Z worker checkpoint blocked by the input limit\n",
        ),
        (
            "dispatcher marker=ref{number} continued after the update\n",
            "dispatcher reason=guardrail continued after the update\n",
        ),
    ],
)
def test_content_spool_groups_lines_with_observed_field_variations(progress, distinct):
    """A learned changing field leaves different wording and field labels visible verbatim."""
    lines = [progress.format(number=number) for number in range(1200)]
    head, tail = "".join(lines[:600]), "".join(lines[600:])
    spool = _ContentSpool("command stderr")
    spool.append(head + distinct + tail)

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    start = len(head.encode())
    assert preview["middle_excerpts"] == [
        {"content": distinct, "start_byte": start, "end_byte": start + len(distinct.encode())},
    ]
    assert cached_path(preview["handle"])[0].read_bytes() == (head + distinct + tail).encode()


def test_content_spool_learns_multiple_variable_fields_and_keeps_categorical_values():
    """Several recurring fields can vary without folding an unseen status into a template."""

    def row(number, status):
        """Build a line with independently changing structured fields and a status."""
        return (
            f"2030-07-14T06:00:00.{number:06d}Z checkpoint state={status} "
            f"[trace{number * 15485863:09x}] seq={number:012x} recorded\n"
        )

    lines = [row(number, "open" if number % 2 else "idle") for number in range(1200)]
    head, tail = "".join(lines[:600]), "".join(lines[600:])
    evidence = row(642, "held")
    data = (head + evidence + tail).encode()
    spool = _ContentSpool("command stderr")
    spool.append(data.decode())

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    start = len(head.encode())
    assert preview["middle_excerpts"] == [
        {"content": evidence, "start_byte": start, "end_byte": start + len(evidence.encode())},
    ]
    assert cached_path(preview["handle"])[0].read_bytes() == data


def test_content_spool_learns_mixed_layouts_and_shows_unrepresented_examples(monkeypatch):
    """The edge display can stay short when recurring formats need more examples to learn."""
    monkeypatch.setattr(content_module, "_MIDDLE_EDGE_BYTES", 96)

    def row(number, layout=0):
        """Vary the structure of two fields independently within the same message."""
        first = (f"[key{number:010x}]", f"key={number:010x}")[layout // 2]
        second = (f"ref-{number:012x}", f"ref/{number:012x}")[layout % 2]
        return f"{first} worker checkpoint completed {second}\n"

    leading = "".join(row(number) for number in range(24))
    rows = [row(number, number % 4) for number in range(24, 1224)]
    trailing = "".join(row(number) for number in range(1224, 1248))
    evidence = "configured capacity could not satisfy the request\n"
    head = leading + "".join(rows[:600])
    data = (head + evidence + "".join(rows[600:]) + trailing).encode()
    spool = _ContentSpool("command stderr")
    spool.append(data.decode())

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    examples = "".join(rows[1:4])
    first = len(leading + rows[0])
    assert preview["middle_excerpts"] == [
        {"content": examples, "start_byte": first, "end_byte": first + len(examples)},
        {"content": evidence, "start_byte": len(head), "end_byte": len(head + evidence)},
    ]
    assert 0 < preview["included_bytes"] <= 96
    assert preview["content"].encode() == data[: preview["included_bytes"]]
    assert cached_path(preview["handle"])[0].read_bytes() == data


def test_content_spool_does_not_group_lines_with_insufficient_fixed_context():
    """Multiple changing fields need fixed text to establish a recurring layout."""
    data = "".join(f"entry R-{number:08x} K-{number * 7919:09x}\n" for number in range(1200))
    spool = _ContentSpool("command stderr")
    spool.append(data)

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    assert "middle_excerpts" not in preview
    assert data.startswith(preview["content"])
    assert data.endswith(preview["tail"]["content"])


def test_content_spool_keeps_word_and_short_number_changes_as_distinct_evidence():
    """Recurring line layouts cannot mask variable words or short numeric outcomes."""
    updates = "".join(
        f"central worker phase {word} with limit {number}\n"
        for word, number in zip(("preparing", "accepting", "executing", "finishing"), range(2, 6))
    )
    word_change = "central worker phase rejecting with limit 4\n"
    number_change = "central worker phase accepting with limit 7\n"
    head = updates * 100
    spool = _ContentSpool("command stderr")
    spool.append(head + word_change + number_change + head)

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    evidence = word_change + number_change
    assert preview["middle_excerpts"] == [
        {"content": evidence, "start_byte": len(head), "end_byte": len(head) + len(evidence)},
    ]


def test_content_spool_keeps_variations_when_the_preview_has_too_few_examples():
    """Two distinct values in the edges do not establish a recurring field."""
    updates = "worker selected [ref-1234A]\nworker selected [ref-9876Z]\n"
    evidence = "worker selected [ref-0042K]\n"
    head = updates * 200
    spool = _ContentSpool("command stderr")
    spool.append(head + evidence + head)

    preview = spool.stream_result(capture_complete=True, include_middle=True)

    assert preview["middle_excerpts"] == [
        {"content": evidence, "start_byte": len(head), "end_byte": len(head) + len(evidence)},
    ]


@pytest.mark.parametrize("limit", ["bytes", "lines", "long_line", "distinct", "incomplete"])
def test_content_spool_keeps_edges_when_distinct_middle_cannot_fit(limit, monkeypatch):
    """Keep the original edges when an optional middle scan exceeds its limits."""
    noise = "task progress\n" * 2000
    middle = "different context\n"
    complete = limit != "incomplete"
    if limit == "bytes":
        monkeypatch.setattr(content_module, "_MIDDLE_SCAN_BYTES", 8192)
    elif limit == "lines":
        monkeypatch.setattr(content_module, "_MIDDLE_SCAN_LINES", 500)
    elif limit == "long_line":
        middle = "x" * 4000 + "\n"
    elif limit == "distinct":
        middle = "".join(f"entry {index}\n" for index in range(400))
    spool = _ContentSpool("command stderr")
    spool.append(noise + middle + noise)

    preview = spool.stream_result(complete, include_middle=True)

    assert "middle_excerpts" not in preview
    assert noise.startswith(preview["content"])
    if complete:
        assert noise.endswith(preview["tail"]["content"])
    else:
        assert "tail" not in preview


@pytest.mark.parametrize("capture", [b"", b"short capture", None])
def test_middle_preview_is_optional_when_the_extra_read_cannot_complete(monkeypatch, capture):
    """An unavailable or incomplete optional scan does not change the captured result."""
    from io import BytesIO
    from pathlib import Path

    spool = _ContentSpool("command stderr")
    spool.append("checkpoint\n" * 3000)
    standard = spool.stream_result(capture_complete=True, include_middle=True)
    original_open = Path.open
    calls = 0

    def open_preview(path, *args, **kwargs):
        nonlocal calls
        if path == spool.path:
            calls += 1
            if calls == 3:
                if capture is not None:
                    return BytesIO(capture)
                raise OSError("Preview read failed")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_preview)

    assert spool.stream_result(capture_complete=True, include_middle=True) == standard


def test_read_bounded_text_requires_boolean_nul_policy(tmp_path):
    """NUL allowance is an explicit boolean instead of a truthy coercion."""
    source = tmp_path / "source.txt"
    source.write_text("content", encoding="utf-8")
    with pytest.raises(TypeError, match="allow_nul"):
        read_bounded_text(source, allow_nul=1)


@pytest.mark.parametrize(
    ("ranges", "message"),
    [
        ({"start_byte": 1, "start_line": 1}, "either start_byte or start_line"),
        ({"start_byte": 1, "start_line": 2}, "either start_byte or start_line"),
        ({"start_byte": -1, "start_line": None}, "start_byte must be non-negative"),
        ({"start_line": 0}, "start_line must be at least 1"),
        ({"max_lines": 0}, "max_lines must be at least 1"),
        ({"max_bytes": 0}, "max_bytes must be between"),
        ({"max_bytes": constants.MAX_TOOL_CONTENT_BYTES + 1}, "max_bytes must be between"),
    ],
)
def test_bounded_text_rejects_invalid_ranges(tmp_path, ranges, message):
    """Every invalid line and byte range fails with a precise validation error."""
    source = tmp_path / "source.txt"
    source.write_text("content", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        read_bounded_text(source, **ranges)


def test_bounded_text_defaults_when_both_start_positions_are_null(tmp_path):
    """Null start positions fall back to the first logical line."""
    source = tmp_path / "source.txt"
    source.write_text("line", encoding="utf-8")

    result = read_bounded_text(source, start_byte=None, start_line=None)

    assert result["start_line"] == 1
    assert result["content"] == "line"


@pytest.mark.parametrize(
    ("text", "budget", "has_tail"),
    [
        ("start of the file\n" + "middle\n" * 24 + "end of the file\n", 32, True),
        ("😀text in the middle with an ordinary ending", 4, False),
        ("start of the file with a unicode ending 😀", 32, False),
    ],
)
def test_text_preview_shares_an_explicit_byte_ceiling(tmp_path, text, budget, has_tail):
    """Keep both excerpts within one limit and omit a suffix that cannot fit."""
    source = tmp_path / "source.txt"
    data = text.encode("utf-8")
    source.write_bytes(data)

    page = read_bounded_text(source, preview=True, max_bytes=budget)

    assert page["content"].encode() == data[: page["end_byte"]]
    assert page["next_start_byte"] == page["end_byte"]
    assert "requested_max_bytes" not in page
    assert ("tail" in page) is has_tail
    displayed = page["included_bytes"]
    if has_tail:
        tail = page["tail"]
        assert page["end_byte"] < tail["start_byte"] < tail["end_byte"] == len(data)
        assert tail["content"].encode() == data[tail["start_byte"] :]
        displayed += len(tail["content"].encode())
    assert displayed <= budget


def test_bounded_text_accepts_equivalent_byte_and_line_origins(tmp_path):
    """Byte zero and line one normalize to legitimate byte-oriented access."""
    source = tmp_path / "source.txt"
    source.write_text("line", encoding="utf-8")

    result = read_bounded_text(source, start_byte=0, start_line=1)

    assert result["content"] == "line"
    assert result["start_byte"] == 0
    assert "start_line" not in result


def test_bounded_text_prefers_line_mode_when_the_shared_origin_has_a_line_limit(tmp_path):
    """An explicit line limit selects line semantics at byte zero and line one."""
    source = tmp_path / "source.txt"
    source.write_text("first\nsecond\n", encoding="utf-8")

    result = read_bounded_text(source, start_byte=0, start_line=1, max_lines=1)

    assert result["content"] == "first\n"
    assert result["start_line"] == 1
    assert result["end_line"] == 1
    assert result["next_start_line"] == 2
    assert result["truncation_reason"] == "lines"


def test_bounded_text_accepts_byte_zero_as_the_default_for_a_later_line(tmp_path):
    """A neutral byte offset leaves a selected later line and its continuation intact."""
    source = tmp_path / "source.txt"
    source.write_text("first\nsecond\nthird\n", encoding="utf-8")

    result = read_bounded_text(source, start_byte=0, start_line=2, max_lines=1)

    assert result["content"] == "second\n"
    assert result["start_line"] == 2
    assert result["next_start_line"] == 3


def test_bounded_text_applies_both_ceilings_to_byte_started_reads(tmp_path):
    """Byte-started reads stop at whichever explicit line or byte ceiling is reached first."""
    source = tmp_path / "source.txt"
    source.write_text("skip\nfirst\nsecond\nthird\n", encoding="utf-8")

    line_first = read_bounded_text(
        source,
        start_byte=5,
        start_line=None,
        max_lines=1,
        max_bytes=100,
    )
    byte_first = read_bounded_text(source, start_byte=5, start_line=None, max_lines=2, max_bytes=3)

    assert line_first["content"] == "first\n"
    assert line_first["truncation_reason"] == "lines"
    assert line_first["next_start_byte"] == 11
    assert "next_start_line" not in line_first
    assert byte_first["content"] == "fir"
    assert byte_first["truncation_reason"] == "bytes"
    assert byte_first["next_start_byte"] == 8


def test_bounded_text_trims_utf8_safely_in_byte_resumable_mode(tmp_path):
    """Byte-resumable reads stop before an incomplete UTF-8 character."""
    source = tmp_path / "source.txt"
    source.write_text("a€b", encoding="utf-8")

    first = read_bounded_text(source, max_bytes=3)
    second = read_bounded_text(
        source,
        start_byte=first["next_start_byte"],
        start_line=None,
        max_bytes=4,
    )

    assert first["content"] == "a"
    assert first["end_byte"] == 1
    assert second["content"] == "€b"
    with pytest.raises(ValueError, match="not valid UTF-8"):
        read_bounded_text(source, start_byte=2, start_line=None)


@pytest.mark.parametrize("character", ["é", "€", "😀"])
def test_bounded_text_completes_a_character_that_exceeds_the_requested_limit(tmp_path, character):
    """A small byte limit advances by one whole character and reports its adjustment."""
    source = tmp_path / "source.txt"
    source.write_text("a" + character + "z", encoding="utf-8")
    result = read_bounded_text(source, start_byte=1, start_line=None, max_bytes=1)

    assert result["content"] == character
    assert result["requested_max_bytes"] == 1
    assert result["effective_max_bytes"] == len(character.encode("utf-8"))
    assert result["next_start_byte"] == 1 + len(character.encode("utf-8"))
    resumed = read_bounded_text(source, start_byte=result["next_start_byte"], start_line=None)
    assert resumed["content"] == "z"


def test_bounded_text_rejects_incomplete_utf8_at_end_of_file(tmp_path):
    """An incomplete final sequence is invalid text rather than a resumable range."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"prefix\xe2\x82")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        read_bounded_text(source)


@pytest.mark.parametrize("data", [b"\xe2\x82", b"\xe2x"])
def test_bounded_text_rejects_invalid_character_when_expanding_a_page(tmp_path, data):
    """Automatic character completion rejects truncated and malformed sequences."""
    source = tmp_path / "source.txt"
    source.write_bytes(data)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        read_bounded_text(source, max_bytes=1)


def test_bounded_text_has_no_default_line_limit(tmp_path):
    """Default reads continue beyond 200 lines until EOF or the byte ceiling."""
    source = tmp_path / "source.txt"
    content = "line\n" * 300
    source.write_text(content, encoding="utf-8")

    result = read_bounded_text(source)

    assert result["content"] == content
    assert result["truncated"] is False


def test_bounded_text_preserves_line_boundaries_at_the_byte_ceiling(tmp_path):
    """Line reads continue at the next line and automatically expand for the first line."""
    source = tmp_path / "source.txt"
    source.write_text("first\nsecond\n", encoding="utf-8")

    bounded = read_bounded_text(source, max_bytes=8, preserve_line_boundaries=True)
    oversized = read_bounded_text(source, start_line=2, max_bytes=3, preserve_line_boundaries=True)

    assert bounded["content"] == "first\n"
    assert bounded["truncation_reason"] == "bytes"
    assert bounded["next_start_line"] == 2
    assert oversized["content"] == "second\n"
    assert oversized["requested_max_bytes"] == 3
    assert oversized["effective_max_bytes"] == len(b"second\n")
    assert oversized["truncated"] is False


def test_bounded_text_seeks_directly_to_a_requested_line(tmp_path):
    """Line-oriented reads begin exactly after the preceding newline."""
    source = tmp_path / "source.txt"
    source.write_text("first\nsecond\n", encoding="utf-8")

    result = read_bounded_text(source, start_line=2)

    assert result["content"] == "second\n"
    assert result["start_byte"] == 6


def test_bounded_text_handles_lines_beyond_eof_and_embedded_binary_data(tmp_path):
    """Line scanning stops at EOF and binary markers are rejected wherever selected."""
    text = tmp_path / "text.txt"
    text.write_text("one\n", encoding="utf-8")
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"x" * 8_192 + b"\0")

    beyond = read_bounded_text(text, start_line=4)
    with pytest.raises(ValueError, match="start_byte is beyond the end"):
        read_bounded_text(text, start_byte=text.stat().st_size + 1, start_line=None)

    assert beyond["content"] == ""
    assert beyond["end_line"] == 1
    with pytest.raises(ValueError, match="binary"):
        read_bounded_text(binary, start_byte=8_192, start_line=None)


def test_markdown_sections_require_continuation_offsets_within_their_bounds(tmp_path):
    """Explicit section range starts cannot read before the heading or into its sibling."""
    source = tmp_path / "source.md"
    text = "# Before\nFirst.\n\n## Setup\nSelected.\n\n## Next\nOutside.\n"
    source.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="before the selected Markdown section"):
        read_bounded_text(source, section="setup", start_line=2)
    with pytest.raises(ValueError, match="outside the selected Markdown section"):
        read_bounded_text(
            source,
            section="setup",
            start_byte=text.index("## Next"),
            start_line=None,
        )


def test_markdown_section_read_rejects_a_truncated_source(tmp_path, monkeypatch):
    """A heading located before a concurrent truncation cannot yield a valid page."""
    source = tmp_path / "source.md"
    source.write_text("## Setup\nSelected.\n", encoding="utf-8")
    section_bounds = content_module.markdown_section_bounds

    def truncate_after_lookup(content, fragment):
        """Truncate the open inode after resolving its section boundaries."""
        bounds = section_bounds(content, fragment)
        source.write_bytes(b"")
        return bounds

    monkeypatch.setattr(content_module, "markdown_section_bounds", truncate_after_lookup)
    with source.open("rb", buffering=0) as stream, pytest.raises(ValueError, match="File changed"):
        read_bounded_text_stream(stream, section="setup")


@pytest.mark.parametrize("include_version", [False, True])
def test_bounded_reads_include_source_versions_only_when_requested(tmp_path, include_version):
    """A partial UTF-8 page includes the complete source identity when requested."""
    source = tmp_path / "source.txt"
    source.write_text("visible\nnot returned\n", encoding="utf-8")
    result = read_bounded_text(source, max_lines=1, include_version=include_version)

    assert result["content"] == "visible\n"
    if include_version:
        assert result["version"] == content_digest("visible\nnot returned\n")
    else:
        assert "version" not in result
    assert result["truncated"] is True


def test_versioned_reads_reject_changes_during_snapshot_capture(tmp_path, monkeypatch):
    """Content cannot be paired with a digest captured after a concurrent save."""
    source = tmp_path / "source.txt"
    source.write_text("before", encoding="utf-8")

    def changed_digest(stream, algorithm):
        """Change the source after reading its bounded text and before hashing it."""
        source.write_text("after", encoding="utf-8")
        return file_digest(stream, algorithm)

    monkeypatch.setattr("loop.utils.content.file_digest", changed_digest)
    with pytest.raises(ValueError, match="File changed while reading; read it again"):
        read_bounded_text(source, include_version=True)
