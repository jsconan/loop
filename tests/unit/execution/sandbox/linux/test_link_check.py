"""Verify the protected Linux batch verifier's binding and exact request data."""

import errno
import os
import struct
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.linux import link_check


@pytest.mark.parametrize("case", ["absent", "no-symbol", "incompatible", "changed-authority"])
def test_link_batch_verifier_requires_original_native_authority(monkeypatch, case):
    """Use scalar verification when unavailable and propagate original authority drift."""
    artifact = Mock()
    artifact.open_verified.return_value = nullcontext(7)
    load = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(link_check.ctypes, "CDLL", load)
    if case == "incompatible":
        load.side_effect = OSError(errno.ENOEXEC, "incompatible library")
    if case == "changed-authority":
        artifact.open_verified.side_effect = ValueError("original authority changed")
        with (
            pytest.raises(ValueError, match="original authority changed"),
            link_check.link_batch_verifier(artifact, 123),
        ):
            pytest.fail("a changed artifact exposed a verifier")
        load.assert_not_called()
        return

    with link_check.link_batch_verifier(None if case == "absent" else artifact, 123) as verify:
        assert verify is None
    if case == "absent":
        load.assert_not_called()
    else:
        artifact.open_verified.assert_called_once_with(deadline=123)
        load.assert_called_once_with("/proc/self/fd/7")


@pytest.mark.parametrize("case", ["empty", "single", "parallel", "stale", "thread-refused"])
def test_link_batch_verifier_checks_exact_names_and_nanos(monkeypatch, case):
    """Pass complete no-follow evidence and report when ordinary verification must retry."""
    file = Mock()
    file.open_verified.return_value = nullcontext(7)
    captured = {}

    def native(states, count, names, size, deadline):
        """Read the original compiled verifier's fixed-width inputs."""
        assert size == len(names) and deadline == 123_000_000_000
        assert names.endswith(b"\x00")
        values = list(struct.iter_unpack("=9Q", states))
        assert count == len(values)
        pending = iter(names[:-1].split(b"\x00"))
        for *state, length in values:
            captured[tuple(state)] = tuple(os.fsdecode(next(pending)) for _ in range(length))
        assert next(pending, None) is None
        return errno.ESTALE if case == "stale" else 0

    monkeypatch.setattr(
        link_check.ctypes,
        "CDLL",
        lambda _path: SimpleNamespace(loop_verify_link_states=native),
    )
    if case == "thread-refused":
        monkeypatch.setattr(link_check, "ThreadPoolExecutor", Mock(side_effect=RuntimeError))
    count = {"empty": 0, "single": 1}.get(case, 7)
    batch = [
        ((1, index, 0o100644, 1000, 1000, 2, -11, 12), (f"/foo/{index}", f"/peer/é-{index}"))
        for index in range(count)
    ]
    with link_check.link_batch_verifier(file, 123) as verify:
        assert verify(batch, 123) is (case not in {"stale", "thread-refused"})
    expected = (
        {}
        if case == "thread-refused"
        else {tuple(value % (1 << 64) for value in state): names for state, names in batch}
    )
    assert captured == expected
