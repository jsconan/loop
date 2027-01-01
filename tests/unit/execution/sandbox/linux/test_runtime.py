"""Verify Linux request admission, transport and confined execution."""

import base64
import errno
import io
import json
import os
import select
import time
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from loop.execution.sandbox.contracts import NATIVE_REQUEST_FIELDS, SandboxOutcome, SandboxRequest
from loop.execution.sandbox.linux import host as linux_host
from loop.execution.sandbox.linux import runtime as linux_runtime

from .helpers import publish

_WIRE_REQUEST = json.dumps(
    {
        "schema": 1,
        "request": {
            **dict.fromkeys(
                set(NATIVE_REQUEST_FIELDS)
                - {
                    "review_egress",
                    "hardlink_source_identities",
                    "workspace_executable_identities",
                    "egress_origins",
                    "write_files",
                    "_write_file_identities",
                },
            ),
            "policy_version": linux_runtime.NATIVE_POLICY_VERSION,
            "workspace": "/tmp",
            "read_roots": [],
            "write_roots": [],
            "executable_identities": [],
        },
    },
).encode()


@pytest.fixture(autouse=True)
def runtime_revision(installation, monkeypatch):
    """Include current native namespace semantics in each isolated retained installation."""
    record, arguments = installation
    boot = record.parent / linux_runtime.BOOT_FILENAME
    boot.write_bytes(b"boot entry")
    boot.chmod(0o444)
    arguments[-1][linux_runtime.BOOT_FILENAME] = linux_host.bind_host_file(boot)
    launcher = record.parent / linux_runtime.PYTHON_LAUNCHER_FILENAME
    launcher.write_bytes(b"protected Python launcher")
    launcher.chmod(0o555)
    arguments[-1][linux_runtime.PYTHON_LAUNCHER_FILENAME] = linux_host.bind_host_file(launcher)
    monkeypatch.setattr(linux_runtime, "installed_python", Mock(return_value=arguments[6]))
    monkeypatch.setattr(linux_runtime, "discover_tool", Mock(return_value=arguments[6]))
    monkeypatch.setattr(linux_runtime, "require_fixed_bubblewrap", Mock())
    path = record.parent / "loop/execution/sandbox/linux/constants.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(Path(linux_runtime.__file__).with_name("constants.py").read_bytes())
    path.chmod(0o444)
    arguments[-1]["loop/execution/sandbox/linux/constants.py"] = linux_host.bind_host_file(path)
    seccomp = record.parent / linux_runtime._SECCOMP_ARTIFACT
    seccomp.write_bytes(Path(linux_runtime.__file__).with_name("seccomp.py").read_bytes())
    seccomp.chmod(0o444)
    arguments[-1][linux_runtime._SECCOMP_ARTIFACT] = linux_host.bind_host_file(seccomp)
    contracts = record.parent / linux_runtime._WIRE_ARTIFACT
    contracts.write_bytes(
        Path(linux_runtime.__file__).parents[1].joinpath("contracts.py").read_bytes(),
    )
    contracts.chmod(0o444)
    arguments[-1][linux_runtime._WIRE_ARTIFACT] = linux_host.bind_host_file(contracts)


@pytest.mark.parametrize(
    "source",
    [
        None,
        b"",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = False\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nNATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\n",
        b"if True:\n    NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 =\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nNATIVE_SCOPED_SOCKET_FAMILIES_V1 = False\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nif True:\n    NATIVE_SCOPED_SOCKET_FAMILIES_V1 = True\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nNATIVE_SCOPED_SOCKET_FAMILIES_V1 = True\nNATIVE_SCOPED_SOCKET_FAMILIES_V1 = True\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nNATIVE_SCOPED_SOCKET_FAMILIES_V1 = True\nimport other as NATIVE_SCOPED_SOCKET_FAMILIES_V1\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nNATIVE_SCOPED_SOCKET_FAMILIES_V1 = True\nfrom other import *\n",
        b"NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1 = True\nNATIVE_SCOPED_SOCKET_FAMILIES_V1 = True\ndef NATIVE_SCOPED_SOCKET_FAMILIES_V1(): pass\n",
    ],
)
def test_missing_unix_isolation_is_unavailable_before_transport(installation, monkeypatch, source):
    """An older or ambiguous protected receiver cannot silently run without Unix isolation."""
    record, arguments = installation
    artifact = arguments[-1].pop(linux_runtime._SECCOMP_ARTIFACT)
    if source is not None:
        artifact.path.chmod(0o644)
        artifact.path.write_bytes(source)
        artifact.path.chmod(0o444)
        arguments[-1][linux_runtime._SECCOMP_ARTIFACT] = linux_host.bind_host_file(artifact.path)
    else:
        artifact.path.unlink()
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    transport = Mock()
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)
    with pytest.raises(linux_runtime.NativeRepairRequired, match="Unix socket isolation"):
        linux_runtime.exchange_installed_request(record, b"request", 50)
    transport.assert_not_called()


@pytest.mark.parametrize("case", ["oversized", "short-read"])
def test_unix_isolation_refuses_unbounded_or_incomplete_capability_reads(monkeypatch, case):
    """The retained capability is unavailable when its bounded read is incomplete."""
    size = linux_runtime.MAX_NATIVE_SETUP_BYTES + 1 if case == "oversized" else 10
    artifact = SimpleNamespace(identity=(0, 0, 0, 0, size), open_verified=Mock())
    artifact.open_verified.return_value = nullcontext(9)
    monkeypatch.setattr(linux_runtime.os, "pread", Mock(return_value=b"short"))
    installed = SimpleNamespace(artifacts={linux_runtime._SECCOMP_ARTIFACT: artifact})
    assert not linux_runtime._has_unix_isolation(installed, None)
    assert artifact.open_verified.call_count == (case == "short-read")


def test_unix_isolation_reuses_parsed_bytes_with_live_authority(installation, monkeypatch):
    """Repeated launches verify the live Unix isolation source without reparsing it."""
    record, arguments = installation
    artifact = arguments[-1][linux_runtime._SECCOMP_ARTIFACT].path
    artifact.chmod(0o644)
    source = artifact.read_bytes() + f"\n# {record.parent.parent.name}\n".encode()
    artifact.write_bytes(source)
    artifact.chmod(0o444)
    arguments[-1][linux_runtime._SECCOMP_ARTIFACT] = linux_host.bind_host_file(artifact)
    publish(installation)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    exchange = Mock(return_value=b"original response")
    monkeypatch.setattr(linux_runtime, "exchange_request", exchange)
    parse = Mock(wraps=linux_runtime.ast.parse)
    monkeypatch.setattr(linux_runtime.ast, "parse", parse)

    for _ in range(2):
        assert linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50) == (
            b"original response"
        )
    assert sum(entry.args == (source,) for entry in parse.call_args_list) == 1
    artifact.chmod(0o644)
    artifact.write_bytes(b"changed protected artifact\n")
    artifact.chmod(0o444)
    with pytest.raises(ValueError, match="changed|differs"):
        linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50)
    assert exchange.call_count == 2


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "oversized",
        "short",
        "syntax",
        "nested",
        "multiple-targets",
        "not-tuple",
        "empty-schemas",
        "too-many",
        "wrong-type",
        "duplicate",
        "non-ascii",
        "empty-name",
        "long-name",
        "zero-schema",
        "large-schema",
        "unknown-optional",
        "unknown-absent",
    ],
)
def test_wire_capabilities_reject_malformed_protected_declarations(monkeypatch, case):
    """Malformed, incomplete or unbounded installed declarations never enable transport."""
    declarations = {
        "NATIVE_REQUEST_SCHEMAS": (1, 2),
        "NATIVE_REQUEST_FEATURES": ("feature",),
        "NATIVE_REQUEST_FIELDS": ("source", "execution_source"),
        "NATIVE_REQUEST_OPTIONAL_FIELDS": (),
        "NATIVE_REQUEST_SCHEMA2_ABSENT_FIELDS": ("execution_source",),
        "NATIVE_RESULT_SCHEMAS": (1,),
        "NATIVE_POLICY_CAPABILITIES": ("linux-native-v1", "unix-host-isolation-v1"),
    }
    if case == "not-tuple":
        declarations["NATIVE_REQUEST_SCHEMAS"] = [1]
    elif case == "empty-schemas":
        declarations["NATIVE_REQUEST_SCHEMAS"] = ()
    elif case == "too-many":
        declarations["NATIVE_REQUEST_SCHEMAS"] = tuple(range(1, 66))
    elif case == "wrong-type":
        declarations["NATIVE_REQUEST_SCHEMAS"] = (True,)
    elif case == "duplicate":
        declarations["NATIVE_REQUEST_SCHEMAS"] = (1, 1)
    elif case in {"non-ascii", "empty-name", "long-name"}:
        declarations["NATIVE_REQUEST_FEATURES"] = (
            {"non-ascii": "é", "empty-name": "", "long-name": "x" * 101}[case],
        )
    elif case in {"zero-schema", "large-schema"}:
        declarations["NATIVE_REQUEST_SCHEMAS"] = (0 if case == "zero-schema" else 65536,)
    elif case == "unknown-optional":
        declarations["NATIVE_REQUEST_OPTIONAL_FIELDS"] = ("unknown",)
    elif case == "unknown-absent":
        declarations["NATIVE_REQUEST_SCHEMA2_ABSENT_FIELDS"] = ("unknown",)
    source = "\n".join(f"{name} = {value!r}" for name, value in declarations.items())
    if case == "syntax":
        source += "\ninvalid =\n"
    elif case == "nested":
        source = source.replace(
            "NATIVE_RESULT_SCHEMAS = (1,)",
            "if True:\n    NATIVE_RESULT_SCHEMAS = (1,)",
        )
    elif case == "multiple-targets":
        source = source.replace(
            "NATIVE_RESULT_SCHEMAS = (1,)",
            "other = NATIVE_RESULT_SCHEMAS = (1,)",
        )
    data = source.encode()
    size = linux_runtime.MAX_NATIVE_SETUP_BYTES + 1 if case == "oversized" else len(data)
    artifact = SimpleNamespace(identity=(0, 0, 0, 0, size), open_verified=Mock())
    artifact.open_verified.return_value = nullcontext(9)
    monkeypatch.setattr(
        linux_runtime.os,
        "pread",
        Mock(return_value=data[:-1] if case == "short" else data),
    )
    installed = SimpleNamespace(
        artifacts={} if case == "missing" else {linux_runtime._WIRE_ARTIFACT: artifact},
    )
    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="wire capabilities"):
        linux_runtime._wire_capabilities(installed, None)


def test_wire_capabilities_reuse_parsed_bytes_with_live_authority(installation, monkeypatch):
    """Equivalent source avoids a second parse while every lookup verifies the artifact."""
    _, arguments = installation
    name = linux_runtime._WIRE_ARTIFACT
    bound = arguments[-1][name]
    verify = Mock(wraps=bound.open_verified)
    artifact = SimpleNamespace(identity=bound.identity, open_verified=verify)
    installed = SimpleNamespace(artifacts={name: artifact})
    parse = Mock(wraps=linux_runtime.ast.parse)
    monkeypatch.setattr(linux_runtime.ast, "parse", parse)
    linux_runtime._parse_wire_capabilities.cache_clear()

    first = linux_runtime._wire_capabilities(installed, None)
    parse.reset_mock()
    assert linux_runtime._wire_capabilities(installed, None) is first
    parse.assert_not_called()
    assert verify.call_count == 2
    verify.side_effect = ValueError("retained source changed")
    with pytest.raises(ValueError, match="retained source changed"):
        linux_runtime._wire_capabilities(installed, None)
    linux_runtime._parse_wire_capabilities.cache_clear()


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff",
        b"[]",
        b"{}",
        b'{"schema":true,"request":{}}',
        b'{"schema":1,"schema":1,"request":{}}',
    ],
)
def test_wire_negotiation_rejects_invalid_envelopes_before_transport(installation, payload):
    """Malformed and duplicate-key request frames are never sent to the receiver."""
    _record, arguments = installation
    installed = SimpleNamespace(artifacts=arguments[-1])
    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="wire format"):
        linux_runtime._require_wire_capabilities(installed, payload, None)


@pytest.mark.parametrize("length", [1, 40000])
def test_wire_negotiation_accepts_real_supported_roundtrips(installation, tmp_path, length):
    """Both wire schemas negotiate and restore real bound request authority."""
    _record, arguments = installation
    request = SandboxRequest.create(
        source="x" * length,
        cwd=tmp_path,
        workspace=tmp_path,
        read_roots=(),
        write_roots=(tmp_path,),
        network=False,
        environment={"PATH": "/usr/bin:/bin"},
        policy_version=linux_runtime.NATIVE_POLICY_VERSION,
        deadline=time.monotonic() + 60,
        workspace_id="wire-roundtrip",
    )
    payload = request.to_wire()
    assert json.loads(payload)["schema"] == (1 if length == 1 else 2)
    linux_runtime._require_wire_capabilities(
        SimpleNamespace(artifacts=arguments[-1]),
        payload,
        None,
    )
    assert SandboxRequest.from_wire(payload) == request


@pytest.mark.parametrize(
    "missing",
    [
        None,
        "wire-field",
        "identities",
        "feature",
        "artifact",
        "origin-field",
        "origin-feature",
        "proxy-feature",
        "temporary-feature",
        "filesystem-feature",
        "kernel-denials-feature",
        "kernel-denials-field",
        "kernel-denials-schema",
    ],
)
def test_installed_optional_support_requires_authenticated_fields_and_features(
    installation,
    missing,
):
    """An earlier receiver remains usable without advertising unavailable optional scopes."""
    record, arguments = installation
    if missing == "artifact":
        arguments[-1].pop(linux_runtime._WIRE_ARTIFACT).path.unlink()
    elif missing:
        artifact = arguments[-1][linux_runtime._WIRE_ARTIFACT]
        declaration = {
            "wire-field": b'    "write_files",\n',
            "identities": b'    "_write_file_identities",\n',
            "feature": b'    "sandbox-exact-write-files-v1",\n',
            "origin-field": b'    "review_egress",\n',
            "origin-feature": b'    "live-origin-review-v1",\n',
            "proxy-feature": b'    "mediated-egress-v1",\n',
            "temporary-feature": b'    "private-temporary-hardlink-sources-v1",\n',
            "filesystem-feature": b'    "filesystem-hardlink-sources-v1",\n',
            "kernel-denials-feature": b'    "receiver-kernel-denials-v1",\n',
            "kernel-denials-field": b'    "kernel_denials",\n',
            "kernel-denials-schema": b"NATIVE_RESULT_SCHEMAS = (1, 2)",
        }[missing]
        replacement = b"NATIVE_RESULT_SCHEMAS = (1,)" if missing == "kernel-denials-schema" else b""
        source = artifact.path.read_bytes().replace(declaration, replacement)
        artifact.path.chmod(0o644)
        artifact.path.write_bytes(source)
        artifact.path.chmod(0o444)
        arguments[-1][linux_runtime._WIRE_ARTIFACT] = linux_host.bind_host_file(artifact.path)
    publish(installation)

    assert linux_runtime.installed_optional_support(record) == (
        missing not in {"wire-field", "identities", "feature", "artifact"},
        missing != "artifact",
        missing not in {"artifact", "origin-field", "origin-feature", "proxy-feature"},
        missing not in {"artifact", "temporary-feature"},
        missing not in {"artifact", "filesystem-feature"},
        missing
        not in {
            "artifact",
            "kernel-denials-feature",
            "kernel-denials-field",
            "kernel-denials-schema",
        },
    )
    if missing in {"wire-field", "identities", "feature"}:
        installed = SimpleNamespace(artifacts=arguments[-1])
        linux_runtime._require_wire_capabilities(installed, _WIRE_REQUEST, None)


@pytest.mark.parametrize(
    "case",
    [
        "baseline",
        "schema2",
        "missing-optional-feature",
        "new-optional",
        "new-required",
        "new-request-schema",
        "new-feature",
        "new-result-schema",
        "unrelated-declaration",
        "alias-not-needed",
        "alias-identical",
        "alias-required",
        "schema2-extra-field",
        "extra-envelope",
        "missing-policy",
        "different-policy",
        "unsupported-schema",
        "unknown-request-schema",
        "missing-baseline-schema",
        "unsupported-result",
        "unknown-field",
        "missing-field",
        "missing-identities",
        "wrong-identities",
        "wrong-identity-row",
        "short-identity-row",
        "wrong-identity-spelling",
        "wrong-identity-target",
        "unavailable-feature",
        "undeclared",
        "ambiguous",
        "egress-feature",
        "live-review-feature",
        "ingress-feature",
        "exact-file-feature",
        "hardlink-feature",
        "terminal-feature",
        "local-feature",
        "live-output-feature",
        "hard-policy-feature",
        "kernel-denials",
        "kernel-denials-feature",
        "kernel-denials-schema",
        "kernel-denials-legacy-compact",
        "protected-host-feature",
    ],
)
def test_wire_negotiation_rejects_unsupported_requests_before_transport(
    installation,
    monkeypatch,
    case,
):
    """Negotiate the encoded request and all possible results against retained capabilities."""
    record, arguments = installation
    artifact = arguments[-1][linux_runtime._WIRE_ARTIFACT]
    source = artifact.path.read_bytes()
    optional_fields = (
        b"NATIVE_REQUEST_OPTIONAL_FIELDS = (\n"
        b'    "hardlink_source_identities",\n'
        b'    "workspace_executable_identities",\n'
        b'    "egress_origins",\n'
        b'    "review_egress",\n'
        b'    "stream_output",\n'
        b'    "runtime_timeout",\n'
        b'    "cleanup_proof",\n'
        b'    "kernel_denials",\n'
        b'    "terminal",\n'
        b'    "local_network",\n'
        b'    "hard_denied_paths",\n'
        b'    "protected_host_roots",\n'
        b'    "permission_revision",\n'
        b'    "ingress_port",\n'
        b'    "write_files",\n'
        b'    "_write_file_identities",\n'
        b")"
    )
    assert optional_fields in source
    envelope = json.loads(_WIRE_REQUEST)
    if case in {"schema2", "schema2-extra-field", "unsupported-schema"}:
        envelope["schema"] = 2
        del envelope["request"]["execution_source"]
    if case == "schema2-extra-field":
        envelope["request"]["execution_source"] = "unexpected"
    if case == "extra-envelope":
        envelope["unexpected"] = True
    if case == "missing-policy":
        source = source.replace(b'"unix-host-isolation-v1"', b'"unrelated-policy"', 1)
    if case == "different-policy":
        envelope["request"]["policy_version"] = "other-native-v1"
    if case == "new-optional":
        source = source.replace(
            b"NATIVE_REQUEST_FIELDS = (",
            b'NATIVE_REQUEST_FIELDS = (\n    "new_optional",',
            1,
        )
        source = source.replace(
            optional_fields,
            optional_fields.replace(b")", b'    "new_optional",\n)'),
        )
    if case == "new-required":
        source = source.replace(
            b"NATIVE_REQUEST_FIELDS = (",
            b'NATIVE_REQUEST_FIELDS = (\n    "new_required",',
            1,
        )
    if case == "new-request-schema":
        source = source.replace(
            b"NATIVE_REQUEST_SCHEMAS = (1, 2)",
            b"NATIVE_REQUEST_SCHEMAS = (1, 2, 3)",
        )
    if case == "new-feature":
        source = source.replace(
            b'    "mediated-egress-v1",\n',
            b'    "mediated-egress-v1",\n    "future-v1",\n',
        )
    if case == "egress-feature":
        envelope["request"]["egress_origins"] = ["http://example.com"]
        source = source.replace(b'    "mediated-egress-v1",\n', b"", 1)
    if case == "terminal-feature":
        envelope["request"]["terminal"] = True
        source = source.replace(b'    "owned-terminal-v1",\n', b"", 1)
    if case == "protected-host-feature":
        envelope["request"]["protected_host_roots"] = ["/fixture/data"]
        source = source.replace(b'    "protected-host-scratch-v1",\n', b"", 1)
    if case == "local-feature":
        envelope["request"]["local_network"] = False
        source = source.replace(b'    "sandbox-local-network-v1",\n', b"", 1)
    if case == "live-output-feature":
        envelope["request"]["stream_output"] = True
        source = source.replace(b'    "live-output-beyond-capture-v1",\n', b"", 1)
    if case in {"alias-not-needed", "alias-identical", "alias-required"}:
        if case == "alias-required":
            envelope["request"]["executable_identities"] = [
                ["awk", "/usr/bin/awk", "/usr/bin/mawk", 1, 2],
            ]
        elif case == "alias-identical":
            envelope["request"]["executable_identities"] = [
                ["awk", "/usr/bin/awk", "/usr/bin/awk", 1, 2],
            ]
        source = source.replace(
            b'    "system-executable-alias-v1",\n',
            b"",
        )
    if case == "unsupported-schema":
        source = source.replace(
            b"NATIVE_REQUEST_SCHEMAS = (1, 2)",
            b"NATIVE_REQUEST_SCHEMAS = (1,)",
        )
    if case == "unknown-request-schema":
        envelope["schema"] = 3
    if case == "missing-baseline-schema":
        source = source.replace(
            b"NATIVE_REQUEST_SCHEMAS = (1, 2)",
            b"NATIVE_REQUEST_SCHEMAS = (2,)",
        )
    if case in {"new-result-schema", "unsupported-result"}:
        versions = b"(1,)" if case == "new-result-schema" else b"(1, 3)"
        source = source.replace(
            b"NATIVE_RESULT_SCHEMAS = (1, 2)",
            b"NATIVE_RESULT_SCHEMAS = " + versions,
        )
    if case == "unknown-field":
        envelope["request"]["future_authority"] = True
    if case == "missing-field":
        del envelope["request"]["network"]
    if case == "missing-identities":
        del envelope["request"]["executable_identities"]
    elif case == "wrong-identities":
        envelope["request"]["executable_identities"] = None
    elif case == "wrong-identity-row":
        envelope["request"]["executable_identities"] = [None]
    elif case == "short-identity-row":
        envelope["request"]["executable_identities"] = [["awk"]]
    elif case == "wrong-identity-spelling":
        envelope["request"]["executable_identities"] = [["awk", None, "/bin/awk", 1, 2]]
    elif case == "wrong-identity-target":
        envelope["request"]["executable_identities"] = [["awk", "/bin/awk", None, 1, 2]]
    if case in {"unavailable-feature", "missing-optional-feature"}:
        if case == "unavailable-feature":
            envelope["request"]["workspace_executable_identities"] = []
        source = source.replace(
            b'    "workspace-executable-identities-v1",\n',
            b"",
        )
        if case == "missing-optional-feature":
            before_fields, marker, fields_source = source.partition(b"NATIVE_REQUEST_FIELDS = (")
            source = (
                before_fields
                + marker
                + fields_source.replace(b'    "workspace_executable_identities",\n', b"", 1)
            )
            source = source.replace(
                optional_fields,
                optional_fields.replace(b'    "workspace_executable_identities",\n', b""),
            )
    if case == "ingress-feature":
        envelope["request"]["ingress_port"] = 8123
        source = source.replace(b'    "attempt-ingress-v1",\n', b"")
    if case == "live-review-feature":
        envelope["request"]["review_egress"] = True
        source = source.replace(b'    "live-origin-review-v1",\n', b"")
    if case == "exact-file-feature":
        envelope["request"]["write_files"] = ["/tmp/.coverage"]
        source = source.replace(b'    "sandbox-exact-write-files-v1",\n', b"")
    if case == "hardlink-feature":
        envelope["request"]["hardlink_source_identities"] = [{"path": "/home/owner/.cache"}]
        source = source.replace(b'    "hardlink-sources-v2",\n', b"")
    if case == "hard-policy-feature":
        source = source.replace(b'    "native-hard-policy-v1",\n', b"")
    if case.startswith("kernel-denials"):
        envelope["request"].update(kernel_denials=True, cleanup_proof=True)
        if case == "kernel-denials-feature":
            source = source.replace(b'    "receiver-kernel-denials-v1",\n', b"")
        if case == "kernel-denials-schema":
            source = source.replace(
                b"NATIVE_RESULT_SCHEMAS = (1, 2)", b"NATIVE_RESULT_SCHEMAS = (1,)"
            )
        if case == "kernel-denials-legacy-compact":
            envelope["schema"] = 2
            envelope["request"].pop("execution_source", None)
            source = source.replace(
                b"NATIVE_REQUEST_SCHEMAS = (1, 2)", b"NATIVE_REQUEST_SCHEMAS = (1,)"
            )
            source = source.replace(b'    "kernel_denials",\n', b"")
    if case == "undeclared":
        source = source.replace(b"NATIVE_RESULT_SCHEMAS = (1, 2)", b"OLD_RESULT_SCHEMAS = (1, 2)")
    if case == "ambiguous":
        source += b"\nNATIVE_RESULT_SCHEMAS = (1,)\n"
    if case == "unrelated-declaration":
        source += b"\nOTHER = 1\n"
    artifact.path.chmod(0o644)
    artifact.path.write_bytes(source)
    artifact.path.chmod(0o444)
    arguments[-1][linux_runtime._WIRE_ARTIFACT] = linux_host.bind_host_file(artifact.path)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    transport = Mock(return_value=b"response")
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)
    payload = json.dumps(envelope).encode()
    if case in {
        "baseline",
        "schema2",
        "missing-optional-feature",
        "new-optional",
        "new-request-schema",
        "new-feature",
        "new-result-schema",
        "alias-not-needed",
        "alias-identical",
        "unrelated-declaration",
        "kernel-denials",
    }:
        assert linux_runtime.exchange_installed_request(record, payload, 50) == b"response"
        transport.assert_called_once_with(arguments[0], receipt, payload, 50)
    else:
        error = (
            linux_runtime.NativeAuditUnavailable
            if case.startswith("kernel-denials-")
            else linux_runtime.NativeFeatureUnavailable
        )
        with pytest.raises(error):
            linux_runtime.exchange_installed_request(record, payload, 50)
        transport.assert_not_called()


def test_incomplete_installation_requires_refresh(installation, monkeypatch):
    """An installation without its required boot owner is refused before transport."""
    record, arguments = installation
    boot = arguments[-1].pop(linux_runtime.BOOT_FILENAME)
    boot.path.unlink()
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    transport = Mock()
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)
    for operation in (
        lambda: linux_runtime.execution_authority(record),
        lambda: linux_runtime.exchange_installed_request(record, b"request", 50),
    ):
        with pytest.raises(linux_runtime.NativeRepairRequired, match="needs /sandbox refresh"):
            operation()
    transport.assert_not_called()


def test_changed_system_bubblewrap_requires_checked_repair(installation, monkeypatch):
    """Changed system helper bytes are detected before sending a command to the old copy."""
    record, _ = installation
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    linux_runtime.discover_tool.return_value = Mock(digest="different")
    transport = Mock()
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)
    for operation in (
        lambda: linux_runtime.execution_authority(record),
        lambda: linux_runtime.exchange_installed_request(record, b"request", 50),
    ):
        with pytest.raises(linux_runtime.NativeRepairRequired, match="System Bubblewrap changed"):
            operation()
    transport.assert_not_called()


def test_reviewed_managed_bubblewrap_uses_its_verified_release_digest(installation, monkeypatch):
    """The known protected binary needs no repeat version subprocess before transport."""
    record, arguments = installation
    publish(installation)
    monkeypatch.setattr(
        linux_runtime,
        "is_managed_bubblewrap",
        lambda digest: digest == arguments[6].digest,
    )
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=arguments[1]))
    transport = Mock(return_value=b"response")
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)

    assert linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50) == b"response"
    linux_runtime.discover_tool.assert_not_called()
    linux_runtime.require_fixed_bubblewrap.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [ValueError("old helper"), OSError("unavailable"), TimeoutError()],
)
def test_unfixed_installed_bubblewrap_refuses_before_transport(installation, monkeypatch, failure):
    """An installed helper without fixed setup semantics cannot enter a command."""
    record, _ = installation
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    linux_runtime.require_fixed_bubblewrap.side_effect = failure
    transport = Mock()
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)
    for operation in (
        lambda: linux_runtime.execution_authority(record),
        lambda: linux_runtime.exchange_installed_request(record, b"request", 50),
    ):
        with pytest.raises(linux_runtime.NativeRepairRequired, match="fixed setup-symlink"):
            operation()
    transport.assert_not_called()


def test_system_bubblewrap_replacement_with_identical_bytes_remains_compatible(
    installation,
    monkeypatch,
):
    """A system helper inode change alone does not force a privileged refresh."""
    record, arguments = installation
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    linux_runtime.discover_tool.return_value = Mock(digest=arguments[6].digest, identity=(99,))
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    monkeypatch.setattr(linux_runtime, "exchange_request", Mock(return_value=b"response"))
    assert linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50) == b"response"


def test_managed_bubblewrap_survives_system_and_manifest_updates(installation, monkeypatch):
    """Protected reviewed helper bytes remain usable when unused host bytes change."""
    record, arguments = installation
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    monkeypatch.setattr(linux_runtime, "is_managed_bubblewrap", Mock(return_value=True))
    linux_runtime.discover_tool.side_effect = AssertionError("system helper must not be selected")
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    monkeypatch.setattr(linux_runtime, "exchange_request", Mock(return_value=b"response"))
    assert linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50) == b"response"
    linux_runtime.discover_tool.assert_not_called()


@pytest.mark.parametrize("change", [None, "receipt", "record"])
def test_installed_admission_checks_original_receipt_and_late_record(
    installation,
    monkeypatch,
    change,
):
    """Bind installed roles to saved originals and revalidate after receiving."""
    record, arguments = installation
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    if change == "receipt":
        receipt["receiver"] = arguments[6]
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    installed, authority = linux_runtime.read_generation(record, deadline=50)

    def receive(*args):
        """Return opaque content and optionally simulate late original record loss."""
        if change == "record":
            record.unlink()
        return b"opaque request"

    received = Mock(side_effect=lambda *args: nullcontext((receive(*args), Mock())))
    monkeypatch.setattr(linux_runtime, "receive_request", received)
    if change:
        with (
            pytest.raises(
                ValueError if change == "receipt" else FileNotFoundError,
                match="Receipt admission differs" if change == "receipt" else "management.json",
            ),
            linux_runtime.receive_installed_request(installed, authority, 50),
        ):
            pass
        assert received.call_count == (change == "record")
    else:
        with linux_runtime.receive_installed_request(installed, authority, 50) as (
            payload,
            _,
            generation,
        ):
            assert payload == b"opaque request"
            assert generation.installed.config == arguments[0]
            assert generation.authority.path == record
        received.assert_called_once_with(arguments[0], receipt, 50)
    linux_runtime.installation_files.assert_called_once_with(
        record.parent / "receipt.json",
        deadline=50,
    )


@pytest.mark.parametrize("change", [None, "receipt", "record", "deadline", "late_deadline"])
def test_installed_transport_retains_original_receipt_record_and_deadline(
    installation,
    monkeypatch,
    change,
):
    """Ordinary exchange uses saved original authority and refuses drift or expired budgets."""
    record, arguments = installation
    publish(installation)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    if change == "receipt":
        receipt["receiver"] = arguments[6]
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    clock = [10]
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: clock[0])

    def exchange(*args):
        """Return opaque response and optionally invalidate original late authority or budget."""
        if change == "record":
            record.unlink()
        if change == "late_deadline":
            clock[0] = 55
        return b"unavailable response"

    exchanged = Mock(side_effect=exchange)
    monkeypatch.setattr(linux_runtime, "exchange_request", exchanged)
    if change:
        with pytest.raises(
            FileNotFoundError
            if change == "record"
            else TimeoutError
            if "deadline" in change
            else ValueError,
            match="management.json"
            if change == "record"
            else "transport deadline"
            if "deadline" in change
            else "Receipt transport differs",
        ):
            linux_runtime.exchange_installed_request(
                record,
                _WIRE_REQUEST,
                10 if change == "deadline" else 50,
            )
        assert exchanged.call_count == (change in {"record", "late_deadline"})
    else:
        assert (
            linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50)
            == b"unavailable response"
        )
        exchanged.assert_called_once_with(arguments[0], receipt, _WIRE_REQUEST, 50)


def test_installed_transport_forwards_cancellation_after_authenticating_authority(
    installation,
    monkeypatch,
):
    """Cancellation and terminal control reach only the revalidated original socket."""
    record, arguments = installation
    publish(installation)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    exchanged = Mock(return_value=b"cleanup result")
    monkeypatch.setattr(linux_runtime, "exchange_request", exchanged)
    cancellation_event = Event()
    observer = Mock()
    terminal_input = Mock(return_value=None)

    result = linux_runtime.exchange_installed_request(
        record,
        _WIRE_REQUEST,
        50,
        cancellation_event=cancellation_event,
        observer=observer,
        terminal_input=terminal_input,
    )

    assert result == b"cleanup result"
    exchanged.assert_called_once_with(
        arguments[0],
        receipt,
        _WIRE_REQUEST,
        50,
        cancellation_event=cancellation_event,
        observer=observer,
        terminal_input=terminal_input,
    )


def test_installed_transport_forwards_live_output_only_after_authority(installation, monkeypatch):
    """The retained receiver gets the exact observer after installation verification."""
    record, arguments = installation
    publish(installation)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    exchanged = Mock(return_value=b"result")
    monkeypatch.setattr(linux_runtime, "exchange_request", exchanged)
    observer = Mock()

    assert (
        linux_runtime.exchange_installed_request(
            record,
            _WIRE_REQUEST,
            50,
            output_observer=observer,
        )
        == b"result"
    )
    exchanged.assert_called_once_with(
        arguments[0],
        receipt,
        _WIRE_REQUEST,
        50,
        output_observer=observer,
    )


def test_installed_transport_forwards_only_its_bound_egress_lease(installation, monkeypatch):
    """The authenticated receiver exchange receives the exact approved lease object."""
    record, arguments = installation
    publish(installation)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    exchanged = Mock(return_value=b"mediated result")
    monkeypatch.setattr(linux_runtime, "exchange_request", exchanged)
    lease = Mock()
    assert (
        linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50, egress_lease=lease)
        == b"mediated result"
    )
    exchanged.assert_called_once_with(arguments[0], receipt, _WIRE_REQUEST, 50, egress_lease=lease)


def test_installed_transport_refuses_deadline_expiring_after_record_check(
    installation,
    monkeypatch,
):
    """The final record verification cannot return a response after its delivery budget."""
    from types import SimpleNamespace

    record, arguments = installation
    clock = [10]

    @contextmanager
    def verified(*, deadline):
        """Expire only after original record verification has completed."""
        yield
        clock[0] = deadline

    authority = Mock(open_verified=Mock(side_effect=verified))
    owner = SimpleNamespace(
        config=arguments[0],
        files=arguments[1],
        artifacts=arguments[-1],
        helper=arguments[6],
    )
    receipt = {**arguments[1], "receipt": authority}
    monkeypatch.setattr(linux_runtime, "read_generation", Mock(return_value=(owner, authority)))
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    exchange = Mock(return_value=b"opaque response")
    monkeypatch.setattr(linux_runtime, "exchange_request", exchange)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: clock[0])
    with pytest.raises(TimeoutError, match="transport deadline"):
        linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50)
    exchange.assert_called_once()
    authority.open_verified.assert_called_once_with(deadline=55)


@pytest.mark.parametrize("missing", [False, True, "conditional"])
def test_installed_authority_refuses_incompatible_namespace_revision(
    installation,
    monkeypatch,
    missing,
):
    """A package upgrade cannot send new namespace semantics to an older retained receiver."""
    record, arguments = installation
    name = "loop/execution/sandbox/linux/constants.py"
    if missing is True:
        path = arguments[-1][name].path
        path.unlink()
        del arguments[-1][name]
    else:
        path = arguments[-1][name].path
        path.chmod(0o644)
        if missing == "conditional":
            source = path.read_bytes().replace(
                b'NATIVE_POLICY_VERSION = "linux-native-v1"',
                b'if True:\n    NATIVE_POLICY_VERSION = "linux-native-v1"',
            )
        else:
            source = b"old native revision"
        path.write_bytes(source)
        path.chmod(0o444)
        arguments[-1][name] = linux_host.bind_host_file(path)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    transport = Mock()
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)
    for operation in (
        lambda: linux_runtime.execution_authority(record),
        lambda: linux_runtime.exchange_installed_request(record, b"request", 50),
    ):
        with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
            operation()
    transport.assert_not_called()


@pytest.mark.parametrize("change", ["comment", "addition", "unrelated_value"])
def test_installed_authority_refuses_unreviewed_constant_changes(installation, monkeypatch, change):
    """Any retained source edit requires a new checked native generation."""
    record, arguments = installation
    name = "loop/execution/sandbox/linux/constants.py"
    path = arguments[-1][name].path
    path.chmod(0o644)
    source = path.read_bytes()
    if change == "comment":
        source += b"\n# Retained installation comment.\n"
    elif change == "addition":
        source += b'\nEXTRA = "x"\n'
    else:
        previous = b'COMPILER_LOCK_FILENAME = "compiler.lock"'
        assert previous in source
        source = source.replace(previous, b'COMPILER_LOCK_FILENAME = "other.lock"')
    path.write_bytes(source)
    path.chmod(0o444)
    arguments[-1][name] = linux_host.bind_host_file(path)
    for name in ("loop_payload.py", "policies/root/bootstrap.bin"):
        path = record.parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"entry")
        path.chmod(0o444)
        arguments[-1][name] = linux_host.bind_host_file(path)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    receipt = {**arguments[1], "receipt": linux_host.bind_host_file(record)}
    monkeypatch.setattr(linux_runtime, "installation_files", Mock(return_value=receipt))
    transport = Mock(return_value=b"response")
    monkeypatch.setattr(linux_runtime, "exchange_request", transport)

    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.execution_authority(record)
    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.exchange_installed_request(record, _WIRE_REQUEST, 50)
    transport.assert_not_called()


def test_installed_authority_refuses_changed_constant_value(installation, monkeypatch):
    """Retained constants with different values cannot silently change request semantics."""
    record, arguments = installation
    name = "loop/execution/sandbox/linux/constants.py"
    path = arguments[-1][name].path
    path.chmod(0o644)
    source = path.read_bytes().replace(b'"linux-native-v1"', b'"linux-native-v2"')
    path.write_bytes(source)
    path.chmod(0o444)
    arguments[-1][name] = linux_host.bind_host_file(path)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)

    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.execution_authority(record)


@pytest.mark.parametrize(
    "source_change",
    [
        lambda source: source.replace(
            b"from .... import constants as app_constants",
            b"from other import constants as app_constants",
        ),
        lambda source: source + b"\napp_constants = object()\n",
        lambda source: source + b"\napp_constants.APP_NAME = 'other'\n",
        lambda source: source.replace(b"-private-paths", b"-other-paths"),
    ],
)
def test_installed_authority_refuses_changed_composed_interface(
    installation,
    monkeypatch,
    source_change,
):
    """The interface reader does not execute or trust altered symbolic name expressions."""
    record, arguments = installation
    name = "loop/execution/sandbox/linux/constants.py"
    path = arguments[-1][name].path
    path.chmod(0o644)
    path.write_bytes(source_change(path.read_bytes()))
    path.chmod(0o444)
    arguments[-1][name] = linux_host.bind_host_file(path)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)

    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.execution_authority(record)


@pytest.mark.parametrize(
    "suffix",
    [
        b'\nNATIVE_POLICY_VERSION = "linux-native-v1"\n',
        b"\nNATIVE_SCRATCH_PATH: object = None\n",
        b"\nfrom other import NATIVE_POLICY_VERSION\n",
        b"\nfrom other import *\n",
    ],
)
def test_installed_authority_refuses_ambiguous_interface(installation, monkeypatch, suffix):
    """Repeated interface declarations cannot silently select incompatible semantics."""
    record, arguments = installation
    name = "loop/execution/sandbox/linux/constants.py"
    path = arguments[-1][name].path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + suffix)
    path.chmod(0o444)
    arguments[-1][name] = linux_host.bind_host_file(path)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)

    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.execution_authority(record)


def test_installed_authority_refuses_annotated_retained_interface(installation, monkeypatch):
    """A source edit needs checked refresh even when one declaration looks equivalent."""
    record, arguments = installation
    name = "loop/execution/sandbox/linux/constants.py"
    path = arguments[-1][name].path
    path.chmod(0o644)
    source = path.read_bytes().replace(b"NATIVE_POLICY_VERSION =", b"NATIVE_POLICY_VERSION: str =")
    path.write_bytes(source)
    path.chmod(0o444)
    arguments[-1][name] = linux_host.bind_host_file(path)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)

    for name in ("loop_payload.py", "policies/root/bootstrap.bin"):
        entry = record.parent / name
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(b"entry")
        entry.chmod(0o444)
        arguments[-1][name] = linux_host.bind_host_file(entry)
    publish(installation)
    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.execution_authority(record)


def test_installed_authority_uses_reviewed_source_digest(installation, monkeypatch):
    """Compatibility follows the frozen reviewed source, not mutable module attributes."""
    record, arguments = installation
    for name in ("loop_payload.py", "policies/root/bootstrap.bin"):
        entry = record.parent / name
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(b"entry")
        entry.chmod(0o444)
        arguments[-1][name] = linux_host.bind_host_file(entry)
    publish(installation)
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    assert linux_runtime.execution_authority(record)
    monkeypatch.setattr(linux_runtime.linux_constants, "NATIVE_POLICY_VERSION", "changed")
    assert linux_runtime.execution_authority(record)
    monkeypatch.setattr(linux_runtime, "_REVIEWED_CONSTANTS_DIGEST", b"changed")
    with pytest.raises(linux_runtime.NativeFeatureUnavailable, match="native interface"):
        linux_runtime.execution_authority(record)


@pytest.fixture
def execution(installation, monkeypatch):
    """Bind a complete runtime while controlling privileged launch collaborators."""
    from types import SimpleNamespace

    from loop.utils.process import ProcessCapture, ProcessCaptureStatus

    record, arguments = installation
    for name, data in (
        ("cache.lock", b"test\n"),
        ("mask.empty", b""),
        ("loop_payload.py", b"entry"),
    ):
        path = record.parent / name
        path.write_bytes(data)
        path.chmod(0o444)
        arguments[-1][name] = linux_host.bind_host_file(path)
    bootstrap_path = record.parent / "policies/root/bootstrap.bin"
    bootstrap_path.parent.mkdir(parents=True)
    bootstrap_path.write_bytes(b"bootstrap")
    bootstrap_path.chmod(0o444)
    arguments[-1]["policies/root/bootstrap.bin"] = linux_host.bind_host_file(bootstrap_path)
    publish(installation)
    generation = linux_runtime.AdmittedGeneration(*linux_runtime.read_generation(record))
    for name in ("getuid", "geteuid", "getgid", "getegid"):
        monkeypatch.setattr(linux_runtime.os, name, lambda: 1000)
    request = Mock(
        ingress_port=None,
        deadline=50,
        runtime_timeout=None,
        hardlink_source_identities=(),
        terminal=False,
        attempt_id="11111111-1111-4111-8111-111111111111",
        environment=(),
        policy_version=linux_runtime.NATIVE_POLICY_VERSION,
        write_roots=(),
    )
    request.shell_environment.return_value = {"TMPDIR": "/tmp/private"}
    request.paths_are_current.return_value = True
    request.host_command_runtime_signature.return_value = "a" * 64
    monkeypatch.setattr(
        linux_runtime,
        "installation_files",
        Mock(return_value={**arguments[1], "apparmor": arguments[6]}),
    )
    monkeypatch.setattr(
        linux_runtime,
        "namespace_arguments",
        Mock(return_value=nullcontext((("--unshare-pid",), (77,), request, 0))),
    )
    monkeypatch.setattr(linux_runtime, "runtime_read_roots", Mock(return_value=(Path("/usr"),)))
    monkeypatch.setattr(linux_runtime, "payload_profile", Mock(return_value="payload_profile"))
    monkeypatch.setattr(linux_runtime, "compile_payload", Mock(return_value=b"compiled"))
    monkeypatch.setattr(linux_runtime, "descriptor_filter", Mock(return_value=b"filter"))
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10)
    original_open, original_close = os.open, os.close
    monkeypatch.setattr(linux_runtime.os, "O_PATH", 0, raising=False)
    monkeypatch.setattr(
        linux_runtime.os,
        "open",
        lambda path, *args: (
            999
            if path in (record.parent, Path("/sys/kernel/security/apparmor"))
            else original_open(path, *args)
        ),
    )
    monkeypatch.setattr(
        linux_runtime.os,
        "close",
        lambda fd: None if fd == 999 else original_close(fd),
    )
    launch = Mock()
    monkeypatch.setattr(linux_runtime.subprocess, "Popen", launch)
    capture = ProcessCapture(
        ProcessCaptureStatus.COMPLETED,
        exit_code=17,
        stdout="LOOP_PAYLOAD_" + request.attempt_id + "\noutput",
        stderr="error",
        stdout_discarded=3,
    )
    supervisor = Mock(return_value=capture)
    monkeypatch.setattr(linux_runtime, "supervise_payload", supervisor)
    group = record.parent.parent / "tracking" / "loopgen_native@instance.service"
    group.mkdir(parents=True)
    membership = Mock(return_value=group)
    monkeypatch.setattr(linux_runtime, "admission_group", membership)
    guard = Mock(side_effect=lambda _: nullcontext(Event()))
    monkeypatch.setattr(linux_runtime, "guard_client_disconnect", guard)
    poller = Mock()
    poller.poll.return_value = []
    monkeypatch.setattr(linux_runtime.select, "poll", lambda: poller)
    return SimpleNamespace(
        record=record,
        generation=generation,
        connection=Mock(),
        arguments=arguments,
        request=request,
        launch=launch,
        capture=capture,
        supervisor=supervisor,
        membership=membership,
        group=group,
        guard=guard,
        poller=poller,
    )


def test_receiver_refuses_changed_system_helper_before_launch(execution):
    """A compatible older client cannot launch an outdated copied system helper."""
    linux_runtime.discover_tool.return_value = Mock(digest="different")
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )
    assert result.outcome is SandboxOutcome.INVALID
    assert result.detail == "System Bubblewrap changed; use /sandbox refresh."
    assert not result.possible_effects
    execution.launch.assert_not_called()


@pytest.mark.parametrize(
    "outcome",
    ["unavailable", "refused", "guard", "legacy", "published", "conflict", "busy"],
)
def test_native_output_stage_never_passes_raw_authority_to_ordinary_commands(
    execution,
    monkeypatch,
    outcome,
):
    """Use the staged worker only with a private channel and publish after verified cleanup."""
    execution.request.write_roots = (Path("/workspace"),)
    receiver = MagicMock()
    receiver.__enter__.return_value = receiver
    if outcome != "unavailable":
        monkeypatch.setenv("LOOP_NATIVE_REGISTRATION_FD", "84")
    monkeypatch.setattr(linux_runtime.socket, "socket", Mock(return_value=receiver))
    transaction = Mock(side_effect=lambda *_: nullcontext())
    register = Mock()
    verify = Mock(side_effect=ValueError("incompatible writer") if outcome == "busy" else None)
    monkeypatch.setattr(linux_runtime, "output_transaction", transaction)
    monkeypatch.setattr(linux_runtime, "register_output_writer", register)
    monkeypatch.setattr(linux_runtime, "verify_output_writers", verify)
    monkeypatch.setattr(linux_runtime, "revalidate_admitted_generation", Mock())
    writer = Mock(open_verified=lambda **_: nullcontext(83))
    actor = Mock(open_verified=lambda **_: nullcontext(82))
    installed, authority = execution.generation
    installed = replace(
        installed,
        artifacts={
            **installed.artifacts,
            "workspace-view": actor,
            "outputs.lock": writer,
        },
    )
    generation = linux_runtime.AdmittedGeneration(installed, authority)
    publish = Mock(
        side_effect=OSError(errno.EEXIST, "competing output") if outcome == "conflict" else None,
    )
    stage = (
        None
        if outcome in {"unavailable", "refused", "guard"}
        else SimpleNamespace(
            stage_fd=85,
            names=("build",),
            publish=publish,
        )
    )
    guarded = outcome not in {"unavailable", "refused"}
    publication = 86 if guarded and outcome != "legacy" else None
    monkeypatch.setattr(
        linux_runtime,
        "prepare_output_view",
        Mock(return_value=nullcontext((guarded, stage))),
    )
    monkeypatch.setattr(
        linux_runtime,
        "publication_registry",
        Mock(return_value=nullcontext(publication)),
    )
    monkeypatch.setattr(linux_runtime.os, "listdir", Mock(return_value=["build"]))
    envelope = {}

    def spawn(*_args, **kwargs):
        """Record trusted setup and require an inherited channel only for projection."""
        envelope.update(json.load(kwargs["stdin"]))
        assert 83 in kwargs["pass_fds"]
        assert (84 in kwargs["pass_fds"]) is guarded
        assert (86 in kwargs["pass_fds"]) is (publication is not None)
        return Mock()

    def supervise(*_args, **_kwargs):
        """The receiver must close its copy of the channel before descendant verification."""
        assert receiver.close.called is (outcome != "unavailable")
        publish.assert_not_called()
        return execution.capture

    execution.launch.side_effect = spawn
    execution.supervisor.side_effect = supervise

    result = linux_runtime.execute_installed_request(
        generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    register.assert_called_once_with(
        83,
        execution.request,
        Path("/tmp/private"),
        publication is not None,
    )
    if stage is None:
        if guarded:
            assert envelope["output_view"]["names"] == []
        else:
            assert "output_view" not in envelope
        publish.assert_not_called()
        transaction.assert_called_once_with(83, 50)
        verify.assert_not_called()
    else:
        assert envelope["output_view"]["registration"] == 84
        assert envelope["output_view"]["names"] == ["build"]
        if outcome == "busy":
            publish.assert_not_called()
            assert result.detail == "incompatible writer"
        else:
            publish.assert_called_once_with(execution.request, publication)
        assert transaction.call_args_list == [
            call(83, 50),
            *([call(publication, 50)] if publication is not None else []),
            call(83, 50),
        ]
        verify.assert_called_once_with(83, execution.request, stage)
    assert result.outcome is (
        SandboxOutcome.INVALID if outcome in {"conflict", "busy"} else SandboxOutcome.COMPLETED
    )


@pytest.mark.parametrize("case", ["emfile", "enfile", "io"])
def test_mount_descriptor_failures_refuse_before_payload(execution, case):
    """Descriptor exhaustion is reported before launch without a host recovery offer."""
    number = {"emfile": errno.EMFILE, "enfile": errno.ENFILE, "io": errno.EIO}[case]
    linux_runtime.namespace_arguments.side_effect = OSError(number, "descriptor preparation")
    if case == "io":
        with pytest.raises(OSError, match="descriptor preparation"):
            linux_runtime.execute_installed_request(
                execution.generation,
                execution.request,
                b"snapshot",
                execution.connection,
            )
        return
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )
    assert result.outcome is SandboxOutcome.INVALID
    assert not result.possible_effects
    assert "open-file limit" in result.detail
    execution.launch.assert_not_called()


@pytest.mark.parametrize("number", [errno.E2BIG, errno.EMFILE, errno.ENFILE, errno.EIO])
def test_native_spawn_reports_resource_errors_without_payload(execution, number):
    """A transient system limit change at exec fails safely without retrying the command."""
    execution.launch.side_effect = OSError(number, "before exec")
    if number == errno.EIO:
        with pytest.raises(OSError, match="before exec"):
            linux_runtime.execute_installed_request(
                execution.generation,
                execution.request,
                b"snapshot",
                execution.connection,
            )
    else:
        result = linux_runtime.execute_installed_request(
            execution.generation,
            execution.request,
            b"snapshot",
            execution.connection,
        )
        assert result.outcome is SandboxOutcome.INVALID
        assert not result.possible_effects
        assert ("argument size" if number == errno.E2BIG else "open-file") in result.detail
    execution.launch.assert_called_once()
    execution.supervisor.assert_not_called()


@pytest.mark.parametrize("case", ["emfile", "enfile", "io"])
def test_tracking_descriptor_failures_refuse_before_payload(execution, monkeypatch, case):
    """Tracking descriptor exhaustion is reported without starting the command."""
    original_open = os.open
    number = {"emfile": errno.EMFILE, "enfile": errno.ENFILE, "io": errno.EIO}[case]

    def open_tracking(path, *args, **kwargs):
        """Fail only when binding the authenticated tracking directory."""
        if path == execution.group.parent:
            raise OSError(number, "tracking descriptor")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(linux_runtime.os, "open", open_tracking)
    if case == "io":
        with pytest.raises(OSError, match="tracking descriptor"):
            linux_runtime.execute_installed_request(
                execution.generation,
                execution.request,
                b"snapshot",
                execution.connection,
            )
        return
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )
    assert result.outcome is SandboxOutcome.INVALID
    assert not result.possible_effects
    assert "open-file limit" in result.detail
    execution.launch.assert_not_called()


@pytest.mark.parametrize("change", ["directory", "membership"])
def test_execute_installed_request_refuses_changed_tracking(execution, monkeypatch, change):
    """The cgroup source and receiver membership must remain bound through launch."""
    if change == "directory":
        from types import SimpleNamespace

        original = Path.stat

        def changed(path, *args, **kwargs):
            """Alter only the claimed cgroup directory identity."""
            if path == execution.group.parent:
                return SimpleNamespace(st_dev=0, st_ino=0)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", changed)
    else:
        execution.membership.side_effect = [execution.group, execution.group.with_name("other")]
    with pytest.raises(ValueError, match="tracking"):
        linux_runtime.execute_installed_request(
            execution.generation,
            execution.request,
            b"snapshot",
            execution.connection,
        )
    execution.launch.assert_not_called()


def test_execute_installed_request_passes_the_prepared_local_network_filter(execution, monkeypatch):
    """Use the restricted network program for the same request before shell entry."""
    execution.request.local_network = False
    execution.request.egress_origins = ()
    execution.request.ingress_port = None
    execution.request.review_egress = False
    filter_program = Mock(return_value=b"bound filter")
    monkeypatch.setattr(linux_runtime, "local_network_filter", filter_program)
    setup = {}

    def spawn(*_args, **kwargs):
        """Read the original anonymous input before the trusted child would consume it."""
        setup.update(json.load(kwargs["stdin"]))
        return Mock()

    execution.launch.side_effect = spawn
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    assert result.outcome is SandboxOutcome.COMPLETED
    filter_program.assert_called_once_with(
        mediated_egress=False,
        deadline=execution.request.deadline,
    )
    assert base64.b64decode(setup["local_network_filter"], validate=True) == b"bound filter"


def test_execute_installed_request_guards_spawn_and_supervision(execution, monkeypatch):
    """The disconnect guard owns the entire launch and descendant-cleanup scope."""
    order = []
    spawn_returned = Event()

    @contextmanager
    def guard(descriptor):
        """Record when the authenticated socket is guarded."""
        assert descriptor is execution.connection
        order.append("guard-enter")
        yield spawn_returned
        order.append("guard-exit")

    execution.guard.side_effect = guard
    execution.launch.side_effect = lambda *args, **kwargs: order.append("spawn") or Mock()

    def supervise(*_args, **_kwargs):
        """Require the handoff signal before ordinary supervision begins."""
        assert spawn_returned.is_set()
        order.append("supervise")
        return execution.capture

    execution.supervisor.side_effect = supervise

    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    assert result.outcome is SandboxOutcome.COMPLETED
    assert execution.membership.call_count == 2
    execution.membership.assert_called_with(execution.arguments[0])
    assert order == ["guard-enter", "spawn", "supervise", "guard-exit"]


@pytest.mark.parametrize("preview_available", [True, False])
def test_receiver_uses_verified_ignore_guards_after_compiler_preview(
    execution,
    monkeypatch,
    preview_available,
):
    """A newly present directory changes compiled protection before payload entry."""
    root = Path("/workspace")
    preview = linux_runtime.OutputIgnoreGuards((root,), ())
    verified = linux_runtime.OutputIgnoreGuards((root,), (root / "existing",))
    prediction = preview if preview_available else None
    previewer = (
        Mock(return_value=preview) if preview_available else Mock(side_effect=FileNotFoundError)
    )
    monkeypatch.setattr(linux_runtime, "output_ignore_guards", previewer)
    linux_runtime.payload_profile.side_effect = ["preview_policy", "verified_policy"]

    def mount(*_args, **kwargs):
        """Publish the original request's closed directory view."""
        kwargs["observe_ignore_guards"](verified)
        return nullcontext((("--unshare-pid",), (77,), execution.request, 0))

    def launch(*_args, **kwargs):
        """Require the verified filename policy in the bound native payload."""
        assert json.load(kwargs["stdin"])["profile"].startswith("verified_policy_")
        return Mock()

    linux_runtime.namespace_arguments.side_effect = mount
    execution.launch.side_effect = launch
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    assert result.outcome is SandboxOutcome.COMPLETED
    assert [
        call.kwargs["ignore_guards"] for call in linux_runtime.compile_payload.call_args_list
    ] == [prediction, verified]


def test_failed_native_command_reports_read_only_directory_groups(execution):
    """Expose the effective write scope without changing the original exit result."""
    linux_runtime.namespace_arguments.return_value = nullcontext(
        (("--unshare-pid",), (77,), execution.request, 2),
    )

    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    assert result.outcome is SandboxOutcome.COMPLETED and result.exit_code == 17
    assert "read-only directory mounts (2)" in result.detail
    assert "narrower" in result.detail


@pytest.mark.parametrize("host_sources", [False, True])
@pytest.mark.parametrize("different_policy", [False, True])
def test_receiver_serializes_the_mounted_view_after_admission(
    execution,
    monkeypatch,
    host_sources,
    different_policy,
):
    """Only trusted launch uses the restricted view, with the original execution deadline."""
    original = execution.request
    mounted = copy(original)
    mounted.hardlink_source_identities = ("host-only identity",) if host_sources else ()
    mounted.to_wire = Mock(return_value=b"mounted-view")
    linux_runtime.namespace_arguments.return_value = nullcontext(
        (("--unshare-pid",), (77,), mounted, 0),
    )
    replace = Mock(return_value=mounted)
    monkeypatch.setattr(linux_runtime, "replace", replace)
    if different_policy:
        linux_runtime.payload_profile.side_effect = ["original_policy", "mounted_policy"]

    def launch(*_args, **kwargs):
        """Read the trusted, anonymous setup input while it is still open."""
        setup = json.load(kwargs["stdin"])
        assert base64.b64decode(setup["request"]) == b"mounted-view"
        assert setup["profile"].startswith(
            "mounted_policy_" if different_policy else "payload_profile_",
        )
        return Mock()

    execution.launch.side_effect = launch
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"original-admission",
        execution.connection,
    )
    assert result.outcome is SandboxOutcome.COMPLETED
    expected = [{"deadline": original.deadline}]
    if host_sources:
        expected.insert(0, {"hardlink_source_identities": ()})
    assert [call.kwargs for call in replace.call_args_list] == expected
    assert all(call.args == (mounted,) for call in replace.call_args_list)
    compiled = [call.args[0] for call in linux_runtime.compile_payload.call_args_list]
    assert compiled == ([original, mounted] if different_policy else [original])


@pytest.mark.parametrize("prepared_in_time", [False, True])
def test_receiver_renews_runtime_only_after_preparation(execution, monkeypatch, prepared_in_time):
    """An authenticated receiver rejects slow setup and starts runtime at launch."""
    state = execution
    state.request.runtime_timeout = 30
    state.request.deadline = 100
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 10 if prepared_in_time else 70)

    def renew(request, *, deadline):
        """Model immutable request replacement while preserving the fixture collaborator."""
        request.deadline = deadline
        return request

    monkeypatch.setattr(linux_runtime, "replace", renew)
    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )

    if prepared_in_time:
        assert result.outcome is SandboxOutcome.COMPLETED
        assert result.cleanup_verified is True
        assert state.supervisor.call_args.args[2] == 40
        state.launch.assert_called_once()
    else:
        assert result.outcome is SandboxOutcome.TIMED_OUT
        assert "preparation" in result.detail
        state.launch.assert_not_called()


def test_receiver_refuses_preparation_expiring_at_final_spawn_check(execution, monkeypatch):
    """A deadline crossed during setup prevents the final native process launch."""
    state = execution
    state.request.runtime_timeout = 30
    state.request.deadline = 100
    clock = [10]
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: clock[0])

    def renew(request, *, deadline):
        """Model immutable request replacement for the existing fixture collaborator."""
        request.deadline = deadline
        return request

    def finish_preparation(_request, _descriptor):
        """Cross the preparation deadline just before the final launch check."""
        clock[0] = 70
        return False

    monkeypatch.setattr(linux_runtime, "replace", renew)
    monkeypatch.setattr(linux_runtime, "_cancelled_before_spawn", finish_preparation)

    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )

    assert result.outcome is SandboxOutcome.TIMED_OUT
    assert "preparation" in result.detail
    state.launch.assert_not_called()


@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("live", [False, True])
def test_execute_installed_request_binds_and_closes_private_egress_bridge(
    execution,
    monkeypatch,
    confirmed,
    live,
):
    """Native launch passes only this attempt's bridge FD and checks closure before success."""
    execution.request.egress_origins = () if live else ("http://example.com",)
    execution.request.review_egress = live
    execution.request.deadline = 100
    execution.request.runtime_timeout = 30
    clock = [10]
    monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: clock[0])

    def renew(request, *, deadline):
        """Keep independently visible preparation and execution request snapshots."""
        updated = copy(request)
        updated.deadline = deadline
        return updated

    def launch(*_args, **_kwargs):
        """Use most of the preparation budget before starting the payload."""
        clock[0] = 65
        return Mock()

    def mount(request, *_args, **_kwargs):
        """Keep the preparation request when no namespace aliases are required."""
        return nullcontext((("--unshare-pid",), (77,), request, 0))

    monkeypatch.setattr(linux_runtime, "replace", renew)
    linux_runtime.namespace_arguments.side_effect = mount
    execution.launch.side_effect = launch
    bridge_host, bridge_child = MagicMock(), MagicMock()
    bridge_child.fileno.return_value = 88
    factory = Mock(return_value=(bridge_host, bridge_child))
    monkeypatch.setattr(linux_runtime.socket, "socketpair", factory)
    broker = Mock()
    broker.close.return_value = confirmed
    broker_factory = Mock(return_value=broker)
    monkeypatch.setattr(linux_runtime, "NetworkBroker", broker_factory)
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )
    assert result.outcome is (SandboxOutcome.COMPLETED if confirmed else SandboxOutcome.INVALID)
    factory.assert_called_once_with(
        linux_runtime.socket.AF_UNIX,
        linux_runtime.socket.SOCK_SEQPACKET,
    )
    assert 88 in execution.launch.call_args.kwargs["pass_fds"]
    execution.connection.sendall.assert_called_once_with(b"E")
    execution.supervisor.assert_called_once()
    assert broker_factory.call_args.args[0].deadline == 70
    if live:
        execution.connection.send.side_effect = lambda data, _flags: len(data)
        broker_factory.call_args.kwargs["send_query"](b"Q\x01\x03abc")
        execution.connection.send.assert_called_once()
        assert execution.supervisor.call_args.kwargs["send_lock"] is not None
    else:
        assert not broker_factory.call_args.kwargs
    assert execution.supervisor.call_args.args[2] == 95
    assert execution.supervisor.call_args.kwargs["mediator"] is broker
    broker.start_lease.assert_called_once_with(95)
    assert broker.close.call_count >= 1
    if not confirmed:
        assert result.possible_effects


@pytest.mark.parametrize("entered", [False, True])
def test_execute_installed_request_preserves_partial_output_after_reader_failure(
    execution,
    entered,
):
    """Incomplete capture retains output and never claims completion or safe replay."""
    from dataclasses import replace

    from loop.execution.sandbox.contracts import SandboxOutcome
    from loop.utils.process import ProcessCaptureStatus

    header = "LOOP_PAYLOAD_" + execution.request.attempt_id + "\n"
    execution.supervisor.return_value = replace(
        execution.capture,
        status=ProcessCaptureStatus.UNAVAILABLE,
        exit_code=None,
        stdout=(header if entered else "") + "partial",
        stderr="error",
        stdout_discarded=None,
    )

    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    assert result.outcome is (SandboxOutcome.UNAVAILABLE if entered else SandboxOutcome.INVALID)
    assert result.possible_effects is True
    assert result.stdout == "partial" and result.stderr == "error"
    assert result.stdout_discarded is None
    assert result.detail == (
        "Native command output capture failed."
        if entered
        else "Trusted payload entry was not established."
    )


@pytest.mark.parametrize("error", [OSError("membership unavailable"), ValueError("unsafe scope")])
def test_execute_installed_request_refuses_unverified_disconnect_guard(execution, error):
    """A receiver outside its fixed kernel scope cannot start the process-exit guard."""
    execution.membership.side_effect = error
    with pytest.raises(type(error), match=str(error)):
        linux_runtime.execute_installed_request(
            execution.generation,
            execution.request,
            b"snapshot",
            execution.connection,
        )
    execution.guard.assert_not_called()
    execution.launch.assert_not_called()


def test_execute_installed_request_cancels_while_waiting_to_compile(execution, monkeypatch):
    """A cancelled compiler wait returns without launching or claiming command effects."""
    from loop.execution.sandbox.contracts import SandboxOutcome

    check = Mock(return_value=True)
    monkeypatch.setattr(linux_runtime, "_cancelled_before_spawn", check)

    def compile_wait(*args, cancelled, cancel_event, ignore_guards):
        """Observe the receiver's cancellation check during simulated lock contention."""
        if cancelled():
            raise linux_runtime.CompilationCancelled("Payload compilation cancelled.")
        return b"compiled"

    monkeypatch.setattr(linux_runtime, "compile_payload", compile_wait)
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )
    assert result.outcome is SandboxOutcome.CANCELLED
    assert result.possible_effects is False
    check.assert_called_once_with(execution.request, 0)
    execution.launch.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        None,
        "caller",
        "revision",
        "scratch",
        "cache",
        "mask",
        "entry",
        "nonempty",
        "receipt",
        "bootstrap",
        "write",
        "size",
        "stale",
        "expired",
        "late-expired",
        "no-header",
        "no-header-overflow",
        "unknown-discard",
        "overflow",
        "timeout",
        "pre-entry-timeout",
        "pre-entry-cancel",
    ],
)
def test_execute_installed_request_authenticates_launch_and_result(execution, monkeypatch, change):
    """A complete original runtime returns only a bounded attempt-bound result or fails closed."""
    from dataclasses import replace

    from loop.execution.sandbox.contracts import SandboxOutcome
    from loop.utils.process import ProcessCaptureStatus

    state = execution
    if change == "caller":
        monkeypatch.setattr(linux_runtime.os, "geteuid", lambda: 0)
    elif change == "revision":
        state.request.policy_version = "linux-native-unsupported"
    elif change == "scratch":
        state.request.shell_environment.return_value = {}
    elif change in {"cache", "mask", "entry", "bootstrap", "nonempty"}:
        name = {
            "cache": "cache.lock",
            "mask": "mask.empty",
            "entry": "loop_payload.py",
            "bootstrap": "policies/root/bootstrap.bin",
            "nonempty": "mask.empty",
        }[change]
        if change == "nonempty":
            path = state.arguments[-1][name].path
            path.chmod(0o644)
            path.write_bytes(b"unsafe")
            path.chmod(0o444)
            state.arguments[-1][name] = linux_host.bind_host_file(path)
        else:
            state.arguments[-1][name].path.unlink()
            if change == "bootstrap":
                (state.record.parent / "policies/root").rmdir()
                (state.record.parent / "policies").rmdir()
            del state.arguments[-1][name]
        state.record.unlink()
        publish((state.record, state.arguments))
        state.generation = linux_runtime.AdmittedGeneration(
            *linux_runtime.read_generation(state.record),
        )
    elif change == "receipt":
        linux_runtime.installation_files.return_value["receiver"] = state.arguments[6]
    elif change == "stale":
        state.request.paths_are_current.return_value = False
    elif change == "expired":
        monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 50)
    elif change == "late-expired":
        clock = [10]
        monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: clock[0])
        state.request.paths_are_current.side_effect = lambda: clock.__setitem__(0, 50) or True
    elif change in {"write", "size"}:
        if change == "size":
            linux_runtime.compile_payload.return_value = b"x" * 1_600_000
        else:
            stream = Mock()
            stream.write.return_value = 0
            monkeypatch.setattr(
                linux_runtime.tempfile,
                "TemporaryFile",
                lambda: nullcontext(stream),
            )
    elif change in {"no-header", "no-header-overflow"}:
        state.supervisor.return_value = replace(
            state.capture,
            stdout="forged" if change == "no-header" else "x" * 1_000_080,
        )
    elif change == "unknown-discard":
        state.supervisor.return_value = replace(state.capture, stdout_discarded=None)
    elif change == "overflow":
        state.supervisor.return_value = replace(
            state.capture,
            stdout=state.capture.stdout + "x" * 1_000_000,
        )
    elif change in {"pre-entry-timeout", "pre-entry-cancel"}:
        state.supervisor.return_value = replace(
            state.capture,
            status=ProcessCaptureStatus.TIMED_OUT
            if change == "pre-entry-timeout"
            else ProcessCaptureStatus.CANCELLED,
            exit_code=None,
            stdout="bootstrap-out",
            stderr="bootstrap-error",
            stdout_discarded=None,
            stderr_discarded=13,
        )
    elif change == "timeout":
        state.supervisor.return_value = replace(
            state.capture,
            status=ProcessCaptureStatus.TIMED_OUT,
            exit_code=None,
        )
    failures = {
        "caller",
        "revision",
        "scratch",
        "cache",
        "mask",
        "entry",
        "nonempty",
        "receipt",
        "bootstrap",
        "write",
        "size",
        "stale",
        "expired",
        "late-expired",
    }
    if change in failures:
        with pytest.raises(TimeoutError if change in {"expired", "late-expired"} else ValueError):
            linux_runtime.execute_installed_request(
                state.generation,
                state.request,
                b"snapshot",
                state.connection,
            )
        state.launch.assert_not_called()
    else:
        result = linux_runtime.execute_installed_request(
            state.generation,
            state.request,
            b"snapshot",
            state.connection,
        )
        assert result.outcome is (
            SandboxOutcome.INVALID
            if change in {"no-header", "no-header-overflow"}
            else SandboxOutcome.TIMED_OUT
            if change in {"timeout", "pre-entry-timeout"}
            else SandboxOutcome.CANCELLED
            if change == "pre-entry-cancel"
            else SandboxOutcome.COMPLETED
        )
        assert result.possible_effects
        assert len(result.stdout) <= 1_000_000
        if change in {"pre-entry-timeout", "pre-entry-cancel"}:
            assert (result.stdout, result.stderr) == ("bootstrap-out", "bootstrap-error")
            assert result.stdout_discarded is None
            assert result.stderr_discarded == 13
            assert result.exit_code is None
        elif change == "no-header":
            assert (result.stdout, result.stderr) == ("forged", "error")
        elif change == "no-header-overflow":
            assert result.stdout == "x" * 1_000_000
            assert result.stdout_discarded == state.capture.stdout_discarded + 80
        elif change == "unknown-discard":
            assert result.stdout_discarded is None
        elif change == "overflow":
            assert result.stdout_discarded == 9
        elif change is None:
            assert (result.stdout, result.stderr, result.exit_code) == ("output", "error", 17)
        descriptors = state.launch.call_args.kwargs["pass_fds"]
        assert descriptors[:3] == (77, 999, 999)
        assert len(descriptors) == 4 and isinstance(descriptors[3], int)
        state.supervisor.assert_called_once_with(
            state.launch.return_value,
            state.arguments[0],
            50,
            connection=0,
        )


def test_installed_execution_streams_only_payload_output_after_verified_entry(
    execution,
    monkeypatch,
):
    """The receiver sends bounded framed streams without exposing its entry marker."""
    state = execution
    monkeypatch.setattr(linux_runtime, "MAX_OUTPUT_CHARS", 8)
    state.request.stream_output = True
    state.connection.send.side_effect = lambda frame, _flags: len(frame)
    marker = "LOOP_PAYLOAD_" + state.request.attempt_id + "\n"

    def supervise(*_args, output_observer, send_lock, **_kwargs):
        """Feed split entry and both command streams through the receiver callback."""
        assert send_lock is not None
        output_observer("stderr", "warning")
        output_observer("stderr", "overflow")
        output_observer("stderr", "discarded")
        output_observer("stdout", marker[:10])
        output_observer("stdout", marker[10:] + "hello")
        return state.capture

    state.supervisor.side_effect = supervise

    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )

    assert result.outcome is SandboxOutcome.COMPLETED
    frames = [call.args[0] for call in state.connection.send.call_args_list]
    assert frames == [
        b"O2" + (24).to_bytes(4, "big") + b"warningoverflowdiscarded",
        b"O1" + (5).to_bytes(4, "big") + b"hello",
    ]


@pytest.mark.parametrize("entered", [False, True])
def test_installed_execution_attaches_audit_only_after_verified_payload_entry(
    execution,
    monkeypatch,
    entered,
):
    """Retain projected audit evidence only on the entered payload's cleaned-up completion."""
    state = execution
    state.request.cleanup_proof = state.request.kernel_denials = True
    audit = Mock(observed="apparmor-open /bad")
    take_channel = Mock(return_value=audit)
    monkeypatch.setattr(linux_runtime.AuditDenials, "take_channel", take_channel)
    state.supervisor.return_value = replace(
        state.capture, stdout=state.capture.stdout if entered else ""
    )

    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )

    state.supervisor.assert_called_once()
    assert state.supervisor.call_args.kwargs["audit"] is audit
    take_channel.assert_called_once_with(requested=True)
    audit.close.assert_called_once_with()
    assert result.cleanup_verified is True
    assert result.outcome is (SandboxOutcome.COMPLETED if entered else SandboxOutcome.INVALID)
    assert result.observed_denial == (audit.observed if entered else "")
    assert result.diagnostic_source == ("linux-kernel-audit" if entered else "unknown")


def test_installed_execution_owns_terminal_master_and_attests_ready(execution, monkeypatch):
    """Only the receiver retains the PTY master and sends readiness after payload entry."""
    state = execution
    state.request.terminal = True
    state.request.stream_output = True
    state.connection.send.side_effect = lambda frame, _flags: len(frame)
    original_fdopen = os.fdopen
    opened = []

    def fdopen(fd, *args, **kwargs):
        """Provide closeable synthetic streams for only the newly owned terminal fds."""
        if fd in (12, 13, 14):
            stream = io.BytesIO() if fd == 13 else io.StringIO()
            opened.append(stream)
            return stream
        return original_fdopen(fd, *args, **kwargs)

    monkeypatch.setattr(linux_runtime.os, "openpty", Mock(return_value=(12, 13)))
    monkeypatch.setattr(linux_runtime.os, "fdopen", fdopen)
    monkeypatch.setattr(linux_runtime.os, "pipe", Mock(return_value=(14, 15)))
    close = linux_runtime.os.close
    monkeypatch.setattr(linux_runtime.os, "close", lambda fd: None if fd == 15 else close(fd))
    monkeypatch.setattr(linux_runtime.termios, "tcgetattr", Mock(return_value=[0, 0, 0, 0]))
    set_attributes = Mock()
    monkeypatch.setattr(linux_runtime.termios, "tcsetattr", set_attributes)
    resize = Mock()
    monkeypatch.setattr(linux_runtime.fcntl, "ioctl", resize)
    marker = "LOOP_PAYLOAD_" + state.request.attempt_id + "\n"

    def supervise(*_args, output_observer, terminal_master, **_kwargs):
        """Authenticate the entry and publish one terminal output fragment."""
        assert terminal_master == 12
        output_observer("stdout", marker + "ready")
        return state.capture

    state.supervisor.side_effect = supervise
    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )

    assert result.outcome is SandboxOutcome.COMPLETED
    assert state.launch.call_args.kwargs["stdout"] is opened[1]
    assert state.launch.call_args.kwargs["stderr"] is opened[1]
    assert state.launch.call_args.kwargs["pass_fds"][-1] != 12
    assert state.connection.sendall.call_args_list[-1].args == (b"T",)
    assert b"ready" in state.connection.send.call_args.args[0]
    assert all(stream.closed for stream in opened)
    set_attributes.assert_called_once()
    resize.assert_called_once()


def test_installed_execution_does_not_stream_setup_output_before_payload_entry(execution):
    """A missing native entry marker withholds both streams from live readers."""
    state = execution
    state.request.stream_output = True
    marker = "LOOP_PAYLOAD_" + state.request.attempt_id + "\n"

    def supervise(*_args, output_observer, **_kwargs):
        """Present setup output without a verified trusted payload marker."""
        output_observer("stderr", "setup diagnostic")
        output_observer("stdout", "invalid entry" + "x" * len(marker))
        output_observer("stderr", "more setup")
        output_observer("stdout", "later")
        return state.capture

    state.supervisor.side_effect = supervise
    linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )
    state.connection.send.assert_not_called()


@pytest.mark.parametrize("delivery", ["partial", "blocked", "disconnected", "expired", "oversize"])
def test_installed_execution_bounds_live_output_delivery(execution, monkeypatch, delivery):
    """The receiver handles short writes and refuses stalled or oversized live frames."""
    state = execution
    state.request.stream_output = True
    marker = "LOOP_PAYLOAD_" + state.request.attempt_id + "\n"
    writes = []

    def send(frame, _flags):
        """Simulate one delivery variation on the authenticated socket."""
        writes.append(frame)
        if delivery == "blocked" and len(writes) == 1:
            raise BlockingIOError()
        if delivery == "disconnected":
            return 0
        return 2 if delivery == "partial" and len(writes) == 1 else len(frame)

    state.connection.send.side_effect = send
    selected = Mock(return_value=([], [state.connection], []))
    monkeypatch.setattr(linux_runtime.select, "select", selected)

    def supervise(*_args, output_observer, **_kwargs):
        """Publish only after authentication so delivery bounds are exercised."""
        output_observer("stdout", marker)
        if delivery == "expired":
            monkeypatch.setattr(linux_runtime.time, "monotonic", lambda: 51)
        output_observer("stdout", "x" * (32769 if delivery == "oversize" else 1))
        return state.capture

    state.supervisor.side_effect = supervise
    if delivery in {"disconnected", "expired", "oversize"}:
        expected = {"disconnected": OSError, "expired": TimeoutError, "oversize": ValueError}
        with pytest.raises(expected[delivery]):
            linux_runtime.execute_installed_request(
                state.generation,
                state.request,
                b"snapshot",
                state.connection,
            )
    else:
        assert (
            linux_runtime.execute_installed_request(
                state.generation,
                state.request,
                b"snapshot",
                state.connection,
            ).outcome
            is SandboxOutcome.COMPLETED
        )
        assert len(writes) == 2
    if delivery == "blocked":
        selected.assert_called_once()


@pytest.mark.parametrize(
    ("events", "control", "outcome"),
    [
        ([], None, "launch"),
        ([(0, select.POLLIN)], b"", "launch"),
        ([(0, select.POLLIN)], b"\x00", "cancel"),
        ([(0, select.POLLHUP)], None, "cancel"),
        ([(0, select.POLLIN | select.POLLHUP)], b"", "cancel"),
        ([(0, select.POLLIN)], b"x", "invalid"),
        ([(0, select.POLLERR)], None, "error"),
        ([(0, select.POLLIN | select.POLLERR)], None, "error"),
        ([(0, select.POLLNVAL)], None, "error"),
        ([(0, select.POLLPRI)], None, "error"),
        ([(1, select.POLLIN)], None, "error"),
        ([(0, select.POLLIN), (0, select.POLLIN)], None, "error"),
    ],
)
def test_execute_installed_request_observes_queued_cancellation_before_spawn(
    execution,
    monkeypatch,
    events,
    control,
    outcome,
):
    """Do not launch after queued cancellation; preserve request half-close behavior."""
    execution.poller.poll.return_value = events
    read = Mock(return_value=control)
    monkeypatch.setattr(linux_runtime.os, "read", read)

    if outcome in {"invalid", "error"}:
        with pytest.raises(ValueError if outcome == "invalid" else OSError):
            linux_runtime.execute_installed_request(
                execution.generation,
                execution.request,
                b"snapshot",
                execution.connection,
            )
        execution.launch.assert_not_called()
    else:
        result = linux_runtime.execute_installed_request(
            execution.generation,
            execution.request,
            b"snapshot",
            execution.connection,
        )
        if outcome == "cancel":
            assert result.outcome is SandboxOutcome.CANCELLED
            assert result.possible_effects is False
            execution.launch.assert_not_called()
            execution.supervisor.assert_not_called()
        else:
            assert result.outcome is SandboxOutcome.COMPLETED
            execution.launch.assert_called_once()
    execution.poller.register.assert_called_once_with(
        0,
        select.POLLIN | select.POLLHUP | select.POLLERR,
    )
    execution.poller.poll.assert_called_once_with(0)
    if control is None:
        read.assert_not_called()
    else:
        read.assert_called_once_with(0, 1)


@pytest.mark.parametrize("error", [BlockingIOError("socket unavailable"), OSError("socket failed")])
def test_execute_installed_request_refuses_unreadable_queued_control(execution, monkeypatch, error):
    """An unreadable control stream cannot authorize a payload launch."""
    execution.poller.poll.return_value = [(0, select.POLLIN)]
    monkeypatch.setattr(linux_runtime.os, "read", Mock(side_effect=error))

    with pytest.raises(type(error), match=str(error)):
        linux_runtime.execute_installed_request(
            execution.generation,
            execution.request,
            b"snapshot",
            execution.connection,
        )
    execution.launch.assert_not_called()
    execution.supervisor.assert_not_called()


@pytest.mark.parametrize("unknown", [False, True])
def test_execute_installed_request_preserves_path_output_with_bounded_capture(execution, unknown):
    """Preserve native output text and capture loss metadata in both streams."""
    from dataclasses import replace

    state = execution
    text = "/.loop-private-paths/r10/file /.loop-private-paths/r1/file /.loop-private-paths"
    state.supervisor.return_value = replace(
        state.capture,
        stdout="LOOP_PAYLOAD_" + state.request.attempt_id + "\n" + text,
        stderr=text + "x" * 1_000_000,
        stderr_discarded=None if unknown else 3,
    )
    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )
    assert result.stdout == text
    assert result.stderr.startswith(result.stdout)
    assert len(result.stderr) == 1_000_000
    assert (
        result.stderr_discarded is None
        if unknown
        else result.stderr_discarded == 3 + len(result.stdout)
    )


def test_execute_installed_request_returns_typed_path_preparation_refusal(execution, monkeypatch):
    """Return an authenticated invalid result when path preparation refuses before launch."""
    state = execution
    linux_runtime.namespace_arguments.side_effect = ValueError(
        "Linux hardlinked file aliases protected or private data.",
    )
    cancellation = Mock()

    def compile_payload(*_args, cancelled, cancel_event, ignore_guards):
        """Observe the signal a running parser receives when path preparation fails."""
        cancellation(cancelled(), cancel_event.is_set())
        raise linux_runtime.CompilationCancelled("Compilation cancelled.")

    @contextmanager
    def executor(*, max_workers):
        """Run the deferred preparation only once the receiver attempts to join it."""
        assert max_workers == 2
        pending = Mock()
        yield pending
        compile_policy, request = pending.submit.call_args.args
        with pytest.raises(linux_runtime.CompilationCancelled):
            compile_policy(request)

    monkeypatch.setattr(linux_runtime, "compile_payload", compile_payload)
    monkeypatch.setattr(linux_runtime, "ThreadPoolExecutor", executor)

    result = linux_runtime.execute_installed_request(
        state.generation,
        state.request,
        b"snapshot",
        state.connection,
    )

    assert result.outcome is SandboxOutcome.INVALID
    assert result.detail == "Linux hardlinked file aliases protected or private data."
    assert not result.possible_effects
    assert result.failure_context == "Native sandbox path preparation was refused."
    cancellation.assert_called_once_with(True, True)
    state.launch.assert_not_called()
    state.supervisor.assert_not_called()


@pytest.mark.parametrize("entry", [False, True])
def test_execution_authority_requires_complete_trusted_entry(installation, monkeypatch, entry):
    """Ordinary preflight authenticates loaded authority without reconstructing or launching it."""
    record, arguments = installation
    if entry:
        entry_path = record.parent / "loop_payload.py"
        entry_path.write_bytes(b"entry")
        entry_path.chmod(0o444)
        arguments[-1]["loop_payload.py"] = linux_host.bind_host_file(entry_path)
        path = record.parent / "policies/root/bootstrap.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"bootstrap")
        path.chmod(0o444)
        arguments[-1]["policies/root/bootstrap.bin"] = linux_host.bind_host_file(path)
    publish(installation)
    if entry:
        linux_runtime.execution_authority(record)
    else:
        with pytest.raises(ValueError, match="no trusted payload"):
            linux_runtime.execution_authority(record)


@pytest.mark.parametrize("stage", ["payload_profile", "compile_payload"])
def test_policy_preparation_refusal_is_authenticated_without_payload_effects(
    execution,
    monkeypatch,
    stage,
):
    """Unrepresentable or oversized policy returns a typed refusal before spawning payload code."""
    monkeypatch.setattr(linux_runtime, stage, Mock(side_effect=ValueError("Policy bound exceeded")))
    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )
    assert result.outcome is SandboxOutcome.INVALID
    assert result.detail == "Policy bound exceeded"
    assert result.failure_context == "Native sandbox policy preparation was refused."
    assert not result.possible_effects
    execution.launch.assert_not_called()
    execution.supervisor.assert_not_called()


def test_generation_revalidation_overlaps_compilation_and_blocks_stale_launch(
    execution,
    monkeypatch,
):
    """Read-only preparation can overlap, with current generation proof required for launch."""
    checking, compiled = Event(), Event()

    def revalidate(*_args):
        """Keep the authority check pending while the compiler prepares policy."""
        checking.set()
        assert compiled.wait(5)
        raise ValueError("Admitted generation changed.")

    def compile_policy(*_args, **_kwargs):
        """Finish compiling while generation revalidation is still pending."""
        assert checking.wait(5)
        compiled.set()
        return b"compiled"

    def bind_paths(*_args, settle_preparation, **_kwargs):
        """Join preparation before returning the mount plan as the native path would."""
        settle_preparation()
        assert compiled.is_set()
        return linux_runtime.namespace_arguments.return_value

    monkeypatch.setattr(linux_runtime, "revalidate_admitted_generation", revalidate)
    monkeypatch.setattr(linux_runtime, "compile_payload", compile_policy)
    linux_runtime.namespace_arguments.side_effect = bind_paths
    wait_for_preparation = Mock(wraps=linux_runtime.wait)
    monkeypatch.setattr(linux_runtime, "wait", wait_for_preparation)

    result = linux_runtime.execute_installed_request(
        execution.generation,
        execution.request,
        b"snapshot",
        execution.connection,
    )

    assert result.outcome is SandboxOutcome.INVALID
    assert result.detail == "Admitted generation changed."
    assert result.failure_context == "Native sandbox policy preparation was refused."
    assert not result.possible_effects
    assert len(wait_for_preparation.call_args.args[0]) == 3
    execution.launch.assert_not_called()
    execution.supervisor.assert_not_called()
