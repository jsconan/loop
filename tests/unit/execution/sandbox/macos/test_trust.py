"""Verify framed TLS requests and the offline native policy at their owner."""

import ctypes
import plistlib
import struct
from datetime import datetime
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.macos import trust

HOSTS = frozenset({"packages.example"})
UNAVAILABLE = struct.pack("!iI", -25291, 0)
NO_INSPECTION = b"\x00" * 4


def request(host=b"packages.example", chain=(b"leaf",), anchors=(b"root",), only=0, date=None):
    """Encode the hostname, supplied certificates, anchor mode and optional date."""
    flags = only if date is None else only | 2
    header = struct.pack(
        "!HHHB",
        len(host),
        len(chain),
        65535 if anchors is None else len(anchors),
        flags,
    )
    return (
        header
        + host
        + (b"" if date is None else struct.pack("!d", date))
        + b"".join(struct.pack("!I", len(item)) + item for item in (*chain, *(anchors or ())))
    )


@pytest.fixture
def frameworks(monkeypatch):
    """Provide portable CoreFoundation and Security functions with realistic out parameters."""
    core, security = Mock(), Mock()
    core.CFDataCreate.return_value = 10
    core.CFStringCreateWithCString.return_value = 11
    core.CFArrayCreate.return_value = 12
    core.CFErrorGetCode.return_value = -67843
    security.SecCertificateCreateWithData.return_value = 13
    security.SecPolicyCreateSSL.return_value = 14
    security.SecPolicyCreateRevocation.return_value = 15
    security.SecTrustSetAnchorCertificates.return_value = 0
    security.SecTrustSetAnchorCertificatesOnly.return_value = 0
    security.SecTrustSetNetworkFetchAllowed.return_value = 0
    security.SecTrustEvaluateWithError.return_value = True
    security.SecTrustGetCertificateCount.return_value = 2
    security.SecTrustGetCertificateAtIndex.side_effect = lambda _trust, index: 20 + index
    security.SecTrustSettingsCopyTrustSettings.return_value = -25300

    def create(_certificates, _policies, destination):
        """Write an owned SecTrust reference to the native output slot."""
        ctypes.cast(destination, ctypes.POINTER(ctypes.c_void_p))[0] = 16
        return 0

    def result(_trust, destination):
        """Write the native trust disposition."""
        ctypes.cast(destination, ctypes.POINTER(ctypes.c_uint32))[0] = 4
        return 0

    security.SecTrustCreateWithCertificates.side_effect = create
    security.SecTrustGetTrustResult.side_effect = result
    loader = Mock(side_effect=(core, security))
    monkeypatch.setattr(trust.ctypes, "CDLL", loader)
    trust._native_functions.cache_clear()
    try:
        yield core, security, loader
    finally:
        trust._native_functions.cache_clear()


@pytest.mark.parametrize("anchors", [None, (), (b"root",)])
def test_tls_uses_the_caller_anchors_and_both_offline_checks(frameworks, anchors):
    """Apply the same SSL hostname and anchor policy with issuer and revocation networking off."""
    core, security, loader = frameworks

    assert trust.verify_tls_request(
        request(b"Packages.Example", anchors=anchors),
        HOSTS,
    ) == struct.pack("!iI", 0, 4)

    assert [call.args[0] for call in loader.call_args_list] == [
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
        "/System/Library/Frameworks/Security.framework/Security",
    ]
    assert [call.args[1] for call in core.CFStringCreateWithCString.call_args_list] == [
        b"Packages.Example",
        b"kSecTrustSettingsApplication",
    ]
    security.SecPolicyCreateSSL.assert_called_once_with(True, 11)
    security.SecPolicyCreateRevocation.assert_called_once_with(19)
    assert security.SecTrustSetAnchorCertificates.call_count == (anchors is not None)
    assert security.SecTrustSetAnchorCertificatesOnly.call_args.args[1] is False
    assert security.SecTrustSetNetworkFetchAllowed.call_args.args[1] is False
    assert security.SecTrustEvaluateWithError.call_count == 1
    assert core.CFRelease.call_count >= 5


@pytest.mark.parametrize(
    "mode",
    ["shared", "scoped", "lookup_failure", "null_cert", "invalid_chain"],
)
def test_tls_delegates_only_application_independent_settings(frameworks, mode):
    """Do not substitute Loop's identity where the certificate trust settings depend on it."""
    core, security, _ = frameworks

    def settings(certificate, domain, destination):
        """Return one certificate's checked trust settings from the requested domain."""
        if certificate != 21 or domain != 1:
            return -25263
        if mode == "lookup_failure":
            return -25291
        ctypes.cast(destination, ctypes.POINTER(ctypes.c_void_p))[0] = 42
        return 0

    security.SecTrustSettingsCopyTrustSettings.side_effect = settings
    core.CFArrayGetCount.return_value = 1
    core.CFArrayGetValueAtIndex.return_value = 43
    core.CFDictionaryContainsKey.return_value = mode == "scoped"
    if mode == "null_cert":
        security.SecTrustGetCertificateAtIndex.side_effect = lambda *_: None
    elif mode == "invalid_chain":
        security.SecTrustGetCertificateCount.return_value = 0

    result = trust.verify_tls_request(request(), HOSTS)

    assert result == (struct.pack("!iI", 0, 4) if mode == "shared" else UNAVAILABLE)


@pytest.mark.parametrize("mode", ["trusted", "current_rejected", "date_rejected"])
def test_tls_date_constrains_current_trust(frameworks, mode):
    """Apply the requested date only for a certificate also trusted at the current time."""
    core, security, _ = frameworks
    core.CFDateCreate.return_value = 81
    security.SecTrustSetVerifyDate.return_value = -50 if mode == "date_rejected" else 0
    security.SecTrustEvaluateWithError.return_value = mode != "current_rejected"

    result = trust.verify_tls_request(request(date=123.5), HOSTS)

    assert result == (struct.pack("!iI", 0, 4) if mode == "trusted" else UNAVAILABLE)
    core.CFDateCreate.assert_called_once_with(None, 123.5)
    if mode == "current_rejected":
        security.SecTrustSetVerifyDate.assert_not_called()
    else:
        assert security.SecTrustSetVerifyDate.call_args.args[1] == 81
    assert security.SecTrustEvaluateWithError.call_count == (2 if mode == "trusted" else 1)


@pytest.mark.parametrize("checks", [0, 1, 2])
def test_dated_tls_requires_a_live_lease_through_both_checks(frameworks, checks):
    """Stop before dated verification or evidence delivery if approval has expired."""
    core, security, _ = frameworks
    core.CFDateCreate.return_value = 81
    security.SecTrustSetVerifyDate.return_value = 0
    answers = [False, False] if checks == 0 else [True] * (checks + 1) + [False, False]
    current = Mock(side_effect=answers)

    assert (
        trust.verify_tls_request(request(date=123.5), HOSTS, preliminary_current=current)
        == UNAVAILABLE
    )
    assert security.SecTrustEvaluateWithError.call_count == checks


@pytest.mark.parametrize(
    "frame",
    [
        b"",
        b"a" * (trust.MAX_TLS_REQUEST_BYTES + 1),
        request(host=b"a" * 254),
        request(chain=()),
        request(chain=(b"x",) * 33),
        request(anchors=(b"x",) * 257),
        request(only=2),
        request(only=4),
        request(date=float("nan")),
        request(date=1e100),
        request(host=b"different.example"),
        request(host=b"\xff"),
        request(chain=(b"",)),
        request(chain=(b"x" * (32 * 1024 + 1),)),
        request()[:-1],
        request()[:-6],
        request() + b"extra",
    ],
)
def test_tls_rejects_malformed_and_unapproved_inputs_before_loading_platform_code(
    frameworks,
    frame,
):
    """No invalid frame can invoke the host's certificate APIs."""
    _, _, loader = frameworks
    assert trust.verify_tls_request(frame, HOSTS) == UNAVAILABLE
    loader.assert_not_called()


@pytest.mark.parametrize("with_lease", [False, True])
def test_tls_chain_check_cannot_substitute_for_an_explicit_hostname(frameworks, with_lease):
    """Use only approved names for a preliminary verdict and recheck an explicit name."""
    core, security, _ = frameworks
    hosts = HOSTS | {"other.example"}
    security.SecTrustEvaluateWithError.side_effect = [False, True, False]

    current = Mock(return_value=True) if with_lease else None
    assert trust.verify_tls_request(
        request(host=b""),
        hosts,
        preliminary_current=current,
    ) == struct.pack("!iI", 0, 4)
    if current is not None:
        assert current.call_count == 3
    assert core.CFDataCreate.call_count == 2
    expired = Mock(return_value=False)
    assert (
        trust.verify_tls_request(request(host=b"other.example"), hosts, preliminary_current=expired)
        == UNAVAILABLE
    )
    expired.assert_not_called()
    assert [item.args[1] for item in core.CFStringCreateWithCString.call_args_list] == [
        b"other.example",
        b"packages.example",
        b"kSecTrustSettingsApplication",
        b"other.example",
    ]


@pytest.mark.parametrize(
    ("mode", "checks"),
    [("no_hosts", 0), ("no_match", 2), ("lease_expired", 1), ("verdict_stale", 1)],
)
def test_tls_chain_check_fails_without_current_approved_evidence(frameworks, mode, checks):
    """Return no preliminary success for missing, mismatched or expired approval."""
    _, security, loader = frameworks
    hosts = frozenset() if mode == "no_hosts" else HOSTS | {"other.example"}
    current = (
        Mock(side_effect=[True, False]) if mode in {"lease_expired", "verdict_stale"} else None
    )
    security.SecTrustEvaluateWithError.return_value = mode == "verdict_stale"

    assert (
        trust.verify_tls_request(request(host=b""), hosts, preliminary_current=current)
        == UNAVAILABLE
    )
    assert security.SecTrustEvaluateWithError.call_count == checks
    assert loader.call_count == (2 if hosts else 0)


@pytest.mark.parametrize(
    "case",
    ["certificate", "trust", "anchor", "anchor_mode", "fetch", "result", "system"],
)
def test_tls_fails_closed_when_native_verification_is_unavailable(frameworks, case):
    """Unsupported trust initialization or network restriction refuses verification."""
    _, security, loader = frameworks
    if case == "certificate":
        security.SecCertificateCreateWithData.return_value = None
    elif case == "system":
        loader.side_effect = OSError("missing framework")
    else:
        method = getattr(
            security,
            {
                "trust": "SecTrustCreateWithCertificates",
                "anchor": "SecTrustSetAnchorCertificates",
                "anchor_mode": "SecTrustSetAnchorCertificatesOnly",
                "fetch": "SecTrustSetNetworkFetchAllowed",
                "result": "SecTrustGetTrustResult",
            }[case],
        )
        method.side_effect = None
        method.return_value = -50

    assert trust.verify_tls_request(request(only=1), HOSTS) == UNAVAILABLE
    assert security.SecTrustEvaluateWithError.call_count == (case == "result")


@pytest.mark.parametrize("status", [None, -67843, 42])
def test_tls_returns_native_certificate_failure_without_converting_it_to_success(
    frameworks,
    status,
):
    """Forward valid native errors and fail closed for absent or invalid ones."""
    core, security, _ = frameworks

    def refuse(_trust, error):
        """Set the native error reference only when a diagnostic exists."""
        if status is not None:
            ctypes.cast(error, ctypes.POINTER(ctypes.c_void_p))[0] = 17
        return False

    def result(_trust, output):
        """Report a recoverable failure from the native evaluator."""
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = 5
        return 0

    core.CFErrorGetCode.return_value = status
    security.SecTrustEvaluateWithError.side_effect = refuse
    security.SecTrustGetTrustResult.side_effect = result

    outcome = trust.verify_tls_request(request(), HOSTS)

    assert outcome == (struct.pack("!iI", status, 5) if status == -67843 else UNAVAILABLE)
    assert core.CFErrorGetCode.call_count == (status is not None)


@pytest.fixture
def native_data(frameworks):
    """Keep test-owned byte buffers alive for CoreFoundation's borrowed data pointers."""
    core, _, _ = frameworks
    buffers = {}
    core.CFDataGetLength.side_effect = lambda reference: len(buffers[reference].raw)
    core.CFDataGetBytePtr.side_effect = lambda reference: ctypes.addressof(buffers[reference])

    def store(reference, value):
        """Associate one owned opaque reference with exactly the supplied bytes."""
        buffers[reference] = ctypes.create_string_buffer(value, len(value))

    return store


def inspection(reply):
    """Read the requested property list from a complete, length-framed reply."""
    (length,) = struct.unpack_from("!I", reply)
    assert 0 < length == len(reply) - 4
    return plistlib.loads(reply[4:])


@pytest.mark.parametrize("mode", ["approved", "denied"])
def test_tls_inspection_exports_public_result_fields(frameworks, native_data, mode):
    """Both verdicts expose Apple's native scalar values and omit private result entries."""
    core, security, _ = frameworks
    disposition = 4 if mode == "approved" else 5
    if mode == "denied":

        def refuse(_trust, error):
            """Produce an ordinary certificate failure and its native disposition."""
            ctypes.cast(error, ctypes.POINTER(ctypes.c_void_p))[0] = 17
            return False

        def decision(_trust, result):
            """Return the rejected certificate's native trust result."""
            ctypes.cast(result, ctypes.POINTER(ctypes.c_uint32))[0] = disposition
            return 0

        security.SecTrustEvaluateWithError.side_effect = refuse
        security.SecTrustGetTrustResult.side_effect = decision
    public = {
        "TrustResultValue": disposition,
        "TrustEvaluationDate": datetime(2026, 1, 1),
        "TrustRevocationChecked": False,
    }
    full = {
        **public,
        "TrustCertificateTransparency": "unexpected-type",
        "TrustResultDetails": [{"private": "host evidence"}],
    }
    security.SecTrustCopyResult.return_value = 40
    core.CFPropertyListCreateData.return_value = 41
    native_data(41, plistlib.dumps(full, fmt=plistlib.FMT_BINARY))

    assert (
        inspection(trust.verify_tls_request(request(), HOSTS, kind=trust.TLS_RESULT_REQUEST))
        == public
    )
    security.SecTrustCopyResult.assert_called_once()
    core.CFPropertyListCreateData.assert_called_once_with(None, 40, 200, 0, None)
    security.SecCertificateCopyData.assert_not_called()
    core.CFRelease.assert_any_call(40)
    core.CFRelease.assert_any_call(41)


@pytest.mark.parametrize("dated_decision", ["matching rejection", "trusted", "unavailable"])
def test_dated_tls_projection_requires_consistent_dated_evidence(
    frameworks,
    native_data,
    dated_decision,
):
    """An inspection uses dated evidence while keeping a current rejection authoritative."""
    core, security, _ = frameworks
    core.CFDateCreate.return_value = 81
    security.SecTrustSetVerifyDate.return_value = 0
    results = iter((False, dated_decision == "trusted"))

    def evaluate(_trust, output):
        """Return a native error when current-time or dated verification rejects the chain."""
        accepted = next(results)
        if not accepted and dated_decision != "unavailable":
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = 17
        return accepted

    def decision(_trust, output):
        """Differentiate a matching rejection from a historical-only success."""
        accepted = dated_decision == "trusted" and security.SecTrustSetVerifyDate.called
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = 4 if accepted else 5
        return 0

    def result(_trust):
        """Allow serialization only after the actual dated evaluation has run."""
        assert security.SecTrustSetVerifyDate.called
        return 40

    security.SecTrustEvaluateWithError.side_effect = evaluate
    security.SecTrustGetTrustResult.side_effect = decision
    security.SecTrustCopyResult.side_effect = result
    core.CFPropertyListCreateData.return_value = 41
    public = {"TrustResultValue": 5, "TrustEvaluationDate": datetime(2001, 1, 1, 0, 0, 1)}
    native_data(41, plistlib.dumps(public, fmt=plistlib.FMT_BINARY))
    reply = trust.verify_tls_request(request(date=1), HOSTS, kind=trust.TLS_RESULT_REQUEST)

    checked_date = dated_decision != "unavailable"
    assert security.SecTrustSetVerifyDate.called is checked_date
    if dated_decision == "matching rejection":
        assert inspection(reply) == public
        security.SecTrustCopyResult.assert_called_once()
    else:
        assert reply == NO_INSPECTION
        security.SecTrustCopyResult.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    ["corrupt", "wrong_type", "wrong_disposition", "bool_result", "empty", "null_pointer"],
)
def test_tls_inspection_refuses_invalid_native_result(frameworks, native_data, mode):
    """Unusable or contradictory result evidence never becomes a caller-side result."""
    core, security, _ = frameworks
    security.SecTrustCopyResult.return_value = 40
    core.CFPropertyListCreateData.return_value = 41
    if mode == "bool_result":

        def decision(_trust, output):
            """Select Proceed, which must not be encoded as the boolean true."""
            ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = 1
            return 0

        security.SecTrustGetTrustResult.side_effect = decision
    values = {
        "wrong_type": [4],
        "wrong_disposition": {"TrustResultValue": 5},
        "bool_result": {"TrustResultValue": True},
    }.get(mode, {"TrustResultValue": 4})
    data = b"corrupt" if mode == "corrupt" else plistlib.dumps(values, fmt=plistlib.FMT_BINARY)
    native_data(41, b"" if mode == "empty" else data)
    if mode == "null_pointer":
        core.CFDataGetBytePtr.side_effect = None
        core.CFDataGetBytePtr.return_value = None

    assert (
        trust.verify_tls_request(request(), HOSTS, kind=trust.TLS_RESULT_REQUEST) == NO_INSPECTION
    )


@pytest.mark.parametrize("root", ["supplied", "builtin", "private", "missing_evidence"])
def test_tls_chain_discloses_only_supplied_or_system_certificates(frameworks, native_data, root):
    """Complete DER output can include a built-in root without publishing keychain certificates."""
    core, security, _ = frameworks
    native_data(20, b"leaf")
    native_data(21, b"root")
    security.SecCertificateCopyData.side_effect = lambda certificate: certificate
    core.CFArrayGetCount.return_value = 0

    def settings(certificate, domain, destination):
        """Expose system evidence only for an explicitly built-in root."""
        if certificate != 21 or domain != (2 if root in {"builtin", "missing_evidence"} else 1):
            return -25300
        ctypes.cast(destination, ctypes.POINTER(ctypes.c_void_p))[0] = (
            None if root == "missing_evidence" else 42
        )
        return 0

    security.SecTrustSettingsCopyTrustSettings.side_effect = settings
    reply = trust.verify_tls_request(
        request(anchors=(b"root",) if root == "supplied" else None),
        HOSTS,
        kind=trust.TLS_CHAIN_REQUEST,
    )

    if root in {"supplied", "builtin"}:
        assert inspection(reply) == [b"leaf", b"root"]
    else:
        assert reply == NO_INSPECTION
    security.SecTrustCopyResult.assert_not_called()


@pytest.mark.parametrize("mode", ["count", "missing", "too_large", "oversized_plist"])
def test_tls_chain_inspection_keeps_certificate_and_reply_bounds(frameworks, native_data, mode):
    """Missing chain evidence and oversized replies produce no partial certificates."""
    core, security, _ = frameworks

    def reject(_trust, error):
        """Return a certificate error so chain inspection handles the failure natively."""
        ctypes.cast(error, ctypes.POINTER(ctypes.c_void_p))[0] = 17
        return False

    def result(_trust, output):
        """Return Apple's recoverable trust failure disposition."""
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = 5
        return 0

    security.SecTrustEvaluateWithError.side_effect = reject
    security.SecTrustGetTrustResult.side_effect = result
    security.SecTrustGetCertificateCount.return_value = {"count": 0, "missing": 1}.get(
        mode,
        17 if mode == "too_large" else 16,
    )
    if mode == "missing":
        security.SecTrustGetCertificateAtIndex.side_effect = lambda *_: None
    core.CFArrayGetCount.return_value = 0
    security.SecTrustSettingsCopyTrustSettings.return_value = 0

    def system_settings(_certificate, _domain, output):
        """Return a system-only settings reference for the fixture's public roots."""
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = 42
        return 0

    security.SecTrustSettingsCopyTrustSettings.side_effect = system_settings
    security.SecCertificateCopyData.side_effect = lambda certificate: certificate
    for index in range(17):
        native_data(20 + index, bytes([index]) * (32 * 1024))

    outcome = trust.verify_tls_request(request(), HOSTS, kind=trust.TLS_CHAIN_REQUEST)

    assert outcome == NO_INSPECTION


@pytest.mark.parametrize("kind", [trust.TLS_RESULT_REQUEST, trust.TLS_CHAIN_REQUEST, b"\xff"])
def test_tls_inspection_never_evaluates_unapproved_hosts(frameworks, kind):
    """Inspection uses the existing hostname authorization before reading any host state."""
    _, security, loader = frameworks

    assert trust.verify_tls_request(request(b"other.example"), HOSTS, kind=kind) == NO_INSPECTION
    loader.assert_not_called()
    security.SecTrustEvaluateWithError.assert_not_called()
