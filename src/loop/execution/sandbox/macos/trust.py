"""Evaluate scoped TLS server certificates through macOS without network retrieval."""

import ctypes
import plistlib
import struct
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from functools import cache
from typing import NamedTuple

TLS_VERIFICATION_REQUEST = b"\x01"
TLS_RESULT_REQUEST = b"\x02"
TLS_CHAIN_REQUEST = b"\x03"
TLS_REQUESTS = frozenset({TLS_VERIFICATION_REQUEST, TLS_RESULT_REQUEST, TLS_CHAIN_REQUEST})
MAX_TLS_REQUEST_BYTES = 512 * 1024
_MAX_TLS_INSPECTION_BYTES = 512 * 1024
_MAX_CERTIFICATE_BYTES = 32 * 1024
_MAX_CHAIN_CERTIFICATES = 32
_MAX_ANCHOR_CERTIFICATES = 256
_SYSTEM_ANCHORS = 0xFFFF  # No caller-supplied anchor array.
_REQUEST_HEADER = struct.Struct("!HHHB")
_VERIFY_DATE = struct.Struct("!d")
_ANCHORS_ONLY = 1
_HAS_VERIFY_DATE = 2
_CF_EPOCH = datetime(2001, 1, 1)
_EARLIEST_VERIFY_DATE = (datetime.min - _CF_EPOCH).total_seconds()
_LATEST_VERIFY_DATE = (datetime.max.replace(microsecond=0) - _CF_EPOCH).total_seconds()
_CERTIFICATE_LENGTH = struct.Struct("!I")
_REPLY = struct.Struct("!iI")
_INSPECTION_LENGTH = struct.Struct("!I")
_CF_BINARY_PROPERTY_LIST = 200
_REVOCATION_USE_ANY = 3  # kSecRevocationUseAnyAvailableMethod
_REVOCATION_OFFLINE = 16  # kSecRevocationNetworkAccessDisabled
_TRUST_SETTINGS_ABSENT = frozenset({-25300, -25263})  # ItemNotFound, NoTrustSettings.
_SYSTEM_TRUST_DOMAIN = 2  # kSecTrustSettingsDomainSystem
_TRUST_DOMAINS = (0, 1, _SYSTEM_TRUST_DOMAIN)  # User, admin, system.
_SUCCESSFUL_RESULTS = frozenset({1, 4})  # Proceed, Unspecified.
_RESULT_TYPES = {
    "Organization": str,
    "TrustCertificateTransparency": bool,
    "TrustEvaluationDate": datetime,
    "TrustExpirationDate": datetime,
    "TrustExtendedValidation": bool,
    "TrustQCStatements": str,
    "TrustQWACValidation": bool,
    "TrustResultValue": int,
    "TrustRevocationChecked": bool,
}


class _Evaluation(NamedTuple):
    """Keep the Apple verdict and any requested, disclosable output together."""

    status: int
    result: int
    inspection: bytes = b""


_UNAVAILABLE = _Evaluation(-25291, 0)  # errSecNotAvailable, kSecTrustResultInvalid


def _framework(name: str, functions: tuple) -> ctypes.CDLL:
    """Bind fixed functions from a system framework without consulting search paths."""
    library = ctypes.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")
    for symbol, result, *arguments in functions:
        function = getattr(library, symbol)
        function.restype = result
        function.argtypes = arguments
    return library


@cache
def _native_functions() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Bind the public certificate, policy and trust APIs used by the verifier."""
    pointer = ctypes.c_void_p
    out = ctypes.POINTER(pointer)
    core = _framework(
        "CoreFoundation",
        (
            ("CFRelease", None, pointer),
            ("CFDataCreate", pointer, pointer, ctypes.c_char_p, ctypes.c_long),
            ("CFDataGetLength", ctypes.c_long, pointer),
            ("CFDataGetBytePtr", pointer, pointer),
            ("CFStringCreateWithCString", pointer, pointer, ctypes.c_char_p, ctypes.c_uint32),
            ("CFArrayCreate", pointer, pointer, out, ctypes.c_long, pointer),
            ("CFArrayGetCount", ctypes.c_long, pointer),
            ("CFArrayGetValueAtIndex", pointer, pointer, ctypes.c_long),
            ("CFDictionaryContainsKey", ctypes.c_bool, pointer, pointer),
            ("CFErrorGetCode", ctypes.c_long, pointer),
            ("CFDateCreate", pointer, pointer, ctypes.c_double),
            (
                "CFPropertyListCreateData",
                pointer,
                pointer,
                pointer,
                ctypes.c_long,
                ctypes.c_ulong,
                out,
            ),
        ),
    )
    security = _framework(
        "Security",
        (
            ("SecCertificateCreateWithData", pointer, pointer, pointer),
            ("SecCertificateCopyData", pointer, pointer),
            ("SecPolicyCreateSSL", pointer, ctypes.c_bool, pointer),
            ("SecPolicyCreateRevocation", pointer, ctypes.c_ulong),
            ("SecTrustCreateWithCertificates", ctypes.c_int32, pointer, pointer, out),
            ("SecTrustSetAnchorCertificates", ctypes.c_int32, pointer, pointer),
            ("SecTrustSetAnchorCertificatesOnly", ctypes.c_int32, pointer, ctypes.c_bool),
            ("SecTrustSetNetworkFetchAllowed", ctypes.c_int32, pointer, ctypes.c_bool),
            ("SecTrustSetVerifyDate", ctypes.c_int32, pointer, pointer),
            ("SecTrustEvaluateWithError", ctypes.c_bool, pointer, out),
            ("SecTrustGetTrustResult", ctypes.c_int32, pointer, ctypes.POINTER(ctypes.c_uint32)),
            ("SecTrustCopyResult", pointer, pointer),
            ("SecTrustGetCertificateCount", ctypes.c_long, pointer),
            ("SecTrustGetCertificateAtIndex", pointer, pointer, ctypes.c_long),
            ("SecTrustSettingsCopyTrustSettings", ctypes.c_int32, pointer, ctypes.c_uint32, out),
        ),
    )
    return core, security


def _application_independent_chain(
    core: ctypes.CDLL,
    security: ctypes.CDLL,
    trust: ctypes.c_void_p,
    retain: Callable[[int | None], int],
) -> tuple[tuple[int, bool], ...] | None:
    """Check the chain for caller-specific settings and identify its built-in roots."""
    count = security.SecTrustGetCertificateCount(trust)
    if not 1 <= count <= _MAX_CHAIN_CERTIFICATES:
        return None
    application_key = retain(
        core.CFStringCreateWithCString(None, b"kSecTrustSettingsApplication", 0x08000100),
    )
    chain = []
    for index in range(count):
        certificate = security.SecTrustGetCertificateAtIndex(trust, index)
        if not certificate:
            return None
        system_root = False
        for domain in _TRUST_DOMAINS:
            settings = ctypes.c_void_p()
            status = security.SecTrustSettingsCopyTrustSettings(
                certificate,
                domain,
                ctypes.byref(settings),
            )
            if status in _TRUST_SETTINGS_ABSENT:
                continue
            if status != 0:
                return None
            entries = retain(settings.value)
            if any(
                core.CFDictionaryContainsKey(
                    core.CFArrayGetValueAtIndex(entries, index),
                    application_key,
                )
                for index in range(core.CFArrayGetCount(entries))
            ):
                return None
            # Only the immutable system domain can establish public root provenance.
            system_root |= domain == _SYSTEM_TRUST_DOMAIN
        chain.append((certificate, system_root))
    return tuple(chain)


def _data_bytes(core: ctypes.CDLL, reference: int, maximum: int) -> bytes:
    """Copy a bounded native data value before releasing its owner."""
    length = core.CFDataGetLength(reference)
    address = core.CFDataGetBytePtr(reference)
    if not 0 < length <= maximum or not address:
        raise ValueError("Invalid native TLS inspection data.")
    return ctypes.string_at(address, length)


def _result_dictionary(
    core: ctypes.CDLL,
    security: ctypes.CDLL,
    trust: ctypes.c_void_p,
    result: int,
    retain: Callable[[int | None], int],
) -> bytes:
    """Expose the documented scalar results without private trust settings or diagnostics."""
    native = retain(security.SecTrustCopyResult(trust))
    # kCFPropertyListBinaryFormat_v1_0 preserves native dates, numbers and booleans.
    serialized = retain(
        core.CFPropertyListCreateData(None, native, _CF_BINARY_PROPERTY_LIST, 0, None),
    )
    values = plistlib.loads(
        _data_bytes(core, serialized, _MAX_TLS_INSPECTION_BYTES),
        fmt=plistlib.FMT_BINARY,
    )
    if not isinstance(values, dict):
        return b""
    summary = {
        key: value for key, value in values.items() if isinstance(value, _RESULT_TYPES.get(key, ()))
    }
    disposition = summary.get("TrustResultValue")
    if disposition != result or isinstance(disposition, bool):
        return b""
    return plistlib.dumps(summary, fmt=plistlib.FMT_BINARY)


def _evaluated_chain(
    core: ctypes.CDLL,
    security: ctypes.CDLL,
    chain: tuple[tuple[int, bool], ...],
    supplied: frozenset[bytes],
    retain: Callable[[int | None], int],
) -> bytes:
    """Export the complete chain only when every certificate can be disclosed."""
    certificates = []
    size = 0
    for certificate, system_root in chain:
        data = _data_bytes(
            core,
            retain(security.SecCertificateCopyData(certificate)),
            _MAX_CERTIFICATE_BYTES,
        )
        if not system_root and data not in supplied:
            return b""
        size += len(data)
        if size > _MAX_TLS_INSPECTION_BYTES:
            return b""
        certificates.append(data)
    return plistlib.dumps(certificates, fmt=plistlib.FMT_BINARY)


def _evaluate(
    hostnames: tuple[bytes, ...],
    chain: tuple[bytes, ...],
    anchors: tuple[bytes, ...] | None,
    anchors_only: bool,
    current: Callable[[], bool] | None,
    kind: bytes,
    verify_date: float | None = None,
) -> _Evaluation:
    """Run Apple's TLS server, chain and cached revocation checks with fresh inputs."""
    core, security = _native_functions()
    with ExitStack() as references:

        def retain(reference: int | None) -> int:
            """Track one owned native return value until the evaluation completes."""
            if not reference:
                raise ValueError("Invalid native TLS evaluation input.")
            references.callback(core.CFRelease, reference)
            return reference

        def array(values: tuple[int, ...]) -> int:
            """Keep the array and all its elements alive for native evaluation."""
            items = (ctypes.c_void_p * len(values))(*values)
            return retain(core.CFArrayCreate(None, items, len(values), None))

        def certificates(values: tuple[bytes, ...]) -> int:
            """Convert typed DER bytes to native certificate references."""
            parsed = []
            for value in values:
                decoded = retain(core.CFDataCreate(None, value, len(value)))
                parsed.append(retain(security.SecCertificateCreateWithData(None, decoded)))
            return array(tuple(parsed))

        leaf_chain = certificates(chain)
        anchor_certificates = None if anchors is None else certificates(anchors)
        revocation = retain(
            security.SecPolicyCreateRevocation(_REVOCATION_USE_ANY | _REVOCATION_OFFLINE),
        )
        date = None if verify_date is None else retain(core.CFDateCreate(None, verify_date))
        verdict = _UNAVAILABLE
        trust = None
        for hostname in hostnames:
            trust = None
            live_failure = None
            if current is not None and not current():
                return _UNAVAILABLE
            # A caller's date constrains the verification. It cannot restore current trust.
            if date is not None:
                live = _evaluate(
                    (hostname,),
                    chain,
                    anchors,
                    anchors_only,
                    current,
                    TLS_VERIFICATION_REQUEST,
                )
                if live.status != 0:
                    if kind == TLS_VERIFICATION_REQUEST or live == _UNAVAILABLE:
                        verdict = live
                        continue
                    live_failure = live
                if current is not None and not current():
                    return _UNAVAILABLE
            server = retain(core.CFStringCreateWithCString(None, hostname, 0x08000100))  # UTF-8
            ssl = retain(security.SecPolicyCreateSSL(True, server))
            policies = array((ssl, revocation))
            trust = ctypes.c_void_p()
            status = security.SecTrustCreateWithCertificates(
                leaf_chain,
                policies,
                ctypes.byref(trust),
            )
            if status != 0:
                return _UNAVAILABLE
            retain(trust.value)
            if (
                anchor_certificates is not None
                and security.SecTrustSetAnchorCertificates(trust, anchor_certificates) != 0
            ):
                return _UNAVAILABLE
            if (
                security.SecTrustSetAnchorCertificatesOnly(trust, anchors_only) != 0
                or security.SecTrustSetNetworkFetchAllowed(trust, False) != 0
                or date is not None
                and security.SecTrustSetVerifyDate(trust, date) != 0
            ):
                return _UNAVAILABLE
            error = ctypes.c_void_p()
            verified = security.SecTrustEvaluateWithError(trust, ctypes.byref(error))
            code = core.CFErrorGetCode(retain(error.value)) if error.value else 0
            result = ctypes.c_uint32()
            if security.SecTrustGetTrustResult(trust, ctypes.byref(result)) != 0:
                return _UNAVAILABLE
            if verified or -(1 << 31) <= code < 0:
                verdict = _Evaluation(0 if verified else code, result.value)
            else:
                verdict = _UNAVAILABLE
            if live_failure is not None and verdict != live_failure:
                # A dated projection must agree with the authoritative current rejection.
                trust = None
                verdict = live_failure
            elif verified:
                break
        if trust is None:
            return verdict
        if not 1 <= verdict.result <= 7 or (verdict.status == 0) != (
            verdict.result in _SUCCESSFUL_RESULTS
        ):
            return _UNAVAILABLE if verdict.status == 0 else verdict
        if kind == TLS_VERIFICATION_REQUEST and verdict.status != 0:
            return verdict
        evaluated = _application_independent_chain(core, security, trust, retain)
        if evaluated is None:
            return _UNAVAILABLE
        if kind == TLS_RESULT_REQUEST:
            return verdict._replace(
                inspection=_result_dictionary(core, security, trust, verdict.result, retain),
            )
        if kind == TLS_CHAIN_REQUEST:
            return verdict._replace(
                inspection=_evaluated_chain(
                    core,
                    security,
                    evaluated,
                    frozenset((*chain, *(anchors or ()))),
                    retain,
                ),
            )
        return verdict


def verify_tls_request(
    data: bytes,
    approved_hosts: frozenset[str],
    *,
    preliminary_current: Callable[[], bool] | None = None,
    kind: bytes = TLS_VERIFICATION_REQUEST,
) -> bytes:
    """Return offline trust evidence for the selected request to an approved HTTPS name.

    Args:
        data (bytes): Length-framed hostname, chain, anchors, anchor mode and optional date.
        approved_hosts (frozenset[str]): Bounded HTTPS hostnames authorized for the attempt.
        preliminary_current (Callable[[], bool] | None): The broker's shared lease and work
            deadline for preliminary and dated checks.
        kind (bytes): Wire selector for the verdict, result dictionary or evaluated chain.

    Returns:
        bytes: Fixed native verdict or a length-prefixed binary property list. A zero length
            means the inspection was unavailable or could not be disclosed.
    """
    unavailable = (
        _REPLY.pack(_UNAVAILABLE.status, _UNAVAILABLE.result)
        if kind == TLS_VERIFICATION_REQUEST
        else _INSPECTION_LENGTH.pack(0)
    )
    if kind not in TLS_REQUESTS or not _REQUEST_HEADER.size <= len(data) <= MAX_TLS_REQUEST_BYTES:
        return unavailable
    host_length, chain_count, anchor_count, flags = _REQUEST_HEADER.unpack_from(data)
    use_system_anchors = anchor_count == _SYSTEM_ANCHORS
    anchor_count = 0 if use_system_anchors else anchor_count
    if (
        host_length > 253
        or not 1 <= chain_count <= _MAX_CHAIN_CERTIFICATES
        or anchor_count > _MAX_ANCHOR_CERTIFICATES
        or flags & ~(_ANCHORS_ONLY | _HAS_VERIFY_DATE)
    ):
        return unavailable
    offset = _REQUEST_HEADER.size + host_length
    try:
        hostname = data[_REQUEST_HEADER.size : offset].decode("ascii")
        if not approved_hosts or (hostname and hostname.lower() not in approved_hosts):
            return unavailable
        verify_date = None
        if flags & _HAS_VERIFY_DATE:
            (verify_date,) = _VERIFY_DATE.unpack_from(data, offset)
            if not _EARLIEST_VERIFY_DATE <= verify_date <= _LATEST_VERIFY_DATE:
                return unavailable
            offset += _VERIFY_DATE.size
        values = []
        for _ in range(chain_count + anchor_count):
            (size,) = _CERTIFICATE_LENGTH.unpack_from(data, offset)
            offset += _CERTIFICATE_LENGTH.size
            if not 0 < size <= min(_MAX_CERTIFICATE_BYTES, len(data) - offset):
                return unavailable
            values.append(data[offset : offset + size])
            offset += size
        if len(data) != offset:
            return unavailable
        # A standard SSL policy may deliberately omit the hostname for a preliminary
        # chain check. Require a valid verdict for one approved name. A named check
        # always evaluates only its requested name and cannot reuse this verdict.
        candidates = (hostname,) if hostname else tuple(sorted(approved_hosts))
        current = preliminary_current if not hostname or verify_date is not None else None
        verdict = _evaluate(
            tuple(name.encode("ascii") for name in candidates),
            tuple(values[:chain_count]),
            None if use_system_anchors else tuple(values[chain_count:]),
            bool(flags & _ANCHORS_ONLY),
            current,
            kind,
            verify_date,
        )
        if not hostname and (verdict.status != 0 or (current is not None and not current())):
            return unavailable
        if hostname and verify_date is not None and current is not None and not current():
            return unavailable
        if kind == TLS_VERIFICATION_REQUEST:
            return _REPLY.pack(verdict.status, verdict.result)
        if len(verdict.inspection) > _MAX_TLS_INSPECTION_BYTES:
            return unavailable
        return _INSPECTION_LENGTH.pack(len(verdict.inspection)) + verdict.inspection
    except OSError, UnicodeError, ValueError, struct.error:
        return unavailable
