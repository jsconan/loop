/* Relay the ordinary Apple TLS server policy to the attempt's scoped verifier. The child
 * retains no trustd access. Only the hostname, caller-provided DER and anchor mode cross the wire. */
#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "proxy_bridge.h"

#define MAX_REQUEST_BYTES (512 * 1024)
#define MAX_INSPECTION_BYTES (512 * 1024)
#define MAX_CERTIFICATE_BYTES (32 * 1024)
#define MAX_CHAIN_CERTIFICATES 32
#define MAX_ANCHOR_CERTIFICATES 256

enum trust_request {
    VERIFY_TRUST = 1,
    COPY_TRUST_RESULT = 2,
    COPY_CERTIFICATE_CHAIN = 3,
};

static os_unfair_lock borrowed_chain_lock = OS_UNFAIR_LOCK_INIT;
static const char borrowed_chain_key;

static void check_trust_field(const void *key, const void *value, void *allowed) {
    (void)value;
    if (!CFEqual(key, CFSTR("certificates")) && !CFEqual(key, CFSTR("anchors")) &&
        !CFEqual(key, CFSTR("anchorsOnly")) && !CFEqual(key, CFSTR("keychainsAllowed")) &&
        !CFEqual(key, CFSTR("policies")) && !CFEqual(key, CFSTR("verifyDate")) &&
        !CFEqual(key, CFSTR("result")) && !CFEqual(key, CFSTR("chain")) &&
        !CFEqual(key, CFSTR("details")) && !CFEqual(key, CFSTR("info"))) {
        *(bool *)allowed = false;
    }
}

static CFDictionaryRef standard_trust_inputs(SecTrustRef trust) {
    /* These Apple SPI entrypoints inspect caller-side state only. The broker reconstructs a
     * fresh trust using public APIs; this native representation never crosses the socket. */
    CFDataRef (*serialize)(SecTrustRef, CFErrorRef *) =
        dlsym(RTLD_DEFAULT, "SecTrustSerialize");
    const uint8_t *(*decode)(CFAllocatorRef, CFPropertyListRef *, CFErrorRef *,
                             const uint8_t *, const uint8_t *) =
        dlsym(RTLD_DEFAULT, "der_decode_plist");
    if (!serialize || !decode) return NULL;
    CFDataRef data = serialize(trust, NULL);
    if (!data) return NULL;
    CFPropertyListRef decoded = NULL;
    const uint8_t *start = CFDataGetBytePtr(data);
    const uint8_t *end = start + CFDataGetLength(data);
    bool allowed = decode(NULL, &decoded, NULL, start, end) == end &&
                   decoded && CFGetTypeID(decoded) == CFDictionaryGetTypeID();
    CFRelease(data);
    if (allowed) CFDictionaryApplyFunction(decoded, check_trust_field, &allowed);
    if (!allowed && decoded) CFRelease(decoded);
    return allowed ? decoded : NULL;
}

static bool canonical_hostname(SecTrustRef trust, char hostname[254]) {
    CFArrayRef policies = NULL;
    if (SecTrustCopyPolicies(trust, &policies) != errSecSuccess || !policies) return false;
    bool matches = false;
    if (CFArrayGetCount(policies) == 1) {
        SecPolicyRef policy = (SecPolicyRef)CFArrayGetValueAtIndex(policies, 0);
        CFDictionaryRef properties = SecPolicyCopyProperties(policy);
        CFStringRef name = properties ? CFDictionaryGetValue(properties, kSecPolicyName) : NULL;
        hostname[0] = '\0';
        if (!name || (CFGetTypeID(name) == CFStringGetTypeID() &&
                      CFStringGetCString(name, hostname, 254, kCFStringEncodingASCII) &&
                      hostname[0] && strlen(hostname) == (size_t)CFStringGetLength(name))) {
            SecPolicyRef canonical = SecPolicyCreateSSL(true, name);
            if (canonical) {
                matches = CFEqual(policy, canonical);
                CFRelease(canonical);
            }
        }
        if (properties) CFRelease(properties);
    }
    CFRelease(policies);
    return matches;
}

static void append_word(uint8_t *target, uint16_t value) {
    value = htons(value);
    memcpy(target, &value, sizeof(value));
}

static void append_integer(uint8_t *target, uint32_t value) {
    value = htonl(value);
    memcpy(target, &value, sizeof(value));
}

static bool append_certificates(uint8_t *data, size_t *offset, CFArrayRef certificates) {
    if (!certificates) return true;
    for (CFIndex index = 0; index < CFArrayGetCount(certificates); ++index) {
        CFDataRef certificate = CFArrayGetValueAtIndex(certificates, index);
        if (CFGetTypeID(certificate) != CFDataGetTypeID()) return false;
        CFIndex length = CFDataGetLength(certificate);
        if (length <= 0 || length > MAX_CERTIFICATE_BYTES ||
            sizeof(uint32_t) + (size_t)length > MAX_REQUEST_BYTES + 5 - *offset) return false;
        append_integer(data + *offset, (uint32_t)length);
        *offset += sizeof(uint32_t);
        memcpy(data + *offset, CFDataGetBytePtr(certificate), (size_t)length);
        *offset += (size_t)length;
    }
    return true;
}

static size_t encode_request(SecTrustRef trust, enum trust_request kind, uint8_t *data) {
    char hostname[254];
    if (!canonical_hostname(trust, hostname)) return 0;
    CFDictionaryRef inputs = standard_trust_inputs(trust);
    if (!inputs) return 0;
    CFArrayRef chain = CFDictionaryGetValue(inputs, CFSTR("certificates"));
    CFArrayRef anchors = CFDictionaryGetValue(inputs, CFSTR("anchors"));
    CFBooleanRef keys = CFDictionaryGetValue(inputs, CFSTR("keychainsAllowed"));
    CFBooleanRef only = CFDictionaryGetValue(inputs, CFSTR("anchorsOnly"));
    CFDateRef date = CFDictionaryGetValue(inputs, CFSTR("verifyDate"));
    double verify_time = date && CFGetTypeID(date) == CFDateGetTypeID()
        ? CFDateGetAbsoluteTime(date) : NAN;
    size_t offset = 0;
    if (chain && CFGetTypeID(chain) == CFArrayGetTypeID() && CFArrayGetCount(chain) > 0 &&
        CFArrayGetCount(chain) <= MAX_CHAIN_CERTIFICATES &&
        (!anchors || (CFGetTypeID(anchors) == CFArrayGetTypeID() &&
                      CFArrayGetCount(anchors) <= MAX_ANCHOR_CERTIFICATES)) &&
        keys == kCFBooleanTrue && (only == kCFBooleanFalse || only == kCFBooleanTrue) &&
        (!date || isfinite(verify_time))) {
        size_t name_length = strlen(hostname);
        data[0] = (uint8_t)kind;
        append_word(data + 5, (uint16_t)name_length);
        append_word(data + 7, (uint16_t)CFArrayGetCount(chain));
        append_word(data + 9, anchors ? (uint16_t)CFArrayGetCount(anchors) : UINT16_MAX);
        data[11] = (uint8_t)(only == kCFBooleanTrue);
        memcpy(data + 12, hostname, name_length);
        offset = 12 + name_length;
        if (date) {
            uint64_t bits;
            memcpy(&bits, &verify_time, sizeof(bits));
            data[11] |= 2;
            append_integer(data + offset, (uint32_t)(bits >> 32));
            append_integer(data + offset + 4, (uint32_t)bits);
            offset += sizeof(bits);
        }
        if (append_certificates(data, &offset, chain) &&
            append_certificates(data, &offset, anchors)) {
            append_integer(data + 1, (uint32_t)(offset - 5));
        } else {
            offset = 0;
        }
    }
    CFRelease(inputs);
    return offset;
}

static bool transfer(int socket_fd, uint8_t *bytes, size_t size, bool outgoing) {
    while (size) {
        ssize_t transferred = outgoing ? send(socket_fd, bytes, size, 0) :
                                         recv(socket_fd, bytes, size, 0);
        if (transferred < 0 && errno == EINTR) continue;
        if (transferred <= 0) return false;
        bytes += transferred;
        size -= (size_t)transferred;
    }
    return true;
}

static int send_trust_request(SecTrustRef trust, enum trust_request kind, bool *delegated) {
    *delegated = false;
    if (!trust || !loop_has_http_proxy()) return -1;
    struct sockaddr_un endpoint;
    if (!loop_broker_address(&endpoint)) return -1;
    uint8_t *request = malloc(MAX_REQUEST_BYTES + 5);
    if (!request) return -1;
    size_t size = encode_request(trust, kind, request);
    if (!size) {
        free(request);
        return -1;
    }
    *delegated = true;
    int channel = socket(AF_UNIX, SOCK_STREAM, 0);
    if (channel >= 0) {
        struct timeval timeout = { .tv_sec = 3 };
        int one = 1;
        if (fcntl(channel, F_SETFD, FD_CLOEXEC) != 0 ||
            setsockopt(channel, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0 ||
            setsockopt(channel, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
            setsockopt(channel, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) != 0 ||
            connect(channel, (struct sockaddr *)&endpoint, endpoint.sun_len) != 0 ||
            !transfer(channel, request, size, true)) {
            close(channel);
            channel = -1;
        }
    }
    free(request);
    return channel;
}

static bool evaluate_through_broker(SecTrustRef trust, OSStatus *status,
                                    SecTrustResultType *result) {
    bool delegated;
    int channel = send_trust_request(trust, VERIFY_TRUST, &delegated);
    *status = errSecNotAvailable;
    *result = kSecTrustResultInvalid;
    if (channel < 0) return delegated;
    uint32_t reply[2];
    bool received = transfer(channel, (uint8_t *)reply, sizeof(reply), false);
    close(channel);
    if (received) {
        OSStatus verdict = (OSStatus)ntohl(reply[0]);
        SecTrustResultType disposition = (SecTrustResultType)ntohl(reply[1]);
        if (verdict != errSecSuccess || disposition == kSecTrustResultProceed ||
            disposition == kSecTrustResultUnspecified) {
            *status = verdict;
            *result = disposition;
        }
    }
    return true;
}

static bool bridge_evaluate(SecTrustRef trust, CFErrorRef *error) {
    OSStatus status;
    SecTrustResultType result;
    if (!evaluate_through_broker(trust, &status, &result)) {
        return SecTrustEvaluateWithError(trust, error);
    }
    if (error) *error = status ? CFErrorCreate(NULL, kCFErrorDomainOSStatus, status, NULL) : NULL;
    return status == errSecSuccess;
}

static OSStatus bridge_result(SecTrustRef trust, SecTrustResultType *result) {
    OSStatus status;
    if (!result || !evaluate_through_broker(trust, &status, result)) {
        return SecTrustGetTrustResult(trust, result);
    }
    return *result == kSecTrustResultInvalid ? status : errSecSuccess;
}

/* SecTrustEvaluate remains part of the legacy caller ABI. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static OSStatus bridge_legacy_evaluate(SecTrustRef trust, SecTrustResultType *result) {
    OSStatus status;
    SecTrustResultType disposition;
    if (!evaluate_through_broker(trust, &status, &disposition)) {
        return SecTrustEvaluate(trust, result);
    }
    if (result) *result = disposition;
    return disposition == kSecTrustResultInvalid ? status : errSecSuccess;
}
#pragma clang diagnostic pop

static CFPropertyListRef copy_trust_inspection(SecTrustRef trust, enum trust_request kind,
                                                bool *delegated) {
    int channel = send_trust_request(trust, kind, delegated);
    if (channel < 0) return NULL;
    uint32_t length;
    CFDataRef reply = NULL;
    if (transfer(channel, (uint8_t *)&length, sizeof(length), false)) {
        length = ntohl(length);
        if (length && length <= MAX_INSPECTION_BYTES) {
            uint8_t *bytes = malloc(length);
            if (bytes && transfer(channel, bytes, length, false)) {
                reply = CFDataCreate(NULL, bytes, length);
            }
            free(bytes);
        }
    }
    close(channel);
    if (!reply) return NULL;
    CFPropertyListRef result = CFPropertyListCreateWithData(
        NULL, reply, kCFPropertyListImmutable, NULL, NULL);
    CFRelease(reply);
    return result;
}

static CFDictionaryRef bridge_copy_result(SecTrustRef trust) {
    bool delegated;
    CFPropertyListRef result = copy_trust_inspection(trust, COPY_TRUST_RESULT, &delegated);
    if (!delegated) return SecTrustCopyResult(trust);
    if (result && CFGetTypeID(result) != CFDictionaryGetTypeID()) {
        CFRelease(result);
        return NULL;
    }
    return (CFDictionaryRef)result;
}

static CFArrayRef decode_evaluated_chain(CFPropertyListRef payload) {
    if (CFGetTypeID(payload) != CFArrayGetTypeID()) return NULL;
    CFArrayRef values = (CFArrayRef)payload;
    CFIndex count = CFArrayGetCount(values);
    if (count < 1 || count > MAX_CHAIN_CERTIFICATES) return NULL;
    CFMutableArrayRef chain = CFArrayCreateMutable(NULL, count, &kCFTypeArrayCallBacks);
    if (!chain) return NULL;
    for (CFIndex index = 0; index < count; ++index) {
        CFDataRef data = CFArrayGetValueAtIndex(values, index);
        SecCertificateRef certificate = NULL;
        if (CFGetTypeID(data) == CFDataGetTypeID() && CFDataGetLength(data) > 0 &&
            CFDataGetLength(data) <= MAX_CERTIFICATE_BYTES) {
            certificate = SecCertificateCreateWithData(NULL, data);
        }
        if (!certificate) {
            CFRelease(chain);
            return NULL;
        }
        CFArrayAppendValue(chain, certificate);
        CFRelease(certificate);
    }
    return chain;
}

static CFArrayRef copy_evaluated_chain(SecTrustRef trust, bool *delegated) {
    CFPropertyListRef payload = copy_trust_inspection(trust, COPY_CERTIFICATE_CHAIN, delegated);
    if (!payload) return NULL;
    CFArrayRef chain = decode_evaluated_chain(payload);
    CFRelease(payload);
    return chain;
}

static CFArrayRef bridge_copy_chain(SecTrustRef trust) {
    bool delegated;
    CFArrayRef chain = copy_evaluated_chain(trust, &delegated);
    if (delegated) return chain;
    if (__builtin_available(macOS 12.0, *)) return SecTrustCopyCertificateChain(trust);
    return NULL;
}

static CFIndex bridge_certificate_count(SecTrustRef trust) {
    bool delegated;
    CFArrayRef chain = copy_evaluated_chain(trust, &delegated);
    if (!delegated) return SecTrustGetCertificateCount(trust);
    if (!chain) return SecTrustGetCertificateAtIndex(trust, 0) ? 1 : 0;
    CFIndex count = CFArrayGetCount(chain);
    CFRelease(chain);
    return count;
}

static SecCertificateRef bridge_certificate_at_index(SecTrustRef trust, CFIndex index) {
    if (!trust || index < 0) return NULL;
    if (index == 0) return SecTrustGetCertificateAtIndex(trust, 0);

    bool delegated;
    CFArrayRef chain = copy_evaluated_chain(trust, &delegated);
    if (!delegated) return SecTrustGetCertificateAtIndex(trust, index);
    if (!chain) return NULL;
    SecCertificateRef certificate = NULL;
    if (index < CFArrayGetCount(chain)) {
        /* SecTrustRef is bridged to Objective-C. The association owns the borrowed objects
         * until the trust is released or the chain changes. Every lookup still asks the broker. */
        os_unfair_lock_lock(&borrowed_chain_lock);
        CFArrayRef retained = (CFArrayRef)objc_getAssociatedObject((id)trust, &borrowed_chain_key);
        if (!retained || !CFEqual(retained, chain)) {
            objc_setAssociatedObject((id)trust, &borrowed_chain_key, (id)chain,
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            retained = chain;
        }
        certificate = (SecCertificateRef)CFArrayGetValueAtIndex(retained, index);
        os_unfair_lock_unlock(&borrowed_chain_lock);
    }
    CFRelease(chain);
    return certificate;
}

struct trust_interposition { const void *replacement; const void *original; };

__attribute__((used, section("__DATA,__interpose")))
static const struct trust_interposition trust_interpositions[] = {
    {(const void *)bridge_evaluate, (const void *)SecTrustEvaluateWithError},
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    {(const void *)bridge_legacy_evaluate, (const void *)SecTrustEvaluate},
#pragma clang diagnostic pop
    {(const void *)bridge_result, (const void *)SecTrustGetTrustResult},
    {(const void *)bridge_copy_result, (const void *)SecTrustCopyResult},
    {(const void *)bridge_certificate_count, (const void *)SecTrustGetCertificateCount},
    {(const void *)bridge_certificate_at_index, (const void *)SecTrustGetCertificateAtIndex},
};

/* The chain copy API is weak-linked when building for macOS 11. */
API_AVAILABLE(macos(12.0))
__attribute__((used, section("__DATA,__interpose")))
static const struct trust_interposition chain_interposition = {
    (const void *)bridge_copy_chain, (const void *)SecTrustCopyCertificateChain,
};
