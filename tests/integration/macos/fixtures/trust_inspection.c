/* Check the public trust APIs on one caller-owned trust under the native sandbox. */
#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>
#include <assert.h>
#include <stdio.h>

static SecCertificateRef read_certificate(const char *path) {
    FILE *file = fopen(path, "rb");
    assert(file);
    UInt8 buffer[8192];
    size_t size = fread(buffer, 1, sizeof(buffer), file);
    assert(size > 0 && feof(file));
    fclose(file);
    CFDataRef data = CFDataCreate(NULL, buffer, (CFIndex)size);
    SecCertificateRef certificate = SecCertificateCreateWithData(NULL, data);
    CFRelease(data);
    assert(certificate);
    return certificate;
}

static void check_legacy_chain(SecTrustRef trust, CFArrayRef certificates) {
    CFIndex count = CFArrayGetCount(certificates);
    assert(SecTrustGetCertificateCount(trust) == count);
    for (CFIndex index = 0; index < count; ++index) {
        SecCertificateRef certificate = SecTrustGetCertificateAtIndex(trust, index);
        assert(certificate && CFEqual(certificate, CFArrayGetValueAtIndex(certificates, index)));
    }
    assert(!SecTrustGetCertificateAtIndex(trust, -1));
    assert(!SecTrustGetCertificateAtIndex(trust, count));
}

static void check_evaluation(SecTrustRef trust, bool expected, CFArrayRef certificates) {
    CFErrorRef error = NULL;
    assert(SecTrustEvaluateWithError(trust, &error) == expected);
    assert((error == NULL) == expected);
    if (error) CFRelease(error);

    SecTrustResultType disposition = kSecTrustResultInvalid;
    assert(SecTrustGetTrustResult(trust, &disposition) == errSecSuccess);
    assert(disposition != kSecTrustResultInvalid);
    assert((disposition == kSecTrustResultProceed ||
            disposition == kSecTrustResultUnspecified) == expected);

    CFDictionaryRef result = SecTrustCopyResult(trust);
    assert(result);
    CFNumberRef value = CFDictionaryGetValue(result, kSecTrustResultValue);
    int number = 0;
    assert(value && CFNumberGetValue(value, kCFNumberIntType, &number));
    assert(number == (int)disposition);
    CFTypeRef date = CFDictionaryGetValue(result, kSecTrustEvaluationDate);
    assert(date && CFGetTypeID(date) == CFDateGetTypeID());
    assert(!CFDictionaryContainsKey(result, CFSTR("TrustResultDetails")));
    CFRelease(result);

#if defined(__MAC_12_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_12_0
    if (__builtin_available(macOS 12.0, *)) {
        CFArrayRef chain = SecTrustCopyCertificateChain(trust);
        assert(chain && CFEqual(chain, certificates));
        CFRelease(chain);
    }
#endif
    check_legacy_chain(trust, certificates);
}

int main(int argc, char **argv) {
    assert(argc == 4);
    const void *certificates[] = {
        read_certificate(argv[1]), read_certificate(argv[2]), read_certificate(argv[3]),
    };
    CFArrayRef presented = CFArrayCreate(NULL, certificates, 2, &kCFTypeArrayCallBacks);
    CFArrayRef expected = CFArrayCreate(NULL, certificates, 3, &kCFTypeArrayCallBacks);
    CFArrayRef anchors = CFArrayCreate(NULL, certificates + 2, 1, &kCFTypeArrayCallBacks);
    SecPolicyRef valid = SecPolicyCreateSSL(true, CFSTR("packages.example"));
    SecPolicyRef wrong = SecPolicyCreateSSL(true, CFSTR("other.example"));
    SecPolicyRef unapproved = SecPolicyCreateSSL(true, CFSTR("unapproved.example"));
    SecTrustRef trust = NULL;
    assert(SecTrustCreateWithCertificates(presented, valid, &trust) == errSecSuccess);
    assert(SecTrustSetAnchorCertificates(trust, anchors) == errSecSuccess);
    assert(SecTrustSetAnchorCertificatesOnly(trust, true) == errSecSuccess);

    CFAbsoluteTime verify_time = SecTrustGetVerifyTime(trust);
    SecTrustResultType legacy_result = kSecTrustResultInvalid;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    assert(SecTrustEvaluate(trust, &legacy_result) == errSecSuccess);
#pragma clang diagnostic pop
    assert(legacy_result == kSecTrustResultProceed || legacy_result == kSecTrustResultUnspecified);
    assert(SecTrustGetCertificateAtIndex(trust, 0) == certificates[0]);
    check_legacy_chain(trust, expected);
    SecCertificateRef borrowed = SecTrustGetCertificateAtIndex(trust, 1);
    assert(borrowed);
    assert(SecTrustGetCertificateAtIndex(trust, 2));
    assert(SecTrustGetCertificateAtIndex(trust, 1) == borrowed);
    CFRetain(borrowed);

    CFArrayRef closer_anchor = CFArrayCreate(NULL, certificates + 1, 1, &kCFTypeArrayCallBacks);
    assert(SecTrustSetAnchorCertificates(trust, closer_anchor) == errSecSuccess);
    check_legacy_chain(trust, presented);
    assert(CFEqual(borrowed, certificates[1]));
    CFRelease(closer_anchor);
    assert(SecTrustSetAnchorCertificates(trust, anchors) == errSecSuccess);

    CFDateRef early = CFDateCreate(NULL, 0);
    CFDateRef original = CFDateCreate(NULL, verify_time);
    assert(SecTrustSetVerifyDate(trust, early) == errSecSuccess);
    assert(!SecTrustEvaluateWithError(trust, NULL));
    assert(SecTrustSetVerifyDate(trust, original) == errSecSuccess);
    CFRelease(early);
    CFRelease(original);
    check_evaluation(trust, true, expected);
    assert(SecTrustSetPolicies(trust, wrong) == errSecSuccess);
    check_evaluation(trust, false, expected);
    assert(SecTrustSetPolicies(trust, unapproved) == errSecSuccess);
    assert(!SecTrustEvaluateWithError(trust, NULL));
    assert(!SecTrustCopyResult(trust));
#if defined(__MAC_12_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_12_0
    if (__builtin_available(macOS 12.0, *)) assert(!SecTrustCopyCertificateChain(trust));
#endif
    assert(SecTrustGetCertificateCount(trust) == 1);
    assert(SecTrustGetCertificateAtIndex(trust, 0) == certificates[0]);
    assert(!SecTrustGetCertificateAtIndex(trust, 1));

    CFRelease(trust);
    assert(CFEqual(borrowed, certificates[1]));
    CFRelease(borrowed);
    CFRelease(unapproved);
    CFRelease(wrong);
    CFRelease(valid);
    CFRelease(anchors);
    CFRelease(expected);
    CFRelease(presented);
    for (size_t index = 0; index < 3; ++index) CFRelease(certificates[index]);
    puts("trust-inspection-ok");
    return 0;
}
