/* Retry a refused unlink or rmdir through the attempt's bounded cleanup service.
 * The native profile still mediates writes, links, and renames. */
#include <errno.h>
#include <fcntl.h>
#include <libkern/OSByteOrder.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "proxy_bridge.h"

#define TOKEN_BYTES 32
#define CLAIM_BYTES 24
#define REQUEST_HEADER_BYTES (TOKEN_BYTES + 1 + CLAIM_BYTES)
#define CLEANUP_BUDGET_NS UINT64_C(150000000)

/* Preserve the caller's immediate parent identity as well as the original path spelling. */
static bool bind_removal_parent(int directory_fd, const char *path, bool directory,
                                char *absolute, size_t capacity, struct stat *identity) {
    char relative[PATH_MAX];
    size_t length = strlcpy(relative, path, sizeof(relative));
    if (length >= sizeof(relative)) return false;
    if (directory) {
        while (length > 1 && relative[length - 1] == '/') relative[--length] = '\0';
    }
    const char *leaf = strrchr(relative, '/');
    leaf = leaf ? leaf + 1 : relative;
    if (!*leaf || strcmp(leaf, ".") == 0 || strcmp(leaf, "..") == 0) return false;

    int flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    int base = AT_FDCWD;
    bool copied;
    if (relative[0] == '/') {
        copied = strlcpy(absolute, relative, capacity) < capacity;
    } else {
        base = directory_fd == AT_FDCWD ? open(".", flags) :
            fcntl(directory_fd, F_DUPFD_CLOEXEC, 0);
        if (base < 0) return false;
        char spelling[PATH_MAX];
        copied = false;
        if (fcntl(base, F_GETPATH, spelling) == 0 && spelling[0] == '/') {
            size_t prefix = strlcpy(absolute, spelling, capacity);
            if (prefix + 1 < capacity) {
                if (absolute[prefix - 1] != '/') absolute[prefix++] = '/';
                copied = strlcpy(absolute + prefix, relative, capacity - prefix) < capacity - prefix;
            }
        }
    }

    bool bound = false;
    if (copied) {
        const char *parent = ".";
        if (leaf != relative) {
            if (leaf == relative + 1) {
                parent = "/";
            } else {
                relative[leaf - relative - 1] = '\0';
                parent = relative;
            }
        }
        int descriptor = openat(base, parent, flags);
        if (descriptor >= 0) {
            bound = fstat(descriptor, identity) == 0;
            close(descriptor);
        }
    }
    if (base != AT_FDCWD) close(base);
    return bound;
}

static int retry_removal(int directory_fd, const char *path, bool directory, int original_error) {
    char request[REQUEST_HEADER_BYTES + 1024] = {0};
    if ((original_error != EPERM && original_error != EACCES) || !path || !*path) {
        return -1;
    }
    const char *enabled = getenv("LOOP_NATIVE_OUTPUT_CLEANUP");
    if (!enabled || strcmp(enabled, "1") != 0) return -1;

    char token_path[PATH_MAX];
    if (!loop_asset_path(token_path, sizeof(token_path), "cleanup.token")) goto fail;
    int token = open(token_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (token < 0) goto fail;
    ssize_t token_size = read(token, request, TOKEN_BYTES);
    close(token);
    if (token_size != TOKEN_BYTES) goto fail;
    request[TOKEN_BYTES] = directory ? 'd' : 'f';
    struct sockaddr_un endpoint = { .sun_family = AF_UNIX };
    if (!loop_asset_path(endpoint.sun_path, sizeof(endpoint.sun_path), "cleanup.sock")) goto fail;
    endpoint.sun_len = SUN_LEN(&endpoint);
    struct stat identity;
    if (!bind_removal_parent(directory_fd, path, directory, request + REQUEST_HEADER_BYTES,
                             sizeof(request) - REQUEST_HEADER_BYTES, &identity)) goto fail;

    int connection = socket(AF_UNIX, SOCK_STREAM, 0);
    if (connection < 0) goto fail;
    int no_signal = 1;
    struct timeval timeout = { .tv_usec = 250000 };
    unsigned char response[2] = {0, 0};
    bool connected = (
        fcntl(connection, F_SETFD, FD_CLOEXEC) == 0 &&
        setsockopt(connection, SOL_SOCKET, SO_NOSIGPIPE, &no_signal, sizeof(no_signal)) == 0 &&
        setsockopt(connection, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0 &&
        setsockopt(connection, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0 &&
        connect(connection, (struct sockaddr *)&endpoint, endpoint.sun_len) == 0
    );
    uint64_t claim[] = {
        OSSwapHostToBigInt64((uint64_t)identity.st_dev),
        OSSwapHostToBigInt64((uint64_t)identity.st_ino),
        OSSwapHostToBigInt64(clock_gettime_nsec_np(CLOCK_MONOTONIC) + CLEANUP_BUDGET_NS),
    };
    memcpy(request + TOKEN_BYTES + 1, claim, sizeof(claim));
    bool submitted = connected && send(connection, request, sizeof(request), 0) == sizeof(request);
    bool answered = submitted &&
        recv(connection, response, sizeof(response), MSG_WAITALL) == sizeof(response);
    close(connection);
    if (answered) {
        int error = ((int)response[0] << 8) | response[1];
        if (error == 0) return 0;
        if (error == EACCES || error == EINVAL) goto fail;
        errno = error;
        return -1;
    }
    if (submitted) {
        /* An acknowledged syscall result and a lost acknowledgment have different effects. */
        errno = EIO;
        return -1;
    }

fail:
    errno = original_error;
    return -1;
}

static int cleanup_unlink(const char *path) {
    if (unlink(path) == 0) return 0;
    return retry_removal(AT_FDCWD, path, false, errno);
}

static int cleanup_rmdir(const char *path) {
    if (rmdir(path) == 0) return 0;
    return retry_removal(AT_FDCWD, path, true, errno);
}

static int cleanup_unlinkat(int directory_fd, const char *path, int flags) {
    if (unlinkat(directory_fd, path, flags) == 0) return 0;
    if (flags != 0 && flags != AT_REMOVEDIR) return -1;
    return retry_removal(directory_fd, path, flags == AT_REMOVEDIR, errno);
}

__attribute__((used, section("__DATA,__interpose")))
static const struct { const void *replacement; const void *original; } interposition[] = {
    {(const void *)cleanup_unlink, (const void *)unlink},
    {(const void *)cleanup_rmdir, (const void *)rmdir},
    {(const void *)cleanup_unlinkat, (const void *)unlinkat},
};
