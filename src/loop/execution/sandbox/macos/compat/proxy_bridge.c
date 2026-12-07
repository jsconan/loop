/* Present the attempt's Unix HTTP proxy to clients that expect a TCP proxy. The synthetic
 * address is never opened as TCP. Seatbelt remains the only network authority. */
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "proxy_bridge.h"

static const char proxy_url[] = "http://127.0.0.1:1";
static const char *proxy_names[] = {
    "http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
};
static char inherited_proxies[sizeof(proxy_names) / sizeof(*proxy_names)][160];
static bool http_proxy_active;

bool loop_has_http_proxy(void) {
    return http_proxy_active;
}

bool loop_asset_path(char *path, size_t capacity, const char *relative) {
    Dl_info image;
    if (!dladdr((const void *)loop_asset_path, &image) || image.dli_fname[0] != '/') {
        errno = ENOENT;
        return false;
    }
    size_t directory_length = (size_t)(strrchr(image.dli_fname, '/') - image.dli_fname) + 1;
    size_t name_size = strlen(relative) + 1;
    if (directory_length + name_size > capacity) {
        errno = ENAMETOOLONG;
        return false;
    }
    memcpy(path, image.dli_fname, directory_length);
    memcpy(path + directory_length, relative, name_size);
    return true;
}

bool loop_broker_address(struct sockaddr_un *endpoint) {
    *endpoint = (struct sockaddr_un){ .sun_family = AF_UNIX };
    if (!loop_asset_path(endpoint->sun_path, sizeof(endpoint->sun_path), "broker.sock")) return false;
    endpoint->sun_len = SUN_LEN(endpoint);
    return true;
}

__attribute__((constructor))
static void select_http_proxy(void) {
    struct sockaddr_un endpoint;
    if (!loop_broker_address(&endpoint)) return;
    char socks[128];
    int size = snprintf(socks, sizeof(socks), "socks5h://localhost%s", endpoint.sun_path);
    if (size < 0 || (size_t)size >= sizeof(socks)) return;
    for (size_t i = 0; i < sizeof(proxy_names) / sizeof(*proxy_names); ++i) {
        const char *name = proxy_names[i];
        const char *value = getenv(name);
        if (value && strcmp(value, socks) == 0) {
            snprintf(inherited_proxies[i], sizeof(inherited_proxies[i]), "%s=%s", name, socks);
            if (setenv(name, proxy_url, 1) == 0) http_proxy_active = true;
        }
    }
}

#define ENVIRONMENT_SLOTS 1024

static char *const *legacy_environment(char *const input[], char *copy[ENVIRONMENT_SLOTS]) {
    /* A child that can load this library selects HTTP again. Protected system executables
     * instead receive the original Unix SOCKS URL. An explicit caller override is preserved. */
    if (!input) return NULL;
    for (size_t index = 0; index < ENVIRONMENT_SLOTS; ++index) {
        char *entry = input[index];
        copy[index] = entry;
        if (!entry) return copy;
        for (size_t i = 0; i < sizeof(proxy_names) / sizeof(*proxy_names); ++i) {
            size_t length = strlen(proxy_names[i]);
            if (inherited_proxies[i][0] && strncmp(entry, proxy_names[i], length) == 0 &&
                entry[length] == '=' && strcmp(entry + length + 1, proxy_url) == 0) {
                copy[index] = inherited_proxies[i];
                break;
            }
        }
    }
    return input;
}

static int proxy_execve(const char *path, char *const arguments[], char *const environment[]) {
    char *copy[ENVIRONMENT_SLOTS];
    return execve(path, arguments, legacy_environment(environment, copy));
}

static int proxy_spawn(pid_t *pid, const char *path, const posix_spawn_file_actions_t *actions,
                       const posix_spawnattr_t *attributes, char *const arguments[],
                       char *const environment[]) {
    char *copy[ENVIRONMENT_SLOTS];
    return posix_spawn(pid, path, actions, attributes, arguments,
                       legacy_environment(environment, copy));
}

static int proxy_spawnp(pid_t *pid, const char *file, const posix_spawn_file_actions_t *actions,
                        const posix_spawnattr_t *attributes, char *const arguments[],
                        char *const environment[]) {
    char *copy[ENVIRONMENT_SLOTS];
    return posix_spawnp(pid, file, actions, attributes, arguments,
                        legacy_environment(environment, copy));
}

static int proxy_connect(int descriptor, const struct sockaddr *address, socklen_t length) {
    if (!http_proxy_active || !address || length != sizeof(struct sockaddr_in) ||
        address->sa_family != AF_INET) {
        return connect(descriptor, address, length);
    }
    const struct sockaddr_in *internet = (const struct sockaddr_in *)address;
    if (internet->sin_addr.s_addr != htonl(INADDR_LOOPBACK) || internet->sin_port != htons(1)) {
        return connect(descriptor, address, length);
    }

    struct sockaddr_storage original = {0};
    socklen_t original_length = sizeof(original);
    int type = 0;
    socklen_t option_length = sizeof(type);
    if (getsockname(descriptor, (struct sockaddr *)&original, &original_length) < 0 ||
        getsockopt(descriptor, SOL_SOCKET, SO_TYPE, &type, &option_length) < 0) {
        return -1;
    }
    if (original.ss_family != AF_INET || type != SOCK_STREAM) {
        errno = EPROTOTYPE;
        return -1;
    }

    struct sockaddr_un endpoint;
    if (!loop_broker_address(&endpoint)) {
        return -1;
    }

    int status_flags = fcntl(descriptor, F_GETFL);
    int descriptor_flags = fcntl(descriptor, F_GETFD);
    int no_sigpipe = 0;
    if (status_flags < 0 || descriptor_flags < 0 ||
        getsockopt(descriptor, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, &option_length) < 0) {
        return -1;
    }
    int local = socket(AF_UNIX, SOCK_STREAM, 0);
    if (local < 0) {
        return -1;
    }
    int result = -1;
    if (fcntl(local, F_SETFD, FD_CLOEXEC) == 0 &&
        fcntl(local, F_SETFL, status_flags & O_NONBLOCK) == 0 &&
        setsockopt(local, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe)) == 0) {
        result = connect(local, (struct sockaddr *)&endpoint, endpoint.sun_len);
        if (result == 0 || errno == EINPROGRESS) {
            int connected_status = errno;
            if (dup2(local, descriptor) < 0 || fcntl(descriptor, F_SETFD, descriptor_flags) < 0) {
                result = -1;
            } else {
                errno = connected_status;
            }
        }
    }
    int status = errno;
    close(local);
    errno = status;
    return result;
}

__attribute__((used, section("__DATA,__interpose")))
static const struct { const void *replacement; const void *original; } interposition[] = {
    {(const void *)proxy_connect, (const void *)connect},
    {(const void *)proxy_execve, (const void *)execve},
    {(const void *)proxy_spawn, (const void *)posix_spawn},
    {(const void *)proxy_spawnp, (const void *)posix_spawnp},
};
