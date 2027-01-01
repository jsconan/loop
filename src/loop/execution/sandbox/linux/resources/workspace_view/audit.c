/* Project kernel multicast onto the path denials of one authenticated receiver. */
#define _GNU_SOURCE
#include "audit.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/if_alg.h>
#include <linux/netlink.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define MAX_DENIALS 4
#define MAX_DENIAL_LENGTH 500
#define DENIAL_GRACE_MS 100

static uint64_t milliseconds(clockid_t clock)
{
    struct timespec value;
    if (clock_gettime(clock, &value) || value.tv_sec < 0)
        return 0;
    return (uint64_t)value.tv_sec * 1000 + (uint64_t)value.tv_nsec / 1000000;
}

static int group_hash(const char *group, char *hash)
{
    const struct sockaddr_alg algorithm = {
        .salg_family = AF_ALG, .salg_type = "hash", .salg_name = "sha256",
    };
    int transform = socket(AF_ALG, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (transform < 0)
        return -1;
    int operation = bind(transform, (const struct sockaddr *)&algorithm, sizeof algorithm)
        ? -1 : accept4(transform, NULL, NULL, SOCK_CLOEXEC);
    close(transform);
    if (operation < 0)
        return -1;
    unsigned char digest[32];
    size_t length = strlen(group);
    bool complete = send(operation, group, length, 0) == (ssize_t)length &&
                    read(operation, digest, sizeof digest) == sizeof digest;
    close(operation);
    if (!complete)
        return -1;
    for (size_t i = 0; i < 24; ++i)
        snprintf(hash + 2 * i, 3, "%02x", (unsigned int)digest[i]);
    return 0;
}

int open_denial_audit(struct audit_scope *scope)
{
    const char prefix[] = "0::/loopgen_";
    char membership[512];
    int descriptor = open("/proc/self/cgroup", O_RDONLY | O_CLOEXEC);
    if (descriptor < 0)
        return -1;
    ssize_t length = read(descriptor, membership, sizeof membership - 1);
    close(descriptor);
    if (length <= (ssize_t)sizeof prefix || (size_t)length == sizeof membership - 1 ||
        memcmp(membership, prefix, sizeof prefix - 1) || membership[length - 1] != '\n')
        return -1;
    membership[length - 1] = '\0';
    const char *generation = membership + sizeof prefix - 1;
    size_t size = strspn(generation, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_");
    char *group = strrchr(membership, '/');
    const char suffix[] = ".service";
    if (!size || size > 128 || strncmp(generation + size, ".slice/loopgen_", 15) ||
        group != generation + size + 6 || strlen(group) <= 10 + size + sizeof suffix - 1 ||
        strncmp(group + 9, generation, size) || group[9 + size] != '@' || strchr(group, '\n') ||
        strcmp(group + strlen(group) - (sizeof suffix - 1), suffix) ||
        group_hash(group + 1, scope->group_hash))
        return -1;
    snprintf(scope->namespace_name, sizeof scope->namespace_name, "root//%.*s", (int)size, generation);
    scope->started_ms = milliseconds(CLOCK_REALTIME);
    if (!scope->started_ms)
        return -1;
    descriptor = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC | SOCK_NONBLOCK, NETLINK_AUDIT);
    if (descriptor < 0)
        return -1;
    const struct sockaddr_nl address = {
        .nl_family = AF_NETLINK, .nl_groups = 1U << (AUDIT_NLGRP_READLOG - 1),
    };
    const int enabled = 1;
    /* Keep this attempt subscribed after the kernel drops a packet from its local queue. */
    if (setsockopt(descriptor, SOL_SOCKET, SO_PASSCRED, &enabled, sizeof enabled) ||
        setsockopt(descriptor, SOL_NETLINK, NETLINK_NO_ENOBUFS, &enabled, sizeof enabled) ||
        bind(descriptor, (const struct sockaddr *)&address, sizeof address)) {
        close(descriptor);
        return -1;
    }
    return descriptor;
}

static bool current_record(const char *message, const struct audit_scope *scope)
{
    if (strncmp(message, "audit(", 6))
        return false;
    char *end;
    const unsigned long long seconds = strtoull(message + 6, &end, 10);
    if (*end++ != '.' || strspn(end, "0123456789") != 3 || end[3] != ':' ||
        seconds >= UINT64_MAX / 1000)
        return false;
    return seconds * 1000 + strtoul(end, NULL, 10) >= scope->started_ms;
}

static void project_denial(char *message, const struct audit_scope *scope, char *record)
{
    if (!current_record(message, scope))
        return;
    char *cursor = strchr(message, ' ');
    const char *kind = NULL, *authority = NULL, *profile = NULL, *operation = NULL, *path = NULL;
    if (cursor)
        ++cursor;
    while (cursor && *cursor) {
        char *key = cursor;
        char *equals = key + strspn(key, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_");
        if (equals == key || *equals != '=')
            return;
        *equals = '\0';
        char *value = equals + 1;
        if (*value == '"') {
            char *end = strchr(++value, '"');
            if (!end || (end[1] && end[1] != ' '))
                return;
            *end = '\0';
            cursor = end[1] ? end + 2 : NULL;
        } else {
            cursor = strchr(value, ' ');
            if (cursor)
                *cursor++ = '\0';
        }
        const char **field = !strcmp(key, "apparmor") ? &kind :
                             !strcmp(key, "namespace") ? &authority :
                             !strcmp(key, "profile") ? &profile :
                             !strcmp(key, "operation") ? &operation :
                             !strcmp(key, "name") ? &path : NULL;
        if (field) {
            if (*field)
                return;
            *field = value;
        }
    }
    if (!kind || strcmp(kind, "DENIED") || !authority || strcmp(authority, scope->namespace_name) ||
        !profile || strlen(profile) != 121 || strncmp(profile, "payload_", 8) ||
        strspn(profile + 8, "0123456789abcdef") != 64 || profile[72] != '_' ||
        strcmp(profile + 73, scope->group_hash) || !operation || !*operation ||
        strlen(operation) > 64 || operation[strspn(operation,
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")] ||
        !path || *path != '/')
        return;
    size_t length = strlen(path);
    for (size_t i = 0; i < length; ++i)
        if ((unsigned char)path[i] < 32 || (unsigned char)path[i] > 126)
            return;
    if (!strcmp(operation, "mkdir"))
        while (length > 1 && path[length - 1] == '/')
            --length;
    if (9 + strlen(operation) + 1 + length <= MAX_DENIAL_LENGTH)
        snprintf(record, MAX_DENIAL_LENGTH + 1, "apparmor-%s %.*s", operation, (int)length, path);
}

static void receive_denial(int source, const struct audit_scope *scope, char *record)
{
    struct sockaddr_nl sender = {0};
    union {
        struct nlmsghdr header;
        char bytes[8192];
    } packet;
    union {
        struct cmsghdr header;
        char bytes[CMSG_SPACE(sizeof(struct ucred))];
    } controls;
    struct iovec block = {.iov_base = packet.bytes, .iov_len = sizeof packet.bytes - 1};
    struct msghdr message = {
        .msg_name = &sender, .msg_namelen = sizeof sender, .msg_iov = &block, .msg_iovlen = 1,
        .msg_control = controls.bytes, .msg_controllen = sizeof controls,
    };
    ssize_t size = syscall(SYS_recvmsg, source, &message, 0);
    if (size <= (ssize_t)NLMSG_HDRLEN || message.msg_flags & (MSG_TRUNC | MSG_CTRUNC) ||
        message.msg_namelen != sizeof sender || sender.nl_family != AF_NETLINK || sender.nl_pid ||
        packet.header.nlmsg_type != AUDIT_AVC || packet.header.nlmsg_len != (size_t)size)
        return;
    struct cmsghdr *credentials = CMSG_FIRSTHDR(&message);
    struct ucred identity;
    if (!credentials || credentials->cmsg_level != SOL_SOCKET || credentials->cmsg_type != SCM_CREDENTIALS ||
        credentials->cmsg_len != CMSG_LEN(sizeof identity))
        return;
    memcpy(&identity, CMSG_DATA(credentials), sizeof identity);
    if (identity.pid || identity.uid || identity.gid)
        return;
    packet.bytes[size] = '\0';
    project_denial(packet.bytes + NLMSG_HDRLEN, scope, record);
}

_Noreturn void serve_denial_audit(int source, int channel, const struct audit_scope *scope)
{
    char records[MAX_DENIALS][MAX_DENIAL_LENGTH + 1] = {0};
    unsigned int count = 0;
    uint64_t deadline = 0;
    struct pollfd sinks[] = {{.fd = source, .events = POLLIN}, {.fd = channel, .events = POLLIN}};
    for (;;) {
        uint64_t now = deadline ? milliseconds(CLOCK_MONOTONIC) : 0;
        if (deadline && (!now || now >= deadline))
            break;
        struct timespec remaining = {.tv_nsec = deadline ? (long)(deadline - now) * 1000000 : 0};
        int ready = (int)syscall(SYS_ppoll, sinks, 2, deadline ? &remaining : NULL, NULL, 0);
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready <= 0 || sinks[0].revents & (POLLERR | POLLHUP | POLLNVAL))
            break;
        if (sinks[0].revents & POLLIN) {
            char record[MAX_DENIAL_LENGTH + 1] = {0};
            receive_denial(source, scope, record);
            bool duplicate = !*record;
            for (unsigned int i = 0; i < MAX_DENIALS; ++i)
                duplicate = duplicate || !strcmp(records[i], record);
            if (!duplicate)
                memcpy(records[count++ % MAX_DENIALS], record, sizeof record);
        }
        if (sinks[1].revents) {
            char command;
            if (syscall(SYS_read, channel, &command, 1) != 1 || command != 'F' || deadline)
                _exit(0);
            deadline = milliseconds(CLOCK_MONOTONIC) + DENIAL_GRACE_MS;
        }
    }
    if (deadline) {
        for (unsigned int i = count > MAX_DENIALS ? count - MAX_DENIALS : 0; i < count; ++i) {
            const char *record = records[i % MAX_DENIALS];
            if (syscall(SYS_write, channel, record, strlen(record)) < 0)
                break;
        }
    }
    _exit(0);
}
