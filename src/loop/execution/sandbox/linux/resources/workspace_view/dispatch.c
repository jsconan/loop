/* Register backing files on one authenticated FUSE connection. */
#define _GNU_SOURCE
#include "audit.h"

#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/audit.h>
#include <linux/capability.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <unistd.h>

struct backing_map {
    int32_t fd;
    uint32_t flags;
    uint64_t padding;
};

/* Stable Linux FUSE uAPI, also usable with old build-host kernel headers. */
#define BACKING_OPEN _IOW(229, 1, struct backing_map)
#define BACKING_CLOSE _IOW(229, 2, int32_t)

#define LOAD(field) BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, field))
#define EQUAL(value, yes, no) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (value), (yes), (no))
#define RESULT(value) BPF_STMT(BPF_RET | BPF_K, (value))
#define REFUSE RESULT(SECCOMP_RET_ERRNO | EPERM)
#define ALLOW RESULT(SECCOMP_RET_ALLOW)
#define MAILBOX(syscall_number, descriptor) \
    EQUAL((syscall_number), 0, 4), LOAD(args[0]), EQUAL((descriptor), 0, 1), ALLOW, REFUSE

#if defined(__aarch64__)
#define NATIVE_ARCH AUDIT_ARCH_AARCH64
#elif defined(__x86_64__)
#define NATIVE_ARCH AUDIT_ARCH_X86_64
#else
#error Unsupported FUSE registrar architecture
#endif
#define START_FILTER LOAD(arch), EQUAL(NATIVE_ARCH, 1, 0), RESULT(SECCOMP_RET_KILL_PROCESS), LOAD(nr)

static int restrict_process(int mailbox, uint32_t device)
{
    struct sock_filter rules[] = {
        START_FILTER,
        MAILBOX(SYS_recvmsg, mailbox), MAILBOX(SYS_write, mailbox),
        EQUAL(SYS_fstat, 0, 1), ALLOW,
        EQUAL(SYS_close, 0, 1), ALLOW,
        EQUAL(SYS_ioctl, 0, 7), LOAD(args[0]), EQUAL(device, 0, 4),
        LOAD(args[1]), EQUAL(BACKING_OPEN, 1, 0), EQUAL(BACKING_CLOSE, 0, 1), ALLOW, REFUSE,
        EQUAL(SYS_exit_group, 0, 1), ALLOW, REFUSE,
    };
    const struct sock_fprog program = {.len = sizeof rules / sizeof *rules, .filter = rules};
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &program);
}

static int assume_identity(uid_t uid, gid_t gid)
{
    const struct __user_cap_header_struct version = {.version = _LINUX_CAPABILITY_VERSION_3};
    const struct __user_cap_data_struct permissions[2] = {{
        .permitted = (1U << CAP_SYS_ADMIN), .effective = (1U << CAP_SYS_ADMIN),
    }, {0}};
    return prctl(PR_SET_KEEPCAPS, 1, 0, 0, 0) || setgroups(0, NULL) ||
           setresgid(gid, gid, gid) || setresuid(uid, uid, uid) ||
           syscall(SYS_capset, &version, permissions) ||
           prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) || prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
}

static int restrict_audit(int source, int channel)
{
    struct sock_filter rules[] = {
        START_FILTER,
        MAILBOX(SYS_recvmsg, source), MAILBOX(SYS_read, channel), MAILBOX(SYS_write, channel),
        EQUAL(SYS_ppoll, 0, 1), ALLOW,
        EQUAL(SYS_clock_gettime, 0, 1), ALLOW,
        EQUAL(SYS_exit_group, 0, 1), ALLOW, REFUSE,
    };
    const struct sock_fprog program = {.len = sizeof rules / sizeof *rules, .filter = rules};
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &program);
}

static int drop_audit_privileges(void)
{
    const int capabilities[] = {CAP_SETGID, CAP_SETUID, CAP_SETPCAP, CAP_SYS_ADMIN};
    const struct __user_cap_header_struct version = {.version = _LINUX_CAPABILITY_VERSION_3};
    const struct __user_cap_data_struct permissions[2] = {{0}, {0}};
    /* Retain root ownership of the process so its raw descriptor is never exposed to the UID. */
    if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) || setgroups(0, NULL))
        return -1;
    for (size_t i = 0; i < sizeof capabilities / sizeof *capabilities; ++i)
        if (prctl(PR_CAPBSET_DROP, capabilities[i], 0, 0, 0))
            return -1;
    return (int)syscall(SYS_capset, &version, permissions);
}

static int revoke_audit_read(void)
{
    struct __user_cap_header_struct version = {.version = _LINUX_CAPABILITY_VERSION_3};
    struct __user_cap_data_struct permissions[2];
    if (prctl(PR_CAPBSET_DROP, CAP_AUDIT_READ, 0, 0, 0) ||
        syscall(SYS_capget, &version, permissions))
        return -1;
    struct __user_cap_data_struct *word = &permissions[CAP_AUDIT_READ / 32];
    const uint32_t mask = ~(1U << (CAP_AUDIT_READ % 32));
    word->effective &= mask;
    word->permitted &= mask;
    word->inheritable &= mask;
    return (int)syscall(SYS_capset, &version, permissions);
}

static int start_denial_audit(int source, const struct audit_scope *scope)
{
    if (source < 0)
        return -1;
    int channels[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, channels)) {
        close(source);
        return -1;
    }
    const pid_t parent = getpid();
    const pid_t worker = fork();
    if (!worker) {
        if (dup3(source, 0, O_CLOEXEC) < 0 || dup3(channels[1], 1, O_CLOEXEC) < 0 ||
            syscall(SYS_close_range, 2, ~0U, 0) || drop_audit_privileges() ||
            prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) ||
            prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0) || getppid() != parent || restrict_audit(0, 1))
            _exit(70);
        serve_denial_audit(0, 1, scope);
    }
    close(source);
    close(channels[1]);
    if (worker < 0 || fcntl(channels[0], F_SETFD, 0)) {
        close(channels[0]);
        return -1;
    }
    return channels[0];
}

static int accept_request(int mailbox, char buffer[5], int *descriptor)
{
    union {
        struct cmsghdr header;
        char bytes[CMSG_SPACE(sizeof(int))];
    } controls = {0};
    struct iovec data = {.iov_base = buffer, .iov_len = 5};
    struct msghdr message = {.msg_iov = &data, .msg_iovlen = 1,
                             .msg_control = controls.bytes, .msg_controllen = sizeof controls};
    const ssize_t count = syscall(SYS_recvmsg, mailbox, &message, MSG_CMSG_CLOEXEC);
    *descriptor = -1;
    if (count == 0)
        return 0;
    if (count != 5 || (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)))
        return -1;
    struct cmsghdr *header = CMSG_FIRSTHDR(&message);
    if (header != NULL) {
        if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
            header->cmsg_len != CMSG_LEN(sizeof *descriptor) ||
            message.msg_controllen != CMSG_SPACE(sizeof *descriptor))
            return -1;
        memcpy(descriptor, CMSG_DATA(header), sizeof *descriptor);
    }
    return 1;
}

static int file_type(int fd, mode_t mode, unsigned int major_id, unsigned int minor_id)
{
    struct stat status;
    if (syscall(SYS_fstat, fd, &status) != 0 || (status.st_mode & S_IFMT) != mode)
        return 0;
    return mode != S_IFCHR || (major(status.st_rdev) == major_id && minor(status.st_rdev) == minor_id);
}

static void serve(int mailbox)
{
    const int device_descriptor = 1;
    if (restrict_process(mailbox, device_descriptor))
        _exit(70);
    char bind[5];
    int fuse_device;
    if (accept_request(mailbox, bind, &fuse_device) != 1 ||
        memcmp(bind, "D\0\0\0", sizeof bind) || fuse_device != device_descriptor ||
        !file_type(fuse_device, S_IFCHR, 10, 229))
        _exit(70);
    const int32_t ready = 0;
    if (syscall(SYS_write, mailbox, &ready, sizeof ready) != sizeof ready)
        _exit(70);
    while (1) {
        char request[5];
        int received;
        const int request_status = accept_request(mailbox, request, &received);
        if (request_status <= 0)
            _exit(request_status == 0 ? 0 : 70);
        int32_t argument;
        memcpy(&argument, request + 1, sizeof argument);
        int32_t reply = -EINVAL;
        if (request[0] == 'O' && argument == 0 && received >= 0 &&
                   file_type(received, S_IFREG, 0, 0)) {
            struct backing_map binding = {.fd = received};
            reply = (int32_t)syscall(SYS_ioctl, fuse_device, BACKING_OPEN, &binding);
            if (reply < 0)
                reply = -errno;
        } else if (request[0] == 'C' && argument > 0 && received < 0) {
            reply = (int32_t)syscall(SYS_ioctl, fuse_device, BACKING_CLOSE, &argument);
            if (reply < 0)
                reply = -errno;
        }
        if (received >= 0)
            syscall(SYS_close, received);
        if (syscall(SYS_write, mailbox, &reply, sizeof reply) != sizeof reply)
            _exit(70);
    }
}


int serve_workspace(int argc, char **argv);

static unsigned long parse_identity(const char *text)
{
    char *end;
    errno = 0;
    const unsigned long identity = strtoul(text, &end, 10);
    if (*text < '1' || *text > '9' || *end || errno || identity >= UINT32_MAX)
        return 0;
    return identity;
}

static int dispatch(const char *uid_text, const char *gid_text)
{
    const uid_t uid = (uid_t)parse_identity(uid_text);
    const gid_t gid = (gid_t)parse_identity(gid_text);
    if (getuid() != 0 || geteuid() != 0 || !uid || !gid)
        return 64;

    char receiver[4096];
    const ssize_t length = readlink("/proc/self/exe", receiver, sizeof receiver - 1);
    if (length <= 0 || (size_t)length == sizeof receiver - 1)
        return 70;
    receiver[length] = '\0';
    char *basename = strrchr(receiver, '/');
    if (!basename || strcmp(basename, "/workspace-view") ||
        (size_t)(basename - receiver) + sizeof "/loop-python" > sizeof receiver)
        return 64;
    memcpy(basename, "/loop-python", sizeof "/loop-python");

    struct audit_scope scope = {0};
    const int source = open_denial_audit(&scope);
    if (revoke_audit_read())
        return 70;
    const int audit = start_denial_audit(source, &scope);

    int mailboxes[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, mailboxes))
        return 70;
    const pid_t parent = getpid();
    const pid_t worker = fork();
    if (worker == -1)
        return 70;
    if (!worker) {
        close(mailboxes[0]);
        if (dup3(mailboxes[1], 0, O_CLOEXEC) < 0 || syscall(SYS_close_range, 1, ~0U, 0) ||
            assume_identity(uid, gid) || prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0) ||
            getppid() != parent)
            _exit(70);
        serve(0);
        _exit(70);
    }
    close(mailboxes[1]);
    if (fcntl(mailboxes[0], F_SETFD, 0))
        return 70;
    char uid_argument[32], gid_argument[32], descriptor[48], audit_descriptor[48];
    snprintf(uid_argument, sizeof uid_argument, "--reuid=%u", uid);
    snprintf(gid_argument, sizeof gid_argument, "--regid=%u", gid);
    snprintf(descriptor, sizeof descriptor, "LOOP_NATIVE_REGISTRATION_FD=%d", mailboxes[0]);
    char *const arguments[] = {
        "/usr/bin/setpriv", uid_argument, gid_argument, "--clear-groups", "--bounding-set=-all",
        "--inh-caps=-all", "--ambient-caps=-all", "--no-new-privs", receiver, "receiver", NULL,
    };
    snprintf(audit_descriptor, sizeof audit_descriptor, "LOOP_NATIVE_AUDIT_FD=%d", audit);
    char *const environment[] = {
        "PATH=/usr/bin:/bin", "LC_ALL=C", descriptor, audit < 0 ? NULL : audit_descriptor, NULL,
    };
    execve(arguments[0], arguments, environment);
    return 70;
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "dispatch"))
        return dispatch(argv[2], argv[3]);
    return serve_workspace(argc, argv);
}
