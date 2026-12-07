/* Serve a write-through source workspace and a disjoint generated-output backing. */
#define _GNU_SOURCE
#define FUSE_USE_VERSION 318
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fuse.h>
#include <fuse_lowlevel.h>
#include <linux/fs.h>
#include <linux/openat2.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/xattr.h>
#include <time.h>
#include <unistd.h>

/* FUSE reports the kernel's exec intent in OPEN flags. It is not an openat2 flag. */
#define FUSE_OPEN_EXEC_INTENT 0x20
#define MAX_VIEW_THREADS 16
#define MAX_RECORD_WAITERS (MAX_VIEW_THREADS - 2)
#define RECORD_LOCK_POLL_NS 10000000L
#define MAX_VIEW_DESCRIPTORS 32768
#define ANCHORED_PATH_BYTES 300
#define PRIVATE_ATTRIBUTE_TIMEOUT 1.0
#define PUBLICATION_SIZE_LIMIT 65536

struct candidate {
    const char *name;
    atomic_bool active;
};

struct backing {
    dev_t device;
    ino_t inode;
    int id;
    unsigned int references;
    struct backing *next;
};

struct open_file {
    int fd;
    bool generated;
    struct backing *backing;
};

struct inode_identity {
    uint64_t device;
    uint64_t inode;
};

struct record_owner {
    dev_t device;
    ino_t inode;
    uint64_t owner;
    const struct open_file *opened;
    int fd;
    struct record_owner *next;
};

struct workspace {
    int source;
    int generated;
    int registration;
    int readiness;
    int device;
    int publication;
    const char *publication_lock;
    struct candidate *candidates;
    size_t count;
    struct backing *backings;
    pthread_mutex_t registration_lock;
    struct record_owner *record_owners;
    pthread_mutex_t record_lock;
    atomic_uint waiting_for_records;
    const struct inode_identity *readonly_inodes;
    size_t readonly_count;
};

struct entry {
    int directory;
    bool generated;
    bool candidate_root;
    char name[256];
};

static _Thread_local bool cache_attributes;

static struct workspace *context(void)
{
    return fuse_get_context()->private_data;
}

static int open_relative(int root, const char *path, int flags, mode_t mode)
{
    const struct open_how how = {
        .flags = (unsigned int)(flags | O_CLOEXEC), .mode = mode,
        .resolve = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS,
    };
    return (int)syscall(SYS_openat2, root, path[0] ? path : ".", &how, sizeof how);
}

static struct candidate *candidate_for(const struct workspace *ws, const char *name, size_t length)
{
    for (size_t index = 0; index < ws->count; index++) {
        if (strlen(ws->candidates[index].name) == length &&
            !strncmp(ws->candidates[index].name, name, length))
            return &ws->candidates[index];
    }
    return NULL;
}

static int scope_entry(struct workspace *ws, const char *path, struct entry *entry)
{
    if (!path || *path != '/')
        return -EINVAL;
    const char *relative = path + 1;
    const size_t first = strcspn(relative, "/");
    const struct candidate *candidate = candidate_for(ws, relative, first);
    entry->generated = candidate && atomic_load(&candidate->active);
    entry->candidate_root = candidate && relative[first] == '\0';
    const int root = entry->generated ? ws->generated : ws->source;
    const char *last = strrchr(path, '/');
    const char *name = last[1] ? last + 1 : ".";
    if (strlen(name) >= sizeof entry->name)
        return -ENAMETOOLONG;
    memcpy(entry->name, name, strlen(name) + 1);
    if (last == path) {
        entry->directory = fcntl(root, F_DUPFD_CLOEXEC, 3);
    } else {
        char *parent = strndup(relative, (size_t)(last - relative));
        if (!parent)
            return -ENOMEM;
        entry->directory = open_relative(root, parent, O_PATH | O_DIRECTORY, 0);
        free(parent);
    }
    return entry->directory < 0 ? -errno : 0;
}

static int resolve_file(const char *path, int flags, mode_t mode)
{
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    const int fd = open_relative(entry.directory, entry.name, flags, mode);
    const int result = fd < 0 ? -errno : fd;
    close(entry.directory);
    return result;
}

static int compare_identity(const void *first, const void *second)
{
    const struct inode_identity *left = first, *right = second;
    if (left->device != right->device)
        return left->device < right->device ? -1 : 1;
    return (left->inode > right->inode) - (left->inode < right->inode);
}

static int mutation_error(const struct workspace *ws, int fd)
{
    if (!ws->readonly_count)
        return 0;
    struct stat status;
    if (fstat(fd, &status))
        return -errno;
    if (S_ISREG(status.st_mode) && status.st_nlink > 1) {
        const struct inode_identity key = {status.st_dev, status.st_ino};
        if (bsearch(&key, ws->readonly_inodes, ws->readonly_count, sizeof key, compare_identity))
            return -EROFS;
    }
    return 0;
}

static int reopen_file(int fd, int flags)
{
    char anchored[48];
    snprintf(anchored, sizeof anchored, "/proc/self/fd/%d", fd);
    return open(anchored, (flags & ~(O_NOFOLLOW | O_CREAT | O_EXCL)) | O_CLOEXEC);
}

static int exchange(struct workspace *ws, char operation, int32_t argument, int fd)
{
    char packet[5] = {operation};
    memcpy(packet + 1, &argument, sizeof argument);
    struct iovec payload = { .iov_base = packet, .iov_len = sizeof packet };
    union {
        struct cmsghdr header;
        char bytes[CMSG_SPACE(sizeof fd)];
    } controls = {0};
    struct msghdr message = {.msg_iov = &payload, .msg_iovlen = 1};
    if (fd >= 0) {
        message.msg_control = controls.bytes;
        message.msg_controllen = sizeof controls;
        struct cmsghdr *header = CMSG_FIRSTHDR(&message);
        header->cmsg_len = CMSG_LEN(sizeof fd);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        memcpy(CMSG_DATA(header), &fd, sizeof fd);
    }
    ssize_t count;
    do {
        count = sendmsg(ws->registration, &message, MSG_NOSIGNAL);
    } while (count < 0 && errno == EINTR);
    if (count != sizeof packet)
        return count < 0 ? -errno : -EIO;
    int32_t reply;
    do {
        count = read(ws->registration, &reply, sizeof reply);
    } while (count < 0 && errno == EINTR);
    return count == sizeof reply ? reply : (count < 0 ? -errno : -EIO);
}

static int attach_backing(struct workspace *ws, struct open_file *file, struct fuse_file_info *info)
{
    struct stat status;
    if (fstat(file->fd, &status))
        return -errno;
    if (!S_ISREG(status.st_mode))
        return 0;
    for (struct backing *cur = ws->backings; cur; cur = cur->next) {
        if (cur->device == status.st_dev && cur->inode == status.st_ino) {
            cur->references++;
            file->backing = cur;
            info->backing_id = cur->id;
            return 0;
        }
    }
    struct backing *entry = malloc(sizeof *entry);
    if (!entry)
        return -ENOMEM;
    const int id = exchange(ws, 'O', 0, file->fd);
    if (id <= 0) {
        free(entry);
        return id < 0 ? id : -EIO;
    }
    *entry = (struct backing){status.st_dev, status.st_ino, id, 1, ws->backings};
    ws->backings = entry;
    file->backing = entry;
    info->backing_id = id;
    return 0;
}

static void release_backing(struct workspace *ws, struct backing *backing)
{
    if (!backing)
        return;
    pthread_mutex_lock(&ws->registration_lock);
    if (--backing->references == 0) {
        struct backing **previous = &ws->backings;
        while (*previous != backing)
            previous = &(*previous)->next;
        *previous = backing->next;
        (void)exchange(ws, 'C', backing->id, -1);
        free(backing);
    }
    pthread_mutex_unlock(&ws->registration_lock);
}

static struct open_file *file_for(struct fuse_file_info *info)
{
    return info && info->fh ? (struct open_file *)(uintptr_t)info->fh : NULL;
}

static int open_file(const char *path, struct fuse_file_info *info, mode_t mode, bool create)
{
    struct workspace *ws = context();
    struct entry entry;
    const int scope_error = scope_entry(ws, path, &entry);
    if (scope_error)
        return scope_error;
    struct open_file *file = calloc(1, sizeof *file);
    if (!file) {
        close(entry.directory);
        return -ENOMEM;
    }
    const int flags = (info->flags & ~FUSE_OPEN_EXEC_INTENT) | (create ? O_CREAT : 0);
    file->fd = open_relative(entry.directory, entry.name, flags & ~O_TRUNC, mode & 07777);
    file->generated = entry.generated;
    int error = file->fd < 0 ? -errno : 0;
    close(entry.directory);
    if (!error && ((flags & (O_ACCMODE | O_TRUNC)) != O_RDONLY))
        error = mutation_error(ws, file->fd);
    /* Private outputs have no concurrent raw readers. Keep their VMAs on the projected inode
       so AppArmor can authorize later mprotect calls using the command-visible path. */
    if (!error && !entry.generated) {
        pthread_mutex_lock(&ws->registration_lock);
        error = attach_backing(ws, file, info);
        pthread_mutex_unlock(&ws->registration_lock);
    } else if (!error) {
        struct stat details;
        /* Reuse the page cache across opens of private files with one visible name. */
        if (!fstat(file->fd, &details) && S_ISREG(details.st_mode) && details.st_nlink == 1)
            info->keep_cache = 1;
    }
    /* A rejected backing must leave the existing contents intact. */
    if (!error && (flags & O_TRUNC)) {
        const int checked = reopen_file(file->fd, flags);
        if (checked < 0)
            error = -errno;
        else {
            close(file->fd);
            file->fd = checked;
        }
    }
    if (error < 0) {
        release_backing(ws, file->backing);
        if (file->fd >= 0)
            close(file->fd);
        free(file);
        return error;
    }
    info->fh = (uint64_t)(uintptr_t)file;
    return 0;
}

static int view_open(const char *path, struct fuse_file_info *info)
{
    return open_file(path, info, 0, false);
}

static int view_create(const char *path, mode_t mode, struct fuse_file_info *info)
{
    return open_file(path, info, mode, true);
}

static void drop_record_owner(struct record_owner **slot)
{
    struct record_owner *record = *slot;
    *slot = record->next;
    close(record->fd);
    free(record);
}

static int view_release(const char *path, struct fuse_file_info *info)
{
    (void)path;
    struct workspace *ws = context();
    struct open_file *file = file_for(info);
    /* FLUSH drops process-owned locks. RELEASE drops locks owned by this open
     * description after its last descriptor closes, including duplicated FDs. */
    pthread_mutex_lock(&ws->record_lock);
    struct record_owner **slot = &ws->record_owners;
    while (*slot) {
        if ((*slot)->opened == file)
            drop_record_owner(slot);
        else
            slot = &(*slot)->next;
    }
    pthread_mutex_unlock(&ws->record_lock);
    release_backing(ws, file->backing);
    close(file->fd);
    free(file);
    return 0;
}

static int view_getattr(const char *path, struct stat *info, struct fuse_file_info *handle)
{
    const struct open_file *file = file_for(handle);
    cache_attributes = false;
    if (file) {
        if (fstat(file->fd, info))
            return -errno;
        cache_attributes = file->generated && S_ISREG(info->st_mode) && info->st_nlink == 1;
        return 0;
    }
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    const int result = fstatat(entry.directory, entry.name, info, AT_SYMLINK_NOFOLLOW) ? -errno : 0;
    close(entry.directory);
    cache_attributes = !result && entry.generated &&
                       (S_ISDIR(info->st_mode) || (S_ISREG(info->st_mode) && info->st_nlink == 1));
    return result;
}

static double view_cache_timeout(void)
{
    return cache_attributes ? PRIVATE_ATTRIBUTE_TIMEOUT : 0;
}

static int view_readlink(const char *path, char *buffer, size_t size)
{
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    const ssize_t count = readlinkat(entry.directory, entry.name, buffer, size - 1);
    const int result = count < 0 ? -errno : 0;
    if (count >= 0)
        buffer[count] = 0;
    close(entry.directory);
    return result;
}

static int view_mkdir(const char *path, mode_t mode)
{
    struct workspace *ws = context();
    struct candidate *candidate = candidate_for(ws, path + 1, strlen(path + 1));
    if (candidate) {
        struct stat status;
        if (atomic_load(&candidate->active) ||
            !fstatat(ws->source, candidate->name, &status, AT_SYMLINK_NOFOLLOW))
            return -EEXIST;
        if (errno != ENOENT)
            return -errno;
        if (mkdirat(ws->generated, candidate->name, mode))
            return -errno;
        atomic_store(&candidate->active, true);
        return 0;
    }
    struct entry entry;
    const int error = scope_entry(ws, path, &entry);
    if (error)
        return error;
    const int result = mkdirat(entry.directory, entry.name, mode) ? -errno : 0;
    close(entry.directory);
    return result;
}

static int unlink_path(const char *path, int flags)
{
    struct workspace *ws = context();
    struct entry entry;
    const int error = scope_entry(ws, path, &entry);
    if (error)
        return error;
    const int result = unlinkat(entry.directory, entry.name, flags) ? -errno : 0;
    close(entry.directory);
    struct candidate *candidate = candidate_for(ws, path + 1, strlen(path + 1));
    if (!result && flags == AT_REMOVEDIR && candidate && entry.generated)
        atomic_store(&candidate->active, false);
    return result;
}

static int view_unlink(const char *path) { return unlink_path(path, 0); }
static int view_rmdir(const char *path) { return unlink_path(path, AT_REMOVEDIR); }

static int view_symlink(const char *target, const char *path)
{
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    const int result = symlinkat(target, entry.directory, entry.name) ? -errno : 0;
    close(entry.directory);
    return result;
}

static int top_directory(const struct workspace *ws, const char *path, struct stat *info)
{
    const size_t length = strcspn(path + 1, "/");
    char name[256];
    if (length >= sizeof name)
        return -ENAMETOOLONG;
    memcpy(name, path + 1, length);
    name[length] = 0;
    if (fstatat(ws->source, name, info, AT_SYMLINK_NOFOLLOW))
        return errno == ENOENT ? 0 : -errno;
    return S_ISDIR(info->st_mode);
}

static int same_directory(const struct workspace *ws, const char *name, const struct stat *info)
{
    struct stat candidate;
    if (fstatat(ws->source, name, &candidate, AT_SYMLINK_NOFOLLOW))
        return errno == ENOENT ? 0 : -errno;
    return S_ISDIR(candidate.st_mode) && candidate.st_dev == info->st_dev &&
           candidate.st_ino == info->st_ino;
}

static int guarded_directory(const struct workspace *ws, const struct stat *info)
{
    for (size_t index = 0; index < ws->count; index++) {
        const int matched = same_directory(ws, ws->candidates[index].name, info);
        if (matched)
            return matched;
    }
    if (ws->publication < 0)
        return 0;
    /* Publication records physical roots before exposing them. This protects a
     * concurrent worker even if its own routing rules or the manifest differ. */
    struct stat registry;
    if (fstat(ws->publication, &registry))
        return -errno;
    uint64_t records[128][2];
    if (registry.st_size > PUBLICATION_SIZE_LIMIT || registry.st_size % sizeof records[0])
        return -EIO;
    for (off_t offset = 0; offset < registry.st_size;) {
        const ssize_t length = pread(ws->publication, records, sizeof records, offset);
        if (length < 0 && errno == EINTR)
            continue;
        if (length <= 0 || (size_t)length % sizeof records[0])
            return length < 0 ? -errno : -EIO;
        for (size_t index = 0; index < (size_t)length / sizeof records[0]; index++)
            if (records[index][0] == info->st_dev && records[index][1] == info->st_ino)
                return 1;
        offset += length;
    }
    return 0;
}

static int check_directory_move(const struct workspace *ws, const char *from,
                                const struct entry *source, const char *to)
{
    struct stat status;
    if (fstatat(source->directory, source->name, &status, AT_SYMLINK_NOFOLLOW))
        return -errno;
    if (!S_ISDIR(status.st_mode) || !strcmp(from, to))
        return 0;
    if (!strchr(from + 1, '/')) {
        const int matched = guarded_directory(ws, &status);
        return matched > 0 ? -EXDEV : matched;
    }
    struct stat origin;
    int result = top_directory(ws, from, &origin);
    if (result <= 0)
        return result;
    if (strchr(to + 1, '/')) {
        struct stat destination;
        result = top_directory(ws, to, &destination);
        if (result < 0)
            return result;
        if (result && origin.st_dev == destination.st_dev && origin.st_ino == destination.st_ino)
            return 0;
    }
    result = guarded_directory(ws, &origin);
    return result > 0 ? -EXDEV : result;
}

static int rename_entry(const struct workspace *ws, const char *from, const struct entry *source,
                        const char *to, const struct entry *target, unsigned int flags)
{
    int result = 0;
    if (!source->generated) {
        result = check_directory_move(ws, from, source, to);
        if (!result && (flags & RENAME_EXCHANGE))
            result = check_directory_move(ws, to, target, from);
    }
    if (!result)
        result = syscall(SYS_renameat2, source->directory, source->name, target->directory,
                         target->name, flags) ? -errno : 0;
    return result;
}

static int move_entry(const char *from, const char *to, unsigned int flags, bool link)
{
    struct workspace *ws = context();
    struct entry source, target;
    int error = scope_entry(ws, from, &source);
    if (error)
        return error;
    error = scope_entry(ws, to, &target);
    if (!error) {
        if (source.generated != target.generated || (source.candidate_root && source.generated))
            error = -EXDEV;
        else if (link)
            error = linkat(source.directory, source.name, target.directory, target.name, 0) ? -errno : 0;
        else
            error = rename_entry(ws, from, &source, to, &target, flags);
        close(target.directory);
    }
    close(source.directory);
    return error;
}

static int view_rename(const char *from, const char *to, unsigned int flags)
{
    /* A peer can publish after this worker's mount census. Serialize raw path
     * resolution and rename with publication and moves from other projections. */
    const int lock = open(context()->publication_lock, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (lock < 0)
        return -errno;
    const int result = flock(lock, LOCK_EX) ? -errno : move_entry(from, to, flags, false);
    close(lock);
    return result;
}

static int view_link(const char *from, const char *to)
{
    return move_entry(from, to, 0, true);
}

static int view_read(const char *path, struct fuse_bufvec **data, size_t size, off_t offset,
                     struct fuse_file_info *info)
{
    (void)path;
    struct fuse_bufvec *buffer = malloc(sizeof *buffer);
    if (!buffer)
        return -ENOMEM;
    *buffer = FUSE_BUFVEC_INIT(size);
    buffer->buf[0].flags = FUSE_BUF_IS_FD | FUSE_BUF_FD_SEEK;
    buffer->buf[0].fd = file_for(info)->fd;
    buffer->buf[0].pos = offset;
    *data = buffer;
    return 0;
}

static int view_write(const char *path, const char *data, size_t size, off_t offset, struct fuse_file_info *info)
{
    (void)path;
    const ssize_t count = pwrite(file_for(info)->fd, data, size, offset);
    return count < 0 ? -errno : (int)count;
}

static int view_fsync(const char *path, int data_only, struct fuse_file_info *info)
{
    (void)path;
    const int fd = file_for(info)->fd;
    return (data_only ? fdatasync(fd) : fsync(fd)) ? -errno : 0;
}

static int view_flush(const char *path, struct fuse_file_info *info)
{
    (void)path;
    const int duplicate = fcntl(file_for(info)->fd, F_DUPFD_CLOEXEC, 3);
    return duplicate < 0 || close(duplicate) ? -errno : 0;
}

static int view_truncate(const char *path, off_t size, struct fuse_file_info *info)
{
    struct open_file *file = file_for(info);
    const int fd = file ? file->fd : resolve_file(path, O_WRONLY, 0);
    if (fd < 0)
        return fd;
    int result = mutation_error(context(), fd);
    if (!result && ftruncate(fd, size))
        result = -errno;
    if (!file)
        close(fd);
    return result;
}

static int view_chmod(const char *path, mode_t mode, struct fuse_file_info *info)
{
    const struct open_file *file = file_for(info);
    const int fd = file ? file->fd : resolve_file(path, O_PATH | O_NOFOLLOW, 0);
    if (fd < 0)
        return fd;
    int result = mutation_error(context(), fd);
    if (!result && syscall(SYS_fchmodat2, fd, "", mode, AT_EMPTY_PATH | AT_SYMLINK_NOFOLLOW))
        result = -errno;
    if (!file)
        close(fd);
    return result;
}

static int view_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *info)
{
    struct open_file *file = file_for(info);
    const int fd = file ? file->fd : resolve_file(path, O_PATH | O_NOFOLLOW, 0);
    if (fd < 0)
        return fd;
    int result = mutation_error(context(), fd);
    if (!result && fchownat(fd, "", uid, gid, AT_EMPTY_PATH | AT_SYMLINK_NOFOLLOW))
        result = -errno;
    if (!file)
        close(fd);
    return result;
}

static int view_utimens(const char *path, const struct timespec times[2], struct fuse_file_info *info)
{
    struct open_file *file = file_for(info);
    const int fd = file ? file->fd : resolve_file(path, O_PATH | O_NOFOLLOW, 0);
    if (fd < 0)
        return fd;
    int result = mutation_error(context(), fd);
    if (!result && utimensat(fd, "", times, AT_EMPTY_PATH | AT_SYMLINK_NOFOLLOW))
        result = -errno;
    if (!file)
        close(fd);
    return result;
}

static int view_mknod(const char *path, mode_t mode, dev_t device)
{
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    const int result = mknodat(entry.directory, entry.name, mode, device) ? -errno : 0;
    close(entry.directory);
    return result;
}

static int attribute_path(const char *path, char anchored[ANCHORED_PATH_BYTES])
{
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    snprintf(anchored, ANCHORED_PATH_BYTES, "/proc/self/fd/%d/%s", entry.directory, entry.name);
    return entry.directory;
}

static int view_getxattr(const char *path, const char *name, char *value, size_t size)
{
    char anchored[ANCHORED_PATH_BYTES];
    const int parent = attribute_path(path, anchored);
    if (parent < 0)
        return parent;
    const ssize_t count = lgetxattr(anchored, name, value, size);
    const int result = count < 0 ? -errno : (int)count;
    close(parent);
    return result;
}

static int view_listxattr(const char *path, char *names, size_t size)
{
    char anchored[ANCHORED_PATH_BYTES];
    const int parent = attribute_path(path, anchored);
    if (parent < 0)
        return parent;
    const ssize_t count = llistxattr(anchored, names, size);
    const int result = count < 0 ? -errno : (int)count;
    close(parent);
    return result;
}

static int view_setxattr(const char *path, const char *name, const char *value, size_t size, int flags)
{
    const int fd = resolve_file(path, O_PATH | O_NOFOLLOW, 0);
    if (fd < 0)
        return fd;
    int result = mutation_error(context(), fd);
    if (!result) {
        char anchored[48];
        snprintf(anchored, sizeof anchored, "/proc/self/fd/%d", fd);
        if (setxattr(anchored, name, value, size, flags))
            result = -errno;
    }
    close(fd);
    return result;
}

static int view_removexattr(const char *path, const char *name)
{
    const int fd = resolve_file(path, O_PATH | O_NOFOLLOW, 0);
    if (fd < 0)
        return fd;
    int result = mutation_error(context(), fd);
    if (!result) {
        char anchored[48];
        snprintf(anchored, sizeof anchored, "/proc/self/fd/%d", fd);
        if (removexattr(anchored, name))
            result = -errno;
    }
    close(fd);
    return result;
}

static int view_flock(const char *path, struct fuse_file_info *info, int mode)
{
    (void)path;
    return flock(file_for(info)->fd, mode) ? -errno : 0;
}

/* Use one backing file description per kernel owner and physical inode. OFD
 * locks conflict with host POSIX locks. Libfuse sends a full owner unlock on
 * FLUSH, including when a different descriptor for the same inode is closed. */
static int record_operation(struct workspace *ws, const struct open_file *file, uint64_t owner,
                            int command, struct flock *lock)
{
    const bool query = command == F_GETLK;
    const bool unlock = lock->l_type == F_UNLCK;
    struct stat status;
    if (fstat(file->fd, &status))
        return -errno;
    struct record_owner **slot = &ws->record_owners;
    while (*slot && ((*slot)->device != status.st_dev || (*slot)->inode != status.st_ino ||
                     (*slot)->owner != owner))
        slot = &(*slot)->next;
    if (unlock && !*slot)
        return 0;
    if (unlock && lock->l_whence == SEEK_SET && !lock->l_start && !lock->l_len) {
        drop_record_owner(slot);
        return 0;
    }
    if (!query && !unlock) {
        const int flags = fcntl(file->fd, F_GETFL);
        if (flags < 0)
            return -errno;
        const int mode = flags & O_ACCMODE;
        if ((lock->l_type == F_WRLCK && mode == O_RDONLY) ||
            (lock->l_type == F_RDLCK && mode == O_WRONLY))
            return -EBADF;
        if (!*slot) {
            struct record_owner *record = malloc(sizeof *record);
            if (!record)
                return -ENOMEM;
            int fd = mutation_error(ws, file->fd) ? -1 : reopen_file(file->fd, O_RDWR | O_NONBLOCK);
            if (fd < 0)
                fd = reopen_file(file->fd, mode | O_NONBLOCK);
            if (fd < 0) {
                const int error = -errno;
                free(record);
                return error;
            }
            *record = (struct record_owner){
                .device = status.st_dev, .inode = status.st_ino, .owner = owner,
                .opened = file, .fd = fd,
            };
            *slot = record;
        }
    }
    struct flock backing = *lock;
    backing.l_pid = 0;
    if (fcntl(*slot ? (*slot)->fd : file->fd, query ? F_OFD_GETLK : F_OFD_SETLK, &backing))
        return -errno;
    if (query)
        *lock = backing;
    return 0;
}

static int view_lock(const char *path, struct fuse_file_info *info, int command, struct flock *lock)
{
    (void)path;
    struct workspace *ws = context();
    const struct open_file *file = file_for(info);
    pthread_mutex_lock(&ws->record_lock);
    int result = command == F_SETLK && lock->l_type == F_UNLCK && !ws->record_owners ? 0
        : record_operation(ws, file, info->lock_owner, command, lock);
    pthread_mutex_unlock(&ws->record_lock);
    if (command != F_SETLKW || (result != -EAGAIN && result != -EACCES))
        return result;

    /* Keep threads free for UNLOCK and FLUSH while callers wait for a range. */
    if (atomic_fetch_add(&ws->waiting_for_records, 1) >= MAX_RECORD_WAITERS) {
        atomic_fetch_sub(&ws->waiting_for_records, 1);
        return -ENOLCK;
    }
    const struct timespec delay = {.tv_nsec = RECORD_LOCK_POLL_NS};
    do {
        nanosleep(&delay, NULL);
        if (fuse_interrupted()) {
            result = -EINTR;
            break;
        }
        pthread_mutex_lock(&ws->record_lock);
        result = record_operation(ws, file, info->lock_owner, command, lock);
        pthread_mutex_unlock(&ws->record_lock);
    } while (result == -EAGAIN || result == -EACCES);
    atomic_fetch_sub(&ws->waiting_for_records, 1);
    return result;
}

static int view_statfs(const char *path, struct statvfs *result)
{
    struct entry entry;
    const int error = scope_entry(context(), path, &entry);
    if (error)
        return error;
    const int outcome = fstatvfs(entry.directory, result) ? -errno : 0;
    close(entry.directory);
    return outcome;
}

static int view_readdir(const char *path, void *target, fuse_fill_dir_t fill, off_t offset,
                        struct fuse_file_info *info, enum fuse_readdir_flags flags)
{
    (void)offset;
    (void)info;
    (void)flags;
    struct workspace *ws = context();
    const bool root = !strcmp(path, "/");
    const int fd = resolve_file(path, O_RDONLY | O_DIRECTORY, 0);
    if (fd < 0)
        return fd;
    DIR *directory = fdopendir(fd);
    if (!directory) {
        const int error = -errno;
        close(fd);
        return error;
    }
    struct dirent *entry;
    while ((errno = 0, entry = readdir(directory)) != NULL) {
        const struct candidate *candidate = root ? candidate_for(ws, entry->d_name, strlen(entry->d_name)) : NULL;
        if (candidate && atomic_load(&candidate->active))
            continue;
        const struct stat attributes = {.st_ino = entry->d_ino, .st_mode = (mode_t)(entry->d_type << 12)};
        if (fill(target, entry->d_name, &attributes, 0, 0))
            break;
    }
    const int error = errno ? -errno : 0;
    closedir(directory);
    if (error)
        return error;
    if (root) {
        for (size_t index = 0; index < ws->count; index++) {
            const struct candidate *candidate = &ws->candidates[index];
            if (atomic_load(&candidate->active) && fill(target, candidate->name, NULL, 0, 0))
                break;
        }
    }
    return 0;
}

static void *initialize(struct fuse_conn_info *connection, struct fuse_config *options)
{
    struct workspace *ws = context();
    options->entry_timeout = 0;
    options->attr_timeout = 0;
    options->negative_timeout = 0;
    options->use_ino = 1;
    options->hard_remove = 1;
    connection->max_backing_stack_depth = FUSE_BACKING_STACKED_OVER;
    fuse_set_feature_flag(connection, FUSE_CAP_FLOCK_LOCKS);
    if (!fuse_set_feature_flag(connection, FUSE_CAP_POSIX_LOCKS) ||
        !fuse_set_feature_flag(connection, FUSE_CAP_PASSTHROUGH) ||
        write(ws->readiness, "\1", 1) != 1)
        _exit(70);
    close(ws->readiness);
    return ws;
}

static const struct fuse_operations operations = {
    .init = initialize,
    .getattr = view_getattr, .readlink = view_readlink, .mknod = view_mknod,
    .open = view_open, .create = view_create, .release = view_release,
    .mkdir = view_mkdir, .rmdir = view_rmdir, .unlink = view_unlink,
    .symlink = view_symlink, .rename = view_rename, .link = view_link,
    .read_buf = view_read, .write = view_write, .readdir = view_readdir,
    .flush = view_flush, .fsync = view_fsync, .flock = view_flock, .lock = view_lock,
    .statfs = view_statfs,
    .truncate = view_truncate, .chmod = view_chmod, .chown = view_chown, .utimens = view_utimens,
    .getxattr = view_getxattr, .listxattr = view_listxattr,
    .setxattr = view_setxattr, .removexattr = view_removexattr,
    .getattr_cache_timeout = view_cache_timeout,
};

static int descriptor(const char *text)
{
    char *end;
    const long value = strtol(text, &end, 10);
    return end != text && !*end && value > 2 && value <= INT32_MAX ? (int)value : -1;
}

static int read_link_identities(struct workspace *ws, const char *path)
{
    const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0)
        return -errno;
    struct stat status;
    struct statvfs filesystem;
    int result = 0;
    if (fstat(fd, &status) || fstatvfs(fd, &filesystem)) {
        result = -errno;
    } else if (!S_ISREG(status.st_mode) || !(filesystem.f_flag & ST_RDONLY) ||
               status.st_size < 0 || (uint64_t)status.st_size % sizeof(struct inode_identity)) {
        result = -EINVAL;
    } else if (status.st_size) {
        ws->readonly_count = (size_t)status.st_size / sizeof(struct inode_identity);
        const void *entries = mmap(NULL, (size_t)status.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (entries == MAP_FAILED)
            result = -errno;
        else
            ws->readonly_inodes = entries;
    }
    close(fd);
    return result;
}

int serve_workspace(int argc, char **argv)
{
    if (argc < 9 || prctl(PR_SET_DUMPABLE, 0, 0, 0, 0))
        return 64;
    /* A single worker owns backing descriptors for all processes in the attempt. */
    struct rlimit files;
    if (getrlimit(RLIMIT_NOFILE, &files))
        return 70;
    const rlim_t maximum = files.rlim_max < MAX_VIEW_DESCRIPTORS ? files.rlim_max : MAX_VIEW_DESCRIPTORS;
    if (files.rlim_cur < maximum) {
        files.rlim_cur = maximum;
        if (setrlimit(RLIMIT_NOFILE, &files))
            return 70;
    }
    /* FUSE has already applied the command's umask to CREATE and MKDIR requests. */
    umask(0);
    struct workspace workspace = {
        .device = descriptor(argv[3]), .registration = descriptor(argv[4]),
        .readiness = descriptor(argv[5]), .publication_lock = argv[6], .count = (size_t)argc - 9,
        .registration_lock = PTHREAD_MUTEX_INITIALIZER,
        .record_lock = PTHREAD_MUTEX_INITIALIZER,
    };
    struct stat device;
    if (fstat(workspace.device, &device) || !S_ISCHR(device.st_mode) ||
        major(device.st_rdev) != 10 || minor(device.st_rdev) != 229 || workspace.readiness < 0)
        return 64;
    if (exchange(&workspace, 'D', 0, workspace.device))
        return 70;
    workspace.source = open(argv[1], O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (workspace.source < 0 || read_link_identities(&workspace, argv[8]))
        return 70;
    workspace.publication = open(argv[7], O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (workspace.publication < 0) {
        if (errno != ENOENT || !workspace.count)
            return 70;
    } else {
        /* Keep the same registry alive if the receiver disappears before this view. */
        struct flock lease = {.l_type = F_RDLCK, .l_whence = SEEK_SET, .l_len = 1};
        if (fcntl(workspace.publication, F_OFD_SETLK, &lease))
            return 70;
        workspace.publication_lock = argv[7];
    }
    if (workspace.count) {
        workspace.generated = open(argv[2], O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        workspace.candidates = calloc(workspace.count, sizeof *workspace.candidates);
        if (workspace.generated < 0 || !workspace.candidates)
            return 70;
    }
    for (size_t index = 0; index < workspace.count; index++) {
        const char *name = argv[index + 9];
        if (!*name || !strcmp(name, ".") || !strcmp(name, "..") || strchr(name, '/'))
            return 64;
        workspace.candidates[index].name = name;
        atomic_init(&workspace.candidates[index].active, false);
    }
    char *opts[] = {argv[0], "-o", "default_permissions"};
    struct fuse_args arguments = FUSE_ARGS_INIT(3, opts);
    char mountpoint[48];
    snprintf(mountpoint, sizeof mountpoint, "/dev/fd/%d", workspace.device);
    struct fuse *fuse = fuse_new(&arguments, &operations, sizeof operations, &workspace);
    struct fuse_loop_config *loop = fuse_loop_cfg_create();
    if (!fuse || !loop || fuse_mount(fuse, mountpoint))
        return 70;
    fuse_loop_cfg_set_max_threads(loop, MAX_VIEW_THREADS);
    const int status = fuse_loop_mt(fuse, loop);
    fuse_loop_cfg_destroy(loop);
    fuse_destroy(fuse);
    fuse_opt_free_args(&arguments);
    return status == 0 ? 0 : 70;
}
