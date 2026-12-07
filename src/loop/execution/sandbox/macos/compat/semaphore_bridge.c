/* Map Darwin's named semaphore API into one attempt's private backing directory.
 * Files publish atomically. The kernel manages each mapping's lifetime across forks and exits.
 * Only payload processes map these counters; the host never interprets their data. */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "proxy_bridge.h"

#define SEMAPHORE_NAME_BYTES 30  /* Darwin's PSEMNAMLEN includes the terminating NUL. */
#define COUNTER_FILE_BYTES (2 * sizeof(uint32_t))
typedef _Atomic(uint32_t) semaphore_count;
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "Semaphore counters must be lock-free.");
_Static_assert(sizeof(semaphore_count) == sizeof(uint32_t), "Unexpected semaphore word size.");

static char registry_path[PATH_MAX];
static bool isolated_registry;

__attribute__((constructor))
static void locate_registry(void) {
    isolated_registry = loop_asset_path(registry_path, sizeof(registry_path), "../s") &&
                        access(registry_path, F_OK) == 0;
}

static void encode_hex(char *output, const void *input, size_t size) {
    static const char digits[] = "0123456789abcdef";
    const unsigned char *bytes = input;
    for (size_t i = 0; i < size; ++i) {
        *output++ = digits[bytes[i] >> 4];
        *output++ = digits[bytes[i] & 15];
    }
    *output = '\0';
}

static int open_registry(const char *name, char file[2 * SEMAPHORE_NAME_BYTES + 2]) {
    size_t size = strnlen(name, SEMAPHORE_NAME_BYTES + 1);
    if (size == 0 || size > SEMAPHORE_NAME_BYTES) {
        errno = size ? ENAMETOOLONG : EINVAL;
        return -1;
    }
    file[0] = 's';
    encode_hex(file + 1, name, size);
    return open(registry_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
}

static int initialize_count(int directory, const char *file, mode_t mode, uint32_t value) {
    char temporary[34] = "t";
    unsigned char random[16];
    arc4random_buf(random, sizeof(random));
    encode_hex(temporary + 1, random, sizeof(random));
    int descriptor = openat(directory, temporary,
                            O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (descriptor < 0) return -1;
    /* Protect the backing map independently of the caller's logical semaphore mode. */
    const uint32_t contents[] = {value, mode & ACCESSPERMS};
    ssize_t written = -1;
    if (fchmod(descriptor, S_IRUSR | S_IWUSR) == 0) {
        written = write(descriptor, contents, sizeof(contents));
    }
    if (written == sizeof(contents) &&
        renameatx_np(directory, temporary, directory, file, RENAME_EXCL) == 0) {
        return descriptor;
    }
    int failure = written >= 0 && written != sizeof(contents) ? EIO : errno;
    unlinkat(directory, temporary, 0);
    close(descriptor);
    errno = failure;
    return -1;
}

static sem_t *isolated_open(const char *name, int flags, ...) {
    mode_t mode = 0;
    unsigned int value = 0;
    if (flags & O_CREAT) {
        va_list args;
        va_start(args, flags);
        mode = (mode_t)va_arg(args, int);
        value = va_arg(args, unsigned int);
        va_end(args);
    }
    if (!isolated_registry) {
        return flags & O_CREAT ? sem_open(name, flags, mode, value) : sem_open(name, flags);
    }
    if (value > SEM_VALUE_MAX) {
        errno = EINVAL;
        return SEM_FAILED;
    }
    char file[2 * SEMAPHORE_NAME_BYTES + 2];
    int directory = open_registry(name, file);
    if (directory < 0) return SEM_FAILED;
    int descriptor;
    bool created = false;
    bool exclusive = (flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL);
    do {
        descriptor = exclusive ? -1 : openat(directory, file, O_RDWR | O_NONBLOCK |
                                                            O_NOFOLLOW | O_CLOEXEC);
        if (descriptor >= 0 || (!exclusive && errno != ENOENT) || !(flags & O_CREAT)) break;
        descriptor = initialize_count(directory, file, mode, value);
        created = descriptor >= 0;
    } while (descriptor < 0 && !exclusive && errno == EEXIST);
    int status = errno;
    close(directory);
    if (descriptor < 0) {
        errno = status;
        return SEM_FAILED;
    }
    struct stat identity;
    uint32_t stored_mode;
    int access_mode = flags & O_ACCMODE;
    mode_t required = (access_mode != O_WRONLY ? S_IRUSR : 0) |
                      (access_mode != O_RDONLY ? S_IWUSR : 0);
    void *mapping = MAP_FAILED;
    if (fstat(descriptor, &identity) == 0) {
        if (!S_ISREG(identity.st_mode) || identity.st_size != COUNTER_FILE_BYTES ||
            pread(descriptor, &stored_mode, sizeof(stored_mode), sizeof(semaphore_count)) !=
                sizeof(stored_mode)) {
            errno = EINVAL;
        } else if (!created && geteuid() != 0 && (stored_mode & required) != required) {
            errno = EACCES;
        } else {
            mapping = mmap(NULL, sizeof(semaphore_count), PROT_READ | PROT_WRITE,
                           MAP_SHARED, descriptor, 0);
        }
    }
    status = errno;
    close(descriptor);
    if (mapping == MAP_FAILED) {
        errno = status;
        return SEM_FAILED;
    }
    return mapping;
}

static int isolated_unlink(const char *name) {
    if (!isolated_registry) return sem_unlink(name);
    char file[2 * SEMAPHORE_NAME_BYTES + 2];
    int directory = open_registry(name, file);
    if (directory < 0) return -1;
    int result = unlinkat(directory, file, 0);
    int status = errno;
    close(directory);
    errno = status;
    return result;
}

static bool native_handle(sem_t *sem) {
    /* Darwin represents a native named semaphore as a descriptor cast to a pointer. */
    return !isolated_registry || (uintptr_t)sem <= INT_MAX || sem == SEM_FAILED;
}

static int isolated_close(sem_t *sem) {
    if (native_handle(sem)) return sem_close(sem);
    return munmap(sem, sizeof(semaphore_count));
}

static bool take_token(semaphore_count *count) {
    uint32_t value = atomic_load_explicit(count, memory_order_relaxed);
    while (value > 0) {
        if (atomic_compare_exchange_weak_explicit(count, &value, value - 1,
                                                  memory_order_acquire, memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

static int isolated_trywait(sem_t *sem) {
    if (native_handle(sem)) return sem_trywait(sem);
    if (take_token((semaphore_count *)sem)) return 0;
    errno = EAGAIN;
    return -1;
}

static int isolated_wait(sem_t *sem) {
    if (native_handle(sem)) return sem_wait(sem);
    semaphore_count *count = (semaphore_count *)sem;
    for (;;) {
        pthread_testcancel();
        if (take_token(count)) return 0;
        if (__builtin_available(macOS 14.4, *)) {
            if (os_sync_wait_on_address_with_timeout(count, 0, sizeof(*count),
                    OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                    OS_CLOCK_MACH_ABSOLUTE_TIME, 250 * 1000 * 1000) < 0 &&
                errno != ETIMEDOUT && errno != EFAULT) {
                pthread_testcancel();
                return -1;
            }
        } else {
            const struct timespec delay = { .tv_nsec = 10 * 1000 * 1000 };
            if (nanosleep(&delay, NULL) < 0) return -1;
        }
    }
}

static int isolated_post(sem_t *sem) {
    if (native_handle(sem)) return sem_post(sem);
    semaphore_count *count = (semaphore_count *)sem;
    uint32_t value = atomic_load_explicit(count, memory_order_relaxed);
    do {
        if (value >= SEM_VALUE_MAX) {
            errno = EOVERFLOW;
            return -1;
        }
    } while (!atomic_compare_exchange_weak_explicit(count, &value, value + 1,
                                                    memory_order_release, memory_order_relaxed));
    if (__builtin_available(macOS 14.4, *)) {
        int status = errno;
        (void)os_sync_wake_by_address_any(count, sizeof(*count), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        errno = status;
    }
    return 0;
}

__attribute__((used, section("__DATA,__interpose")))
static const struct { const void *replacement; const void *original; } semaphore_interpositions[] = {
    {(const void *)isolated_open, (const void *)sem_open},
    {(const void *)isolated_close, (const void *)sem_close},
    {(const void *)isolated_unlink, (const void *)sem_unlink},
    {(const void *)isolated_wait, (const void *)sem_wait},
    {(const void *)isolated_trywait, (const void *)sem_trywait},
    {(const void *)isolated_post, (const void *)sem_post},
};
