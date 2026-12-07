#define _GNU_SOURCE
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

struct witness {
    uint64_t dev, ino, mode, uid, gid, nlink, mtime_ns, ctime_ns, entries;
};

_Static_assert(sizeof(struct witness) == 9 * sizeof(uint64_t), "Unexpected witness layout");

static uint64_t nanoseconds(struct timespec stamp)
{
    return (uint64_t)stamp.tv_sec * 1000000000 + (uint64_t)stamp.tv_nsec;
}

/* Check the same no-follow metadata as the scalar census. The caller owns classification,
   exact directory evidence, and any repair after a failed batch. */
int loop_verify_link_states(const struct witness *states, size_t count, const char *names,
                            size_t length, uint64_t deadline)
{
    const char *next = names;
    const char *end = names + length;
    for (size_t group = 0; group < count; group++) {
        const struct witness *expected = &states[group];
        for (size_t alias = 0; alias < expected->entries; alias++) {
            struct timespec now;
            if (clock_gettime(CLOCK_MONOTONIC, &now) || nanoseconds(now) >= deadline)
                return ETIMEDOUT;
            if (next >= end)
                return EINVAL;
            const size_t available = end - next;
            const size_t bytes = strnlen(next, available);
            if (bytes == available)
                return EINVAL;
            struct stat actual;
            if (lstat(next, &actual))
                return errno;
            if (actual.st_dev != expected->dev || actual.st_ino != expected->ino ||
                actual.st_mode != expected->mode || actual.st_uid != expected->uid ||
                actual.st_gid != expected->gid || actual.st_nlink != expected->nlink ||
                nanoseconds(actual.st_mtim) != expected->mtime_ns ||
                nanoseconds(actual.st_ctim) != expected->ctime_ns)
                return ESTALE;
            next += bytes + 1;
        }
    }
    return next < end ? EINVAL : 0;
}
