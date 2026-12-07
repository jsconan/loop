/* Project the closing directory evidence from Darwin's no-follow metadata stream. */
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/attr.h>
#include <sys/stat.h>
#include <sys/vnode.h>
#include <time.h>
#include <unistd.h>

#define COMMON (ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_ERROR | ATTR_CMN_NAME | ATTR_CMN_DEVID | \
                ATTR_CMN_OBJTYPE | ATTR_CMN_OWNERID | ATTR_CMN_GRPID | ATTR_CMN_ACCESSMASK | \
                ATTR_CMN_FLAGS | ATTR_CMN_FILEID)

/* Darwin packs attributes at four-byte alignment in the returned-mask order. */
struct __attribute__((packed)) record {
    uint32_t length;
    attribute_set_t returned;
    uint32_t error;
    attrreference_t name;
    uint32_t device, kind, owner, group, mode, flags;
    uint64_t inode;
    uint32_t detail;  /* Directory mount status or file link count. */
};

struct witness {
    uint64_t inode;
    uint32_t device, mode, owner, group, links, name_length;
};

_Static_assert(sizeof(struct record) == 72, "Unexpected Darwin attribute layout");
_Static_assert(sizeof(struct witness) == 32, "Unexpected directory witness layout");

static bool possible_guard(const char *name, const char *const *guards, size_t count) {
    /* Preserve dot names and Unicode for the caller's full environment and name policy. */
    if (*name == '.') return true;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        if (*p >= 128) return true;
    }
    for (size_t i = 0; i < count; ++i) {
        const char *p = name, *expected = guards[i];
        while (*p && *expected) {
            char folded = *p >= 'A' && *p <= 'Z' ? *p - 'A' + 'a' : *p;
            if (folded != *expected) break;
            ++p;
            ++expected;
        }
        if (!*p && !*expected) return true;
    }
    return false;
}

static double monotonic_seconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return -1;
    return now.tv_sec + now.tv_nsec * 1e-9;
}

static bool complete_metadata(const struct record *entry, uint32_t device) {
    if (entry->device != device || (entry->flags & SF_FIRMLINK)) return false;
    if (entry->kind == VDIR) {
        return S_ISDIR(entry->mode) && (entry->returned.dirattr & ATTR_DIR_MOUNTSTATUS) &&
               !(entry->detail & DIR_MNTSTATUS_MNTPOINT);
    }
    return ((entry->kind == VREG && S_ISREG(entry->mode)) ||
            (entry->kind == VLNK && S_ISLNK(entry->mode))) &&
           (entry->returned.fileattr & ATTR_FILE_LINKCOUNT) && entry->detail == 1;
}

/* Return packed witnesses, -1 for fallback or -2 when the original budget is spent. */
__attribute__((visibility("default"))) int loop_directory_membership(
    int parent, uint32_t device, const char *const *guards, size_t guard_count,
    void *output, size_t capacity, size_t entry_limit, double seconds
) {
    struct attrlist attrs = {.bitmapcount = ATTR_BIT_MAP_COUNT, .commonattr = COMMON,
        .dirattr = ATTR_DIR_MOUNTSTATUS, .fileattr = ATTR_FILE_LINKCOUNT};
    const double started = monotonic_seconds();
    if (started < 0 || capacity > INT_MAX) return -1;
    const double deadline = started + seconds;
    char batch[65536], *out = output;
    size_t written = 0, entries = 0;
    int result = -1;
    for (;;) {
        double now = monotonic_seconds();
        if (now < 0) break;
        if (now >= deadline) { result = -2; break; }
        int count = getattrlistbulk(parent, &attrs, batch, sizeof(batch), FSOPT_PACK_INVAL_ATTRS);
        if (count < 0 || (size_t)count > entry_limit - entries) break;
        if (!count) { result = (int)written; break; }
        entries += (size_t)count;
        size_t position = 0;
        for (int i = 0; i < count; ++i) {
            struct record entry;
            if (position > sizeof(batch) - sizeof(entry)) goto done;
            memcpy(&entry, batch + position, sizeof(entry));
            const size_t name_ref = offsetof(struct record, name);
            size_t length = entry.name.attr_length;
            if (entry.error || (entry.returned.commonattr & COMMON) != COMMON ||
                entry.length < sizeof(entry) || entry.length > sizeof(batch) - position ||
                length < 2 || length > entry.length ||
                entry.name.attr_dataoffset < (int32_t)(sizeof(entry) - name_ref) ||
                name_ref + (size_t)entry.name.attr_dataoffset > entry.length - length) goto done;
            const char *name = batch + position + name_ref + entry.name.attr_dataoffset;
            --length;
            if (name[length] || memchr(name, 0, length) || memchr(name, '/', length) ||
                !strcmp(name, ".") || !strcmp(name, "..")) goto done;
            position += entry.length;

            struct witness selected = {entry.inode, entry.device, entry.mode, entry.owner,
                entry.group, 1, (uint32_t)length};
            if (!complete_metadata(&entry, device)) {
                now = monotonic_seconds();
                if (now < 0) goto done;
                if (now >= deadline) { result = -2; goto done; }
                struct stat details;
                if (fstatat(parent, name, &details, AT_SYMLINK_NOFOLLOW)) goto done;
                selected.inode = details.st_ino;
                selected.device = (uint32_t)details.st_dev;
                selected.mode = details.st_mode;
                selected.owner = details.st_uid;
                selected.group = details.st_gid;
                selected.links = details.st_nlink;
            }
            if (S_ISREG(selected.mode) && selected.links == 1 &&
                !possible_guard(name, guards, guard_count)) continue;
            if (capacity - written < sizeof(selected) + length) goto done;
            memcpy(out + written, &selected, sizeof(selected));
            written += sizeof(selected);
            memcpy(out + written, name, length);
            written += length;
        }
    }
done:
    return result;
}
