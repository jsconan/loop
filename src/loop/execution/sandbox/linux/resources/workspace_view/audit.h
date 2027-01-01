#ifndef LOOP_WORKSPACE_VIEW_AUDIT_H
#define LOOP_WORKSPACE_VIEW_AUDIT_H

#include <stdint.h>

struct audit_scope {
    char namespace_name[135];
    char group_hash[49];
    uint64_t started_ms;
};

int open_denial_audit(struct audit_scope *scope);
_Noreturn void serve_denial_audit(int source, int channel, const struct audit_scope *scope);

#endif
