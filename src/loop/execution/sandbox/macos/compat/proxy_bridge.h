#ifndef LOOP_MACOS_PROXY_BRIDGE_H
#define LOOP_MACOS_PROXY_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <sys/un.h>

/* Resolve a fixed relative asset path in the attempt's protected runtime directory. */
bool loop_asset_path(char *path, size_t capacity, const char *relative);

/* Report whether the backend provided the compatible HTTP transport to this process. */
bool loop_has_http_proxy(void);

/* Resolve the exact Unix endpoint beside the loaded library. */
bool loop_broker_address(struct sockaddr_un *endpoint);

#endif
