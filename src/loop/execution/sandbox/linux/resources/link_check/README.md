# Linux link verifier

The Linux receiver loads `link-check.so` from the authenticated native installation to verify hardlink evidence in batches. The library uses `lstat` to compare each path’s device, inode, mode, owner, group, link count, modification time and change time within the original preparation deadline. The receiver owns path classification and directory verification. If the library is unavailable or a batch cannot be confirmed, the receiver can verify paths individually and reconcile changed evidence within the same deadline.

## Rebuild

Run `make -C src/loop/execution/sandbox/linux/resources rebuild-link-check` from the repository root. This builds the amd64 and arm64 shared libraries for glibc 2.28. See the [native Linux build instructions](../README.md) for the toolchain and byte-for-byte source verification.
