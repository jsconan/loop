# Native Linux helpers

Run these commands from the repository root to rebuild and verify the amd64 and arm64 artifacts shipped with Loop.

```sh
make -C src/loop/execution/sandbox/linux/resources rebuild
make -C src/loop/execution/sandbox/linux/resources verify
make -C src/loop/execution/sandbox/linux/resources verify-source
```

Use `rebuild-workspace-view` or `rebuild-link-check` to rebuild just one helper for both architectures. Rebuilds use Zig, `file` and `shasum`. The workspace view also uses Meson, Ninja, `tar` and `patch`. `verify` checks the packaged ELF files and prints their SHA-256 digests. `verify-source` uses Zig 0.15.2 to rebuild all four files in scratch and compare them byte for byte with the packaged copies. Review intentional binary changes alongside their sources and run the affected Linux integration tests before packaging.

The [workspace view](workspace_view/README.md) runs as a standalone executable linked with musl and static libfuse. The [link verifier](link_check/README.md) is a glibc shared library the receiver uses to batch no-follow inode checks. The installer uses the packaged binaries for the host architecture.
