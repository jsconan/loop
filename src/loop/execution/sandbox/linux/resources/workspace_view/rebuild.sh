#!/bin/sh
# Build the installed Linux helper on a release build machine.
set -eu
cd "$(dirname "$0")"
source_dir=$PWD
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
archive=$source_dir/libfuse-3.18.3.tar.gz
python3 - "$archive" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as archive:
    digest = hashlib.file_digest(archive, "sha256").hexdigest()
if digest != "bcd19582c5e30f7fe45dd86a5540e998590aa01903afc7ebcbeea6c8ac5421ee":
    raise SystemExit("The bundled libfuse archive differs from the upstream release.")
PY
mkdir "$work/fuse"
tar -xf "$archive" -C "$work/fuse" --strip-components=1
(cd "$work/fuse" && patch -p1 < "$source_dir/libfuse-cache-timeout.patch")
for target in x86_64:amd64 aarch64:arm64; do
    linux_arch=${target%:*}
    artifact=$work/view-${target#*:}
    cat > "$work/cross.ini" <<EOF
[binaries]
c = ['zig', 'cc', '-target', '$linux_arch-linux-musl', '-Wno-gnu-folding-constant']
ar = ['zig', 'ar']
[host_machine]
system = 'linux'
cpu_family = '$linux_arch'
cpu = '$linux_arch'
endian = 'little'
EOF
    meson setup "$work/build" "$work/fuse" --cross-file "$work/cross.ini" \
        --buildtype=release -Ddefault_library=static -Dexamples=false -Dtests=false \
        -Dutils=false -Duseroot=false -Denable-io-uring=false -Dinitscriptdir='' \
        -Dudevrulesdir=/tmp
    meson compile -C "$work/build"
    zig cc -target "$linux_arch-linux-musl" -std=c17 -O2 -Wall -Wextra -Werror \
        -DSYS_fchmodat2=452 -fstack-protector-strong -I "$work/fuse/include" \
        -I "$work/build" "$source_dir/view.c" "$source_dir/dispatch.c" \
        "$work/build/lib/libfuse3.a" -pthread -ldl -static -s -o "$artifact"
    rm -rf -- "$work/build"
done
mv -- "$work/view-amd64" "$work/view-arm64" "$source_dir/"
