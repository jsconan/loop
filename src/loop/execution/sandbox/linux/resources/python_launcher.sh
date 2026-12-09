# The reviewed generation sets root and python before this fixed body. The
# manifest authenticates the managed executable and library before code runs.
verify_runtime() (
    cd "$1"
    /usr/bin/sha256sum --strict --status -c "$checksum_file"
)

if [ -n "$checksum_file" ]; then
    verify_runtime "$root"
fi

case "$1" in
    receiver) entry=loop_receiver.py ;;
    boot) entry=loop_boot.py ;;
    uninstall) entry=loop_uninstall.py ;;
    *) exit 64 ;;
esac
shift

entry=$root/$entry
guard='import sys
if sys.version_info < (3, 14):
    raise SystemExit("Loop native execution requires Python 3.14 or later.")
from runpy import run_path
sys.argv = sys.argv[1:]
run_path(sys.argv[0], run_name="__main__")'

# The retained uninstaller can retire its own generation while its verified
# interpreter and standard library remain available from private root scratch.
if [ "$entry" = "$root/loop_uninstall.py" ] && [ -n "$checksum_file" ]; then
    [ "$(/usr/bin/id -u)" = 0 ] || exit 77
    umask 077
    stage=$(/usr/bin/mktemp -d "${root%/*}/.loop-python-uninstall.XXXXXXXX")
    trap '/usr/bin/rm -rf -- "$stage"' EXIT
    trap 'exit 1' HUP INT TERM
    prefix=$stage/receiver-python
    /usr/bin/mkdir -p "$prefix/bin" "$prefix/lib/python3.14/lib-dynload"
    /usr/bin/cp -- "$python" "$prefix/bin/python3.14"
    /usr/bin/cp -- "$root/receiver-python/lib/python314.zip" "$prefix/lib/python314.zip"
    verify_runtime "$stage"
    "$prefix/bin/python3.14" -I -S -B -c "$guard" "$entry" "$@"
else
    exec "$python" -I -S -B -c "$guard" "$entry" "$@"
fi
