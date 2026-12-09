# Invoked by the reviewed sudo command under a clean environment. Standard input
# was opened by the ordinary app. The privileged process opens no caller path.
set -eu
umask 077

refuse() {
    printf '%s\n' '{"errors":["Protected Python bootstrap authority or reviewed input differs."]}'
    exit 1
}

[ "$#" -eq 13 ] || refuse
[ "$(/usr/bin/id -u)" = 0 ] || refuse
read -r inside outside count < /proc/self/uid_map
[ "$inside:$outside:$count" = 0:0:4294967295 ] || refuse

python=$1
python_digest=$2
python_size=$3
library_digest=$4
library_size=$5
input_digest=$6
input_size=$7
loader=$8
shift 8

check_digest() {
    result=$(/usr/bin/sha256sum -- "$1") || refuse
    [ "${result%% *}" = "$2" ] || refuse
}

read_frame() {
    case "$2" in ''|*[!0-9]*) refuse ;; esac
    [ "$2" -gt 0 ] && [ "$2" -le "$4" ] || refuse
    /usr/bin/head -c "$2" > "$1" || refuse
    [ "$(/usr/bin/wc -c < "$1")" -eq "$2" ] || refuse
    check_digest "$1" "$3"
}

stage=$(/usr/bin/mktemp -d /usr/local/.loop-python-setup.XXXXXXXX) || refuse
trap '/usr/bin/rm -rf -- "$stage"' EXIT
trap 'exit 1' HUP INT TERM
if [ "$python" = - ]; then
    prefix=$stage/receiver-python
    /usr/bin/mkdir -p "$prefix/bin" "$prefix/lib/python3.14/lib-dynload"
    python=$prefix/bin/python3.14
    read_frame "$python" "$python_size" "$python_digest" 33554432
    read_frame "$prefix/lib/python314.zip" "$library_size" "$library_digest" 12582912
    /usr/bin/chmod 500 "$python"
else
    # System mode uses a protected, canonical binary already qualified by the app.
    case "$python" in /usr/bin/*|/bin/*) ;; *) refuse ;; esac
    [ "$python_size:$library_size" = 0:0 ] || refuse
    check_digest "$python" "$python_digest"
fi
read_frame "$stage/input.json" "$input_size" "$input_digest" 35651584
/usr/bin/head -c 1 > "$stage/end" || refuse
[ ! -s "$stage/end" ] || refuse
"$python" -I -S -B -c "$loader" "$stage/input.json" "$input_digest" "$@" < /dev/null
