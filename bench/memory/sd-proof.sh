#!/bin/sh
# Read only the new session's copies after the last timing run.
set -eu
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
case "${PWD##*/}" in a7bench.??????) ;; *) exit 51 ;; esac
archive="$root/${PWD##*/}.records"
test -d "$archive"
echo "archive=${archive##*/}"
sha256sum "${0##*/}"
count=0
bad=0
for path in "$archive"/*; do
    file=${path##*/}
    test -f "$file" && test -f "$path" || exit 52
    expected=$(sha256sum "$file")
    matched=0
    for attempt in 1 2 3 4 5; do
        actual=$(sha256sum "$path")
        if test "${actual%% *}" = "${expected%% *}"; then
            matched=1
            break
        fi
    done
    echo "stored file=$file sha256=${actual%% *} attempts=$attempt matched=$matched"
    count=$((count+1))
    if test "$matched" != 1; then bad=$((bad+1)); fi
done
echo "proof count=$count failed=$bad"
test "$bad" = 0
