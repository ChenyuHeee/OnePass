#!/bin/sh
# Run outside each timed process. Keep immutable, checked copies on exFAT.
set -eu
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
case "${PWD##*/}" in a7bench.??????) ;; *) exit 41 ;; esac
archive="$root/${PWD##*/}.records"
copy_once() {
    for src do
        case "$src" in *[!A-Za-z0-9._-]*|.*|'') exit 42 ;; esac
        dest=$archive/$src
        test -f "$src" && test ! -e "$dest" || exit 43
        cp "$src" "$dest"
        expected=$(sha256sum "$src")
        verified=0
        for attempt in 1 2 3; do
            actual=$(sha256sum "$dest")
            if test "${expected%% *}" = "${actual%% *}"; then
                verified=1
                break
            fi
        done
        test "$verified" = 1 || exit 44
    done
    sync
}

job=$1
shift
case "$job" in
    log)
        test "$#" = 1
        case "$1" in *.txt) copy_once "$1" ;; *) exit 45 ;; esac
        exit 0 ;;
    restart)
        # Unique directory anchored to the UART mktemp name, never reuse old data.
        grep -q ' /mnt/sd exfat rw,' /proc/mounts
        mkdir "$archive"
        copy_once runner save.sh board.sh suite.sh matched.sh system.sh deep.sh slots.sh
        echo "archive=${archive##*/}"
        sha256sum save.sh deep.sh slots.sh
        ;;
    core|extra|matched|sustain|deep|slots) test -d "$archive" ;;
    *) exit 46 ;;
esac

driver=$1
shift
case "$job/$driver" in
    restart/system.sh|core/suite.sh|extra/suite.sh|matched/matched.sh|sustain/matched.sh|deep/deep.sh) ;;
    slots/slots.sh) copy_once slot-probe ;;
    *) exit 47 ;;
esac
test ! -e "$archive/$job.rc" && test ! -e "$archive/$job.console" || exit 48
rc=0
sh "./$driver" "$job" "$@" || rc=$?
# uart.py supplies stdout redirected to this tmpfs file. Do not print after this point.
copy_once "$job.console"
printf '%s\n' "$rc" > "$archive/$job.rc"
sync
exit "$rc"
