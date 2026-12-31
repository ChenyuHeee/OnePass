#!/bin/sh
# A single matched comparison. Run in an isolated a7bench directory via uart.py.
# Two deliberate choices: cache on first use, preserve each finished run on SD.
set -eu
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
label=${1:-}
order=${2:-}
case "$label" in ''|.*|*[!a-zA-Z0-9._-]*) exit 2 ;; esac
case "$order" in ab) programs="b6 new" ;; ba) programs="new b6" ;; *) exit 3 ;; esac
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
dry=${3:-}
test "$#" -eq 2 || { test "$#" -eq 3 && test "$dry" = preview; } || exit 4
case "$dry" in ''|preview) ;; *) exit 5 ;; esac
prompt='12522 5193 264 882 11 1052 572 264 2632 3743 6941 47290 879 10245 311 1486
304 279 13551 13 3776 39698 6556 11 1340 1730 264 13673 22360 3745 1212 279
2310 23268 4916 13 27368 432 572 264 2415 448 264 2518 6774 29388 279 14796
13 47290 19375 264 27874 304 1059 8968 323 738 700 311 1477 279 8177 31626'
if [ -z "$dry" ]; then
    case "$PWD" in /tmp/a7bench.??????) ;; *) exit 6 ;; esac
    test -x ./b6 && test -x ./new && test -f ./board.sh || exit 7
    grep -q ' /mnt/sd exfat rw,' /proc/mounts
    test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 8
    test -r /sys/block/mmcblk0/stat
    test ! -e "$label-b6.txt" && test ! -e "$label-new.txt" || exit 9
    backup="$root/${PWD##*/}.$label.onepass"
    mkdir "$backup"
    echo "archive=${backup##*/}"
    sha256sum b6 new board.sh >"$backup/inputs.sha256"
    cat "$backup/inputs.sha256"
    sync
fi
for program in $programs; do
    case "$program" in
        b6) set -- --ctx 1024 --policy B6 --fill first --batch 8 --pool-kib 65536 \
                  --cache-mib 64 --tile-kib 512 --budget-mib 80 ;;
        new) set -- ;;
    esac
    # prompt is a fixed list of decimal token IDs
    # shellcheck disable=SC2086
    set -- "$@" --profile --new 2 --cold --fallback "$spare" "$model" $prompt
    if [ "$dry" = preview ]; then
        printf '%s %s\n' "$program" "$*"
        continue
    fi
    file="$label-$program.txt"
    rc=0
    echo "start $program $(date -u +%s)"
    {
        echo "case program=$program epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
        echo "args $*"
        "./$program" "$@" || rc=$?
        echo "exit rc=$rc epoch=$(date -u +%s)"
    } >"$file" 2>&1
    tail -n 2 "$file"
    sha256sum "$file"
    cp "$file" "$backup/$file"
    sync
    local_sum=$(sha256sum "$file")
    card_sum=$(sha256sum "$backup/$file")
    [ "${local_sum%% *}" = "${card_sum%% *}" ] || exit 10
    [ "$rc" -eq 0 ] || exit "$rc"
done
if [ -z "$dry" ]; then
    echo "pair complete $label $order"
fi
