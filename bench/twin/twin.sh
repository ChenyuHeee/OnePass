#!/bin/sh
# One binary. No model on the micro path. The integrated run follows G and H decisions.
set -eu
test "$#" -ge 1 || exit 2
label=$1
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
test -x ./twin || exit 5
echo "d09170cd05fad06ba94145a0974e757ca2da13162b24f6b1bcb8ff3f85c1cba4  twin" | sha256sum -c -
case "$label" in
    micro)
        test "$#" -eq 1 || exit 2
        inputs="twin twin.sh"
        set -- --pair-probe
        ;;
    combined)
        test "$#" -eq 3 || exit 2
        reader=$2
        dot=$3
        case "$reader" in stock|direct) ;; *) exit 2 ;; esac
        case "$dot" in byte|word) ;; *) exit 2 ;; esac
        model="$root/qwen2.5.reference.a7q4c"
        spare="$root/qwen2.5.reference.a7q4"
        test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
        test -r /sys/block/mmcblk0/stat || exit 5
        echo "5baa7ff16e4cef4ca0c57c5aaa25f570e2590cc16e06958f9027e76663fc5cf6  prompt.txt" | sha256sum -c -
        inputs="twin twin.sh prompt.txt"
        set -- $(cat prompt.txt)
        test "$#" -eq 64
        set -- --profile --new 2 --reader "$reader" --dot "$dot" --cold --fallback "$spare" "$model" "$@"
        ;;
    *) exit 2 ;;
esac
file="$label-twin.txt"
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.$label.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum $inputs >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
rc=0
echo "start twin $(date -u +%s)"
{
    echo "case program=twin epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
    echo "args $*"
    ./twin "$@" || rc=$?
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
echo "twin complete $label"
