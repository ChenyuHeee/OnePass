#!/bin/sh
# F. Same 64 input IDs and flags as E. One exploratory engineering run.
set -eu
test "$#" -eq 1
label=$1
test "$label" = rowfit || exit 2
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
test -r /sys/block/mmcblk0/stat && test -x ./row && test -f prompt.txt || exit 5
echo "5baa7ff16e4cef4ca0c57c5aaa25f570e2590cc16e06958f9027e76663fc5cf6  prompt.txt" | sha256sum -c -
echo "8c0896d8952fec8b68a682e7cb12e86e22f9cb5fb97f8d7cba300c6eb86bbfa8  row" | sha256sum -c -
file="$label-row.txt"
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.$label.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum row row.sh prompt.txt >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
# The sole line of prompt.txt is a pre-hashed vector of integer token IDs.
# shellcheck disable=SC2046
set -- $(cat prompt.txt)
test "$#" -eq 64
set -- --profile --new 2 --cold --fallback "$spare" "$model" "$@"
rc=0
echo "start row $(date -u +%s)"
{
    echo "case program=row epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
    echo "args $*"
    ./row "$@" || rc=$?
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
echo "row complete $label"
