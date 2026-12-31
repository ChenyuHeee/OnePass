#!/bin/sh
# Run E with the G and H choices only if the two-row probe fails its two-order gate.
set -eu
test "$#" -eq 3
label=$1
test "$label" = single || exit 2
reader=$2
dot=$3
case "$reader" in stock|direct) ;; *) exit 2 ;; esac
case "$dot" in byte|word) ;; *) exit 2 ;; esac
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
test -r /sys/block/mmcblk0/stat && test -x ./word && test -f prompt.txt || exit 5
echo "5baa7ff16e4cef4ca0c57c5aaa25f570e2590cc16e06958f9027e76663fc5cf6  prompt.txt" | sha256sum -c -
echo "e2a5119b8bf349b79f2e7df8ca872fdd2740b73ca14400248137d29bebda4038  word" | sha256sum -c -
file="$label-word.txt"
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.$label.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum word single.sh prompt.txt >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
# The sole line of prompt.txt is a pre-hashed vector of integer token IDs.
# shellcheck disable=SC2046
set -- $(cat prompt.txt)
test "$#" -eq 64
set -- --profile --new 2 --reader "$reader" --dot "$dot" --cold --fallback "$spare" "$model" "$@"
rc=0
echo "start word $(date -u +%s)"
{
    echo "case program=word epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
    echo "args $*"
    ./word "$@" || rc=$?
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
echo "word complete $label"
