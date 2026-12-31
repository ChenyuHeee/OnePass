#!/bin/sh
# Original mmap policy with its original batch of four and the shared story.
set -eu
test "$#" -eq 1
label=$1
test "$label" = initial || exit 2
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
test -r /sys/block/mmcblk0/stat && test -x ./b6 && test -f prompt.txt || exit 5
echo "5baa7ff16e4cef4ca0c57c5aaa25f570e2590cc16e06958f9027e76663fc5cf6  prompt.txt" | sha256sum -c -
echo "5d368c36bc5ffae081c6fcc8ca835e5f828ac025b8484df8a0d67a4d7432ae4a  b6" | sha256sum -c -
file="$label-b6.txt"
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.$label.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum b6 base.sh prompt.txt >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
# The sole line of prompt.txt is a pre-hashed vector of integer token IDs.
# shellcheck disable=SC2046
set -- $(cat prompt.txt)
test "$#" -eq 64
set -- --policy B0 --profile --cold --ctx 1024 --new 2 --batch 4 --fill eager \
    --cache-mib 64 --tile-kib 512 --budget-mib 80 --fallback "$spare" "$model" "$@"
rc=0
echo "start b6 $(date -u +%s)"
{
    echo "case program=b6 epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
    echo "args $*"
    ./b6 "$@" || rc=$?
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
echo "b6 complete $label"
