#!/bin/sh
# SD path diagnostic. Read only model and sums. Archive after the timed section.
set -eu
test "$#" -eq 1 && test "$1" = storage || exit 2
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
test -x ./path && test -s "$model" && test -s "$model.sums" || exit 4
test -r /sys/block/mmcblk0/stat || exit 5
echo "5f6465d2ff8a60edb548c3a01077d12dacd5efd4961718d3365916adf83bf38b  path" | sha256sum -c -
file=storage-path.txt
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.storage.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum path storage.sh >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
rc=0
echo "start path $(date -u +%s)"
{
    echo "case program=path epoch=$(date -u +%s)"
    for key in logical_block_size physical_block_size minimum_io_size optimal_io_size max_hw_sectors_kb max_sectors_kb max_segments max_segment_size read_ahead_kb; do
        item=/sys/block/mmcblk0/queue/$key
        if test -r "$item"; then echo "queue key=$key value=$(cat "$item")"; fi
    done
    if test -r /sys/block/mmcblk0/mmcblk0p1/start; then
        echo "partition start_sectors=$(cat /sys/block/mmcblk0/mmcblk0p1/start)"
    fi
    if test -r /sys/kernel/debug/mmc0/ios; then
        echo mmc_ios_begin
        grep -E '^(clock:|actual clock:|bus width:|timing spec:)' /sys/kernel/debug/mmc0/ios || :
        echo mmc_ios_end
    fi
    ./path "$model" "$model.sums" || rc=$?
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
echo "storage complete storage"
