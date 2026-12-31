#!/bin/sh
# Independent 241/3 run. Retire the prompt and keep one vocabulary tile.
set -eu
test "$#" -eq 1
label=$1
test "$label" = cut || exit 2
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
test -r /sys/block/mmcblk0/stat && test -x ./new && test -f cut.ids || exit 5
echo "2bbef1ca571f7642a35d6a1ddb3361f2f4e034797a8135179c0a23c69a372805  cut.ids" | sha256sum -c -
echo "f93b896e6298e48f0bb131e6b431ed9b901eef39485a0785adea1a5e1ad52194  new" | sha256sum -c -
file="$label-new.txt"
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.$label.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum new cut.sh cut.ids >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
# The sole line of cut.ids is a pre-hashed vector of integer token IDs.
# shellcheck disable=SC2046
set -- $(cat cut.ids)
test "$#" -eq 241
set -- --profile --progress --new 3 --cold --fallback "$spare" "$model" "$@"
rc=0
echo "start new $(date -u +%s)"
{
    echo "case program=new epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
    echo "args $*"
    ./new "$@" || rc=$?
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
echo "handoff complete $label"
