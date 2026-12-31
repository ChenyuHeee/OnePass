#!/bin/sh
# Use pages (address control), early or late (story), or longer (241/3) exactly once.
set -eu
test "$#" -eq 1 || exit 2
label=$1
case "$label" in pages|early|late|longer) ;; *) exit 2 ;; esac
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
if test "$label" = pages; then
    program=pages
    test -x ./pages
    echo "35d15b28ad96ade1d3acc9d55e06711b04bca88c00f47623bc95fdc782123483  pages" | sha256sum -c -
    inputs="pages lanes.sh"
    set --
else
    program=lanes
    model="$root/qwen2.5.reference.a7q4c"
    spare="$root/qwen2.5.reference.a7q4"
    test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
    test -r /sys/block/mmcblk0/stat && test -x ./lanes || exit 5
    echo "365e761f0001a6c516f895670269ffa334f92277a34711ed8877158630cb38ad  lanes" | sha256sum -c -
    if test "$label" = longer; then
        echo "2bbef1ca571f7642a35d6a1ddb3361f2f4e034797a8135179c0a23c69a372805  cut.ids" | sha256sum -c -
        inputs="lanes lanes.sh cut.ids"
        set -- $(cat cut.ids)
        test "$#" -eq 241
        set -- --profile --progress --new 3 --cold --fallback "$spare" "$model" "$@"
    else
        echo "5baa7ff16e4cef4ca0c57c5aaa25f570e2590cc16e06958f9027e76663fc5cf6  prompt.txt" | sha256sum -c -
        inputs="lanes lanes.sh prompt.txt"
        set -- $(cat prompt.txt)
        test "$#" -eq 64
        set -- --profile --new 2 --cold --fallback "$spare" "$model" "$@"
    fi
fi
file="$label-$program.txt"
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.$label.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum $inputs >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
rc=0
echo "start $program $(date -u +%s)"
{
    echo "case program=$program epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
    if test "$#" -gt 0; then echo "args $*"; fi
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
echo "lanes complete $label"
