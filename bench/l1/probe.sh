#!/bin/sh
# Time three in-memory loops on the A7. No model, no SD read in the timed section.
set -eu
test "$#" -eq 1 && test "$1" = probe || exit 2
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
test -x ./dots || exit 4
echo "8b616acb26075a04691721ff7477fa57f1d1b90e2d70ec446777e24d8310c8d4  dots" | sha256sum -c -
file=probe-dots.txt
test ! -e "$file" || exit 6
backup="$root/${PWD##*/}.probe.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum dots probe.sh >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
rc=0
echo "start dots $(date -u +%s)"
{
    echo "case program=dots epoch=$(date -u +%s)"
    ./dots || rc=$?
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
echo "probe complete probe"
