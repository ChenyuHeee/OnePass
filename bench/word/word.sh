#!/bin/sh
# Fixed card-reader choice, one binary, adjacent-byte and word loads in reversed orders.
set -eu
test "$#" -eq 2 && test "$1" = word || exit 2
reader=$2
case "$reader" in stock|direct) ;; *) exit 2 ;; esac
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
test -r /sys/block/mmcblk0/stat && test -x ./word || exit 5
echo "e2a5119b8bf349b79f2e7df8ca872fdd2740b73ca14400248137d29bebda4038  word" | sha256sum -c -
for key in b1 w1 w2 b2; do test ! -e "word-$key.txt" || exit 6; done
backup="$root/${PWD##*/}.word.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum word word.sh >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
for key in b1 w1 w2 b2; do
    case "$key" in
        b*) dot=byte ;;
        w*) dot=word ;;
        *) exit 8 ;;
    esac
    file="word-$key.txt"
    set -- --profile --new 4 --dot "$dot" --reader "$reader" --cold --fallback "$spare" "$model" 12522 5193
    rc=0
    echo "start $key $(date -u +%s)"
    {
        echo "case program=word key=$key reader=$reader dot=$dot epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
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
done
echo "word complete word"
