#!/bin/sh
# Independent decode experiment. Single executable, matched settings, reversal.
set -eu
test "$#" -eq 1 && test "$1" = sector || exit 2
case "$PWD" in /tmp/a7bench.??????) ;; *) exit 3 ;; esac
root=/mnt/sd/workspace/qwen-a7
grep -q ' /mnt/sd exfat rw,' /proc/mounts
model="$root/qwen2.5.reference.a7q4c"
spare="$root/qwen2.5.reference.a7q4"
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 4
test -r /sys/block/mmcblk0/stat && test -x ./sector || exit 5
echo "7ceb383855deca6380d05878c716609384da2cad693906b04abbf06c96168867  sector" | sha256sum -c -
for key in s1 f1 d1 d2 f2 s2; do test ! -e "sector-$key.txt" || exit 6; done
backup="$root/${PWD##*/}.sector.onepass"
mkdir "$backup"
echo "archive=${backup##*/}"
sha256sum sector sector.sh >"$backup/inputs.sha256"
cat "$backup/inputs.sha256"
sync
for key in s1 f1 d1 d2 f2 s2; do
    case "$key" in
        s*) mode=stock ;;
        f*) mode=framed ;;
        d*) mode=direct ;;
        *) exit 8 ;;
    esac
    file="sector-$key.txt"
    set -- --profile --new 4 --reader "$mode" --cold --fallback "$spare" "$model" 12522 5193
    rc=0
    echo "start $key $(date -u +%s)"
    {
        echo "case program=sector key=$key reader=$mode epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
        echo "args $*"
        ./sector "$@" || rc=$?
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
echo "sector complete sector"
