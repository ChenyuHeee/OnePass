#!/bin/sh
# Upload as slots.sh. Independent of the core B0-B6 runner and its records.
set -eu
prefix=$1
shift
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
model=$root/qwen2.5.reference.a7q4c
spare=$root/qwen2.5.reference.a7q4
test -s "$model" && test -s "$model.sums" && test -s "$spare" && test -x ./slot-probe
grep -q ' /mnt/sd exfat rw,' /proc/mounts
settings="swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
failed=0
for round do
    case "$round" in
        p1) jobs='left right prefetch alternate' ;;
        p2) jobs='right alternate left prefetch' ;;
        p3) jobs='alternate prefetch right left' ;;
        p4) jobs='prefetch left alternate right' ;;
        *) exit 12 ;;
    esac
    echo "begin $prefix-$round $(date -u +%s)"
    sha256sum slot-probe "${0##*/}"
    for mode in $jobs; do
        policy=B1
        if test "$mode" = prefetch; then policy=B2; fi
        file="$prefix-$round-$mode.txt"
        test ! -e "$file" || exit 15
        set -- --policy "$policy" --profile --cold --ctx 16 --new 3 --batch 4 --fill eager \
            --cache-mib 64 --tile-kib 512 --budget-mib 80 --fallback "$spare" "$model" 12522 5193
        rc=0
        echo "start $mode $(date -u +%s)"
        {
            echo "case tag=$policy epoch=$(date -u +%s) variant=$mode $settings"
            echo "args $*"
            A7_SLOT_MODE="$mode" ./slot-probe "$@" || rc=$?
            echo "exit rc=$rc epoch=$(date -u +%s)"
        } >"$file" 2>&1
        tail -n 2 "$file"
        sha256sum "$file"
        if test "$rc" != 0; then failed=1; echo "failed $mode $rc"; fi
    done
    echo "end $prefix-$round $(date -u +%s)"
done
exit "$failed"
