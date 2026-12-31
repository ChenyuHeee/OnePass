#!/bin/sh
# Real 64-token prompt, 65 KV positions. Same ELF and 64 MiB budget as matched.
set -eu
prefix=$1
shift
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
model=$root/qwen2.5.reference.a7q4c
spare=$root/qwen2.5.reference.a7q4
test -s "$model" && test -s "$model.sums" && test -s "$spare" && test -x ./runner
case ${A7_DEEP_TARGET:-board} in
    board)
        grep -q ' /mnt/sd exfat rw,' /proc/mounts
        settings="swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
        forward() { ./runner "$@"; } ;;
    qemu)
        settings=emulated=1
        forward() { qemu-riscv32 ./runner "$@"; } ;;
    *) exit 11 ;;
esac
# Once upon a time, there was a little girl named Lily who loved to play in the garden.
# One sunny morning, she found a tiny wooden box under the old apple tree. Inside it
# was a map with a red star beside the river. Lily packed a sandwich in her bag and
# set out to find the hidden treasure
prompt='12522 5193 264 882 11 1052 572 264 2632 3743 6941 47290 879 10245 311 1486
304 279 13551 13 3776 39698 6556 11 1340 1730 264 13673 22360 3745 1212 279
2310 23268 4916 13 27368 432 572 264 2415 448 264 2518 6774 29388 279 14796
13 47290 19375 264 27874 304 1059 8968 323 738 700 311 1477 279 8177 31626'
run() {
    tag=$1
    file="$prefix-$round-$tag.txt"
    test ! -e "$file" || exit 15
    case "$tag" in
        deep4) set -- --policy B4 --cache-mib 40 ;;
        deep6) set -- --policy B6 --cache-mib 64 --pool-kib 65536 ;;
        *) exit 18 ;;
    esac
    # The literal prompt consists only of unsigned token IDs.
    # shellcheck disable=SC2086
    set -- "$@" --profile --cold --ctx 1024 --new 2 --batch 8 --tile-kib 512 \
        --budget-mib 80 --fill eager --fallback "$spare" "$model" $prompt
    rc=0
    echo "start $tag $(date -u +%s)"
    {
        echo "case tag=$tag epoch=$(date -u +%s) $settings"
        echo "args $*"
        forward "$@" || rc=$?
        echo "exit rc=$rc epoch=$(date -u +%s)"
    } >"$file" 2>&1
    tail -n 2 "$file"
    sha256sum "$file"
    if test "$rc" != 0; then failed=1; echo "failed $tag $rc"; fi
}
failed=0
for round do
    case "$round" in
        h1|h3) jobs='deep4 deep6' ;;
        h2) jobs='deep6 deep4' ;;
        *) exit 12 ;;
    esac
    echo "begin $prefix-$round $(date -u +%s)"
    sha256sum runner "${0##*/}"
    for job in $jobs; do run "$job"; done
    echo "end $prefix-$round $(date -u +%s)"
done
exit "$failed"
