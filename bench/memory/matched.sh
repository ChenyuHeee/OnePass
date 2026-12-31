#!/bin/sh
# w1..w3 hold the combined weight/KV budget constant during a longer prefill.
# d1..d4 compare 15 real decode steps following the two-token core prompt.
set -eu
prefix=$1
shift
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
model=$root/qwen2.5.reference.a7q4c
spare=$root/qwen2.5.reference.a7q4
test -s "$model" && test -s "$model.sums" && test -s "$spare" && test -x runner
case ${A7_MATCHED_HOST:-0} in
    0)
        cold=--cold
        grep -q ' /mnt/sd exfat rw,' /proc/mounts
        settings="swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
        checksum() { sha256sum "$@"; }
        ;;
    1)
        cold=
        settings=host=1
        checksum() { shasum -a 256 "$@"; }
        ;;
    *) exit 11 ;;
esac
run() {
    tag=$1
    file=$prefix-$round-$tag.txt
    test ! -e "$file" || exit 15
    ctx=1024 new=2 batch=8 fill=eager
    prompt="12522 5193 264 882 11 1052 572 264 2632 3743 6941 47290 879 10245 311 1486"
    case "$tag" in
        wide4)  set -- --policy B4 --cache-mib 40 ;;
        wide6c) set -- --policy B6 --cache-mib 40 --pool-kib 65536 ;;
        wide6)  set -- --policy B6 --cache-mib 64 --pool-kib 65536 ;;
        seq2|seq3|seq4first|seq6first)
            ctx=32 new=16 batch=4 prompt="12522 5193"
            case "$tag" in
                seq2) set -- --policy B2 --cache-mib 64 ;;
                seq3) set -- --policy B3 --cache-mib 64 ;;
                seq4first) set -- --policy B4 --cache-mib 64; fill=first ;;
                seq6first) set -- --policy B6 --cache-mib 64 --pool-kib 65536; fill=first ;;
            esac ;;
        *) exit 18 ;;
    esac
    # shellcheck disable=SC2086
    set -- "$@" --profile $cold --ctx "$ctx" --new "$new" --batch "$batch" --tile-kib 512 \
        --budget-mib 80 --fill "$fill" --fallback "$spare" "$model" $prompt
    rc=0
    echo "start $tag $(date -u +%s)"
    {
        echo "case tag=$tag epoch=$(date -u +%s) $settings"
        echo "args $*"
        ./runner "$@" || rc=$?
        echo "exit rc=$rc epoch=$(date -u +%s)"
    } >"$file" 2>&1
    tail -n 2 "$file"
    checksum "$file"
    if [ "$rc" -ne 0 ]; then
        failed=1
        echo "failed $tag $rc"
    fi
}
failed=0
for round do
    case "$round" in
        w1) jobs='wide4 wide6c wide6' ;;
        w2) jobs='wide6c wide6 wide4' ;;
        w3) jobs='wide6 wide4 wide6c' ;;
        d1) jobs='seq3 seq2 seq6first seq4first' ;;
        d2) jobs='seq2 seq4first seq3 seq6first' ;;
        d3) jobs='seq4first seq6first seq2 seq3' ;;
        d4) jobs='seq6first seq3 seq4first seq2' ;;
        *) exit 12 ;;
    esac
    echo "begin $prefix-$round $(date -u +%s)"
    checksum runner
    for job in $jobs; do run "$job"; done
    echo "end $prefix-$round $(date -u +%s)"
done
exit "$failed"
