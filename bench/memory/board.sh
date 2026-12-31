#!/bin/sh
# Invoked through uart.py in a fresh /tmp directory on the target.
# All logs live in tmpfs. The only large new SD file is a versioned B5 sidecar.
set -eu
label=$1
shift
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
model=$root/qwen2.5.reference.a7q4c
spare=$root/qwen2.5.reference.a7q4
side=$root/${PWD##*/}.a7layout
test -s "$model" && test -s "$model.sums" && test -s "$spare" || exit 10
test -x ./runner || exit 11
grep -q ' /mnt/sd exfat rw,' /proc/mounts || exit 12
echo "begin $label $(date -u +%s)"
sha256sum runner
echo "layout=${side##*/}"
if [ "$1" = prepare ]; then
    test ! -e "$side" || exit 13
    ./runner --policy B5 --make-layout "$side" --cold --cache-mib 64 --ctx 16 \
        --tile-kib 512 --budget-mib 80 "$model"
    echo "prepared $(date -u +%s)"
    exit 0
fi

run() {
    tag=$1
    policy=$2
    ctx=$3
    new=$4
    batch=$5
    fill=$6
    shift 6
    log="$label-$tag.txt"
    test ! -e "$log" || exit 15
    echo "start $tag $(date -u +%s)"
    case "$policy" in
        B5) test -s "$side" || exit 14; set -- --layout "$side" "$@" ;;
    esac
    # Optional arguments must precede the model. The prompt is fixed per workload.
    set -- --policy "$policy" --profile --cold --ctx "$ctx" --new "$new" --batch "$batch" \
        --fill "$fill" --cache-mib 64 --tile-kib 512 --budget-mib 80 "$@" --fallback "$spare" "$model"
    case "$tag" in
        long*) set -- "$@" 12522 5193 264 882 11 1052 572 264 ;;
        *)     set -- "$@" 12522 5193 ;;
    esac
    rc=0
    {
        echo "case tag=$tag epoch=$(date -u +%s) swappiness=$(cat /proc/sys/vm/swappiness) readahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
        echo "args $*"
        ./runner "$@" || rc=$?
        echo "exit rc=$rc epoch=$(date -u +%s)"
    } >"$log" 2>&1
    tail -n 2 "$log"
    sha256sum "$log"
    if [ "$rc" -ne 0 ]; then
        echo "failed $tag $rc"
        any_failure=1
    fi
}

any_failure=0
for job do
    case "$job" in
        B[0-6]) run "$job" "$job" 16 3 4 eager ;;
        first) run first B3 16 3 4 first ;;
        chunk) run chunk B3 16 3 4 chunk ;;
        long4) run long4 B3 16 2 4 eager ;;
        long8) run long8 B3 16 2 8 eager ;;
        long6) run long6 B6 1024 2 4 eager --pool-kib 65400 ;;
        long6first) run long6first B6 1024 2 4 first --pool-kib 65400 ;;
        *) echo "unknown job $job" >&2; exit 18 ;;
    esac
done
echo "end $label $(date -u +%s)"
exit "$any_failure"
