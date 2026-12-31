#!/bin/sh
set -eu
cd /mnt/sd/workspace/qwen-a7
mkdir -p tune
trap 'rc=$?; echo "$rc" >tune/model-ab.status' EXIT
/tmp/a7-tune-check >tune/check-kernel.log 2>&1
run()
{
    "$1" --ctx 16 --new 2 --cache-mib 64 --tile-kib 512 --progress \
        --sums qwen2.5.a7q4.sums --fallback qwen2.5.a7q4 \
        qwen2.5.reference.a7q4 12522 5193
}
run /tmp/a7-qwen-table >tune/table.log 2>&1
run ./a7-qwen >tune/arithmetic.log 2>&1
