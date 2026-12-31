#!/bin/sh
# From the qwen-a7 root. Exercise the exact statically linked board ELF on Linux/QEMU.
set -eu
test "$#" = 3 || { echo "usage: $0 RV32_RUNNER MODEL.a7q4c NEW_DIR" >&2; exit 2; }
absolute() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
test -x "$1" && test -s "$2" && test -s "$2.sums"
test ! -e "$3"
mkdir -p "$3"
target=$(cd "$3" && pwd)
: "${A7_IMAGE:=a7-build:local}"
docker run --rm --pull never --network none \
    --mount "type=bind,source=$(absolute "$1"),target=/in/a7-qwen,readonly" \
    --mount "type=bind,source=$(absolute "$2"),target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$(absolute "$2.sums"),target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$target,target=/results" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu
        cd /in
        ulimit -c 0
        { qemu-riscv32 --version
          readelf -A a7-qwen
          sha256sum a7-qwen model.a7q4c model.a7q4c.sums
        } >/results/environment.txt
        run() {
            tag=$1
            shift
            echo "Running $tag"
            rc=0
            {
                echo "args $*"
                qemu-riscv32 ./a7-qwen "$@" || rc=$?
                echo "exit rc=$rc"
            } >"/results/$tag.txt" 2>&1
            test "$rc" = 0
            tail -2 "/results/$tag.txt"
            sha256sum "/results/$tag.txt" >>/results/outputs.sha256
        }
        opts=(--profile --tile-kib 512 --budget-mib 80 --cache-mib 64)
        input=(12522 5193 264 882 11 1052 572 264)
        run seq1 "${opts[@]}" --policy B1 --ctx 32 --batch 4 --new 16 model.a7q4c 12522 5193
        run wide4 --profile --tile-kib 512 --budget-mib 80 --cache-mib 40 --policy B4 --ctx 1024 \
            --batch 8 --new 2 model.a7q4c "${input[@]}" 2632 3743 6941 47290 879 10245 311 1486
        run long4 "${opts[@]}" --policy B3 --ctx 16 --batch 4 --new 2 model.a7q4c "${input[@]}"
        run seq6first "${opts[@]}" --policy B6 --ctx 32 --batch 4 --new 16 --pool-kib 65536 \
            --fill first model.a7q4c 12522 5193
    '
