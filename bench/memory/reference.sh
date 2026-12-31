#!/bin/sh
# Rebuild the recorded pre-experiment sources without requiring the original Git history.
# Also compile the current runner twice under Linux to separate toolchain and policy changes.
set -eu
test "$#" = 2 || { echo "usage: $0 MODEL.a7q4c NEW_DIR" >&2; exit 2; }
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
test -s "$model" && test -s "$model.sums"
test ! -e "$2"
mkdir -p "$2/logs"
target=$(cd "$2" && pwd)
python3 -B bench/memory/legacy.py "$target/previous"
# Historical commit and tree for the nine byte-checked sources, not this checkout.
cp results/20261226/reference/source.txt "$target/logs/source.txt"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none \
    --mount "type=bind,source=$PWD,target=/src,readonly" \
    --mount "type=bind,source=$target/previous,target=/old,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$target/logs,target=/results" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        cd /in
        ulimit -c 0
        flags="-O3 -ffp-contract=off -Wall -Wextra -Werror"
        rv=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
        {
            "$rv" --version
            qemu-riscv32 --version
            getconf GNU_LIBC_VERSION
            make -C /old OUT=/tmp/rv CC="$rv" CFLAGS="$flags" LDFLAGS="-static -s" /tmp/rv/a7-qwen
            for cc in cc clang-19; do
                "$cc" --version
                make -C /src OUT=/tmp/$cc CC=$cc CFLAGS="$flags" /tmp/$cc/a7-qwen
            done
            sha256sum /tmp/*/a7-qwen model.a7q4c model.a7q4c.sums
        } >/results/build.txt 2>&1
        run() {
            name=$1
            shift
            rc=0
            {
                echo "args $*"
                "$@" || rc=$?
                echo "exit rc=$rc"
            } >"/results/$name.txt" 2>&1
            test "$rc" = 0
            sha256sum "/results/$name.txt" >>/results/outputs.sha256
            echo "$name verified exit zero"
        }
        opts=(--cache-mib 64 --tile-kib 512 --batch 4 --budget-mib 80 --ctx 32 --new 16)
        run old qemu-riscv32 /tmp/rv/a7-qwen "${opts[@]}" model.a7q4c 12522 5193
        for cc in cc clang-19; do
            run "$cc-b3" /tmp/$cc/a7-qwen --profile --policy B3 "${opts[@]}" model.a7q4c 12522 5193
            run "$cc-b6" /tmp/$cc/a7-qwen --profile --policy B6 --fill first --pool-kib 65536 \
                "${opts[@]}" model.a7q4c 12522 5193
        done
    '
