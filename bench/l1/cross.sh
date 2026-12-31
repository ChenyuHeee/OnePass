#!/bin/sh
# Run sanitizer and RV32 checks with the cache-aware loop in an isolated tree.
set -eu
test "$#" -eq 2 || { echo "usage: sh bench/l1/cross.sh MODEL NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
prompt="$root/results/20261226/kv-index/raw/story/prompt.txt"
mkdir -p "$2/out/bin" "$2/out/raw"
dir=$(cd "$2" && pwd)
python3 -B "$root/bench/l1/assemble.py" "$dir/src"
cp "$root/onepass/main.c" "$dir/src/onepass/original.c"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$dir/src,target=/src,readonly" \
    --mount "type=bind,source=$prompt,target=/in/prompt.txt,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --mount "type=bind,source=$dir/out,target=/out" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu -o pipefail
        ulimit -c 0
        cd /src
        cc=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
        {
            gcc --version
            "$cc" --version
            qemu-riscv32 --version | sed -n "1s/^qemu-riscv32 version \([0-9]*\)\.\([0-9]*\)\.\([0-9]*\).*/qemu-riscv32 major=\1 minor=\2 patch=\3/p"
            sha256sum *.c *.h onepass/* /in/*
            flags=(-std=c11 -Wall -Wextra -Werror -ffp-contract=off -pthread -I. -Ionepass)
            sanitizer=(-g -O2 -fsanitize=address,undefined -fno-sanitize-recover=all)
            gcc "${flags[@]}" "${sanitizer[@]}" onepass/probe.c compact.c -lm -o /tmp/probe
            gcc "${flags[@]}" "${sanitizer[@]}" onepass/main.c onepass/plan.c stream.c compact.c -lm -o /tmp/window
            gcc "${flags[@]}" "${sanitizer[@]}" onepass/original.c onepass/plan.c stream.c compact.c -lm -o /tmp/original
            make -C onepass CC="$cc" OUT=/out/bin LDFLAGS="-static -s" all
            "$cc" "${flags[@]}" -O3 -static -s onepass/probe.c onepass/dot4.S compact.c -lm -o /out/bin/probe
            sha256sum /out/bin/*
        } >/out/raw/build.txt 2>&1
        tail -2 /out/raw/build.txt
        /tmp/probe >/out/raw/sanitize-probe.txt 2>&1
        qemu-riscv32 /out/bin/probe >/out/raw/qemu-probe.txt 2>&1
        tail -2 /out/raw/qemu-probe.txt
        cd /in
        read -ra ids < prompt.txt
        set -- --profile --new 2 model.a7q4c "${ids[@]}"
        {
            echo "args $*"
            qemu-riscv32 /out/bin/a7-qwen-onepass "$@"
            echo "exit rc=0"
        } >/out/raw/qemu-story.txt 2>&1
        grep "^TOKEN " /out/raw/qemu-story.txt
        # Five tokens exercise the four-token body and the scalar tail.
        for name in story tail; do
            if [[ $name == tail ]]; then
                set -- --profile --new 2 model.a7q4c "${ids[@]:0:5}"
            fi
            for program in original window; do
                {
                    echo "args $*"
                    "/tmp/$program" "$@"
                    echo "exit rc=0"
                } >"/out/raw/sanitize-$name-$program.txt" 2>&1
                grep "^TOKEN " "/out/raw/sanitize-$name-$program.txt"
            done
        done
    '
