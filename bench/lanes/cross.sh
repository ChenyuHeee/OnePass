#!/bin/sh
# Build E plus the fixed-address page experiment. No writes to baseline sources or inputs.
set -eu
test "$#" = 2 || { echo "usage: sh bench/lanes/cross.sh MODEL NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
story="$root/results/20261226/kv-index/raw/story/prompt.txt"
cut="$root/results/20261230-handoff/raw/rv32/cut.ids"
mkdir -p "$2/out/bin" "$2/out/raw"
dir=$(cd "$2" && pwd)
python3 -B "$root/bench/lanes/materialize.py" "$dir/src"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$dir/src,target=/src,readonly" \
    --mount "type=bind,source=$story,target=/in/prompt.txt,readonly" \
    --mount "type=bind,source=$cut,target=/in/cut.ids,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --mount "type=bind,source=$dir/out,target=/out" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu -o pipefail
        ulimit -c 0
        cd /src
        prefix=/build/output/host/bin/riscv32-buildroot-linux-musl
        cc=$prefix-gcc
        {
            gcc --version
            "$cc" --version
            qemu-riscv32 --version | sed -n "1s/^qemu-riscv32 version \([0-9]*\)\.\([0-9]*\)\.\([0-9]*\).*/qemu-riscv32 major=\1 minor=\2 patch=\3/p"
            sha256sum *.c *.h repeat.S onepass/* /in/*
            flags=(-std=c11 -Wall -Wextra -Werror -ffp-contract=off -pthread -I. -Ionepass)
            sanitize=(-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all)
            gcc "${flags[@]}" "${sanitize[@]}" onepass/main.c onepass/plan.c stream.c compact.c -lm -o /tmp/engine
            gcc "${flags[@]}" "${sanitize[@]}" onepass/check.c onepass/plan.c stream.c compact.c -lm -o /tmp/check
            make -C onepass CC="$cc" OUT=/out/bin LDFLAGS="-static -s" all /out/bin/check
            "$cc" "${flags[@]}" -O3 -static pages.c repeat.S -o /tmp/pages
            "$prefix-objdump" -d --disassemble=repeat_group /tmp/pages >/out/raw/repeat.asm
            "$prefix-strip" /tmp/pages -o /out/bin/pages
            sha256sum /out/bin/*
        } >/out/raw/build.txt 2>&1
        tail -3 /out/raw/build.txt
        /tmp/check >/out/raw/sanitize-check.txt 2>&1
        for test in pages check; do
            qemu-riscv32 /out/bin/$test >/out/raw/qemu-$test.txt 2>&1
            tail -2 /out/raw/qemu-$test.txt
        done
        cd /in
        for name in story cut; do
            if [[ $name == story ]]; then read -ra ids <prompt.txt; g=2
            else read -ra ids <cut.ids; g=3; fi
            set -- --profile --new "$g" model.a7q4c "${ids[@]}"
            {
                echo "args $*"
                qemu-riscv32 /out/bin/a7-qwen-onepass "$@"
                echo "exit rc=0"
            } >"/out/raw/qemu-$name.txt" 2>&1
            grep "^TOKEN " "/out/raw/qemu-$name.txt"
        done
        read -ra ids <prompt.txt
        for name in story tail; do
            n=64
            if [[ $name == tail ]]; then n=5; fi
            set -- --profile --new 2 model.a7q4c "${ids[@]:0:n}"
            {
                echo "args $*"
                /tmp/engine "$@"
                echo "exit rc=0"
            } >"/out/raw/sanitize-$name.txt" 2>&1
            grep "^TOKEN " "/out/raw/sanitize-$name.txt"
        done
    '
