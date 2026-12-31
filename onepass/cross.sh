#!/bin/sh
# Only the existing offline toolchain, code, compact input and this output directory.
set -eu
test "$#" = 2 || { echo "usage: $0 reference.a7q4c NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
prompt="$root/results/20261226/kv-index/raw/story/prompt.txt"
mkdir -p "$2/bin" "$2/record"
out=$(cd "$2" && pwd)
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
set --
for f in compact.c compact.h model.h kernel.h stream.c stream.h weights-check.h profile.h; do
    set -- "$@" --mount "type=bind,source=$root/$f,target=/src/$f,readonly"
done
docker run --rm --pull never --network none --cpus=1 "$@" \
    --mount "type=bind,source=$root/onepass,target=/src/onepass,readonly" \
    --mount "type=bind,source=$prompt,target=/in/prompt.txt,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --mount "type=bind,source=$out,target=/out" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu -o pipefail
        ulimit -c 0
        cd /src
        prefix=/build/output/host/bin/riscv32-buildroot-linux-musl
        cc=$prefix-gcc
        {
            "$cc" --version
            qemu-riscv32 --version
            sha256sum *.c *.h onepass/*.c onepass/*.h onepass/*.S onepass/Makefile onepass/cross.sh /in/*
            make -C onepass CC="$cc" OUT=/out/bin LDFLAGS="-static -s" all /out/bin/check
            "$cc" -I. -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -static \
                onepass/count.c onepass/dot4.S compact.c -lm -o /out/bin/count
            "$prefix-readelf" -A /out/bin/count
            sha256sum /out/bin/*
        } >/out/record/build.txt 2>&1 || { tail -24 /out/record/build.txt; exit 4; }
        qemu-riscv32 /out/bin/check >/out/record/check.txt 2>&1 || { tail /out/record/check.txt; exit 5; }
        "$prefix-nm" -n /out/bin/count | grep -E " (single_four|together_four|after_one|after_four|main)$" > /out/record/symbols.txt
        for width in 14 76; do
            qemu-riscv32 -one-insn-per-tb -d exec,nochain -D /tmp/run.trace /out/bin/count "$width" \
                > /out/record/count-$width.txt
            # Retain the complete ordered guest PC trace, without ephemeral host pointers.
            sed -nE "s@^Trace [0-9]+: [^ ]+ \[[0-9a-fA-F]+/([0-9a-fA-F]+)/.*@\1@p" /tmp/run.trace > /tmp/pcs
            test "$(wc -l </tmp/pcs)" = "$(grep -c "^Trace" /tmp/run.trace)"
            test "$(wc -l </tmp/pcs)" -gt 2000
            python3 -c "import bz2,sys;sys.stdout.buffer.write(bz2.compress(sys.stdin.buffer.read()))" \
                </tmp/pcs >"/out/record/rv32-$width.pc.bz2"
            cat /out/record/count-$width.txt
        done
        cd /in
        read -ra ids < prompt.txt
        set -- --profile --new 2 model.a7q4c "${ids[@]}"
        {
            echo "args $*"
            qemu-riscv32 /out/bin/a7-qwen-onepass "$@"
            echo "exit rc=0"
        } >/out/record/story.txt 2>&1
        tail -3 /out/record/story.txt
    '
