#!/bin/sh
# Rebuild B with the release flags and C with only ONEPASS_SCALAR changed.
set -eu
test "$#" = 2 || { echo "usage: sh bench/onboard/build-control.sh MODEL NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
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
            qemu-riscv32 --version | sed -n "1s/^qemu-riscv32 version \([0-9]*\)\.\([0-9]*\)\.\([0-9]*\).*/qemu-riscv32 major=\1 minor=\2 patch=\3/p"
            sha256sum *.c *.h onepass/main.c onepass/plan.c onepass/*.h onepass/*.S onepass/Makefile /in/*
            make -C onepass CC="$cc" OUT=/out/bin LDFLAGS="-static -s" all /out/bin/scalar
            "$prefix-readelf" -A /out/bin/scalar
            sha256sum /out/bin/*
            echo "f93b896e6298e48f0bb131e6b431ed9b901eef39485a0785adea1a5e1ad52194  /out/bin/a7-qwen-onepass" | sha256sum -c -
        } >/out/record/build.txt 2>&1 || { tail -24 /out/record/build.txt; exit 4; }
        tail -3 /out/record/build.txt
        cd /in
        read -ra ids < prompt.txt
        set -- --profile --new 2 model.a7q4c "${ids[@]}"
        {
            echo "args $*"
            qemu-riscv32 /out/bin/scalar "$@"
            echo "exit rc=0"
        } >/out/record/story.txt 2>&1
        grep -E "^TOKEN |^exit " /out/record/story.txt
    '
