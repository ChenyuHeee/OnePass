#!/bin/sh
# Offline cross-build. No target or card writes. Host timings do not rank variants.
set -eu
test "$#" = 2 || exit 2
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
mkdir -p "$2/src" "$2/out/bin" "$2/out/raw"
dir=$(cd "$2" && pwd)
cp "$root/bench/storage/path.c" "$root/weights-check.h" "$root/model.h" "$dir/src/"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$dir/src,target=/src,readonly" \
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
            sha256sum *.c *.h /in/*
            "$cc" --version
            "$cc" -Wall -Wextra -Werror -std=c11 -O3 -static -s path.c -o /out/bin/path
            gcc -Wall -Wextra -Werror -std=c11 -O2 -fsanitize=address,undefined -fno-sanitize-recover=all path.c -o /tmp/path
            sha256sum /out/bin/path
        } >/out/raw/build.txt 2>&1
        tail -1 /out/raw/build.txt
        cd /in
        qemu-riscv32 /out/bin/path model.a7q4c model.a7q4c.sums >/out/raw/qemu.txt 2>&1
        /tmp/path model.a7q4c model.a7q4c.sums >/out/raw/sanitize.txt 2>&1
        tail -3 /out/raw/qemu.txt
    '
