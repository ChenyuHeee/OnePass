#!/bin/sh
# From the qwen-a7 root. The lab toolchain is mounted read-only.
set -eu
out=${1:-build/rv32}
mkdir -p "$out"
out=$(cd "$out" && pwd)
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none \
    --mount "type=bind,source=$PWD,target=/src,readonly" \
    --mount "type=bind,source=$out,target=/out" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        cc=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
        "$cc" --version
        make -B -C /src -j2 OUT=/out CC="$cc" \
            CFLAGS="-O3 -ffp-contract=off -Wall -Wextra -Werror" \
            LDFLAGS="-static -s" /out/a7-qwen /out/check-kernel
        sha256sum /out/a7-qwen /out/check-kernel
    '
