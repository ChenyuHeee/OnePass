#!/bin/sh
# From the qwen-a7 root. Use local tools, no network or writable model mount.
set -eu
test "$#" = 3 || { echo "usage: $0 compact fallback fresh-directory" >&2; exit 2; }
test -s "$1" && test -s "$1.sums" && test -s "$2" && test ! -e "$3"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
absolute() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
mkdir -p "$3"/raw "$3"/bin "$3"/src
cp run.c stream.c layout.c compact.c compact.h kernel.h model.h profile.h stream.h weights-check.h "$3/src/"
for item in micro.c board.sh loops.py build.sh shadow.h; do cp "bench/kv/$item" "$3/src/"; done
python3 bench/kv/loops.py "$3/src/loops.h"
out=$(cd "$3" && pwd)
docker run --rm --pull never --network none \
    --mount "type=bind,source=$out/src,target=/src,readonly" \
    --mount "type=bind,source=$out/bin,target=/binout" \
    --mount "type=bind,source=$out/raw,target=/logs" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --mount "type=bind,source=$(absolute "$1"),target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$(absolute "$1.sums"),target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$(absolute "$2"),target=/in/model.a7q4,readonly" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -euo pipefail
        cd /src
        cross=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
        common=(-std=c11 -ffp-contract=off -Wall -Wextra -Werror -ffunction-sections -fdata-sections
                -Wl,--gc-sections -pthread micro.c stream.c layout.c compact.c -lm)
        {
            "$cross" --version
            cc --version
            sha256sum *.c *.h *.py *.sh /in/model.*
            set -x
            "$cross" -O3 -static -s "${common[@]}" -o /binout/kv-kernel
            cc -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
               "${common[@]}" -o /tmp/kv-check
            set +x
            sha256sum /binout/kv-kernel /tmp/kv-check
        } >/logs/build.txt 2>&1
        for kind in asan rv32; do
            if [[ $kind == asan ]]; then cmd=(/tmp/kv-check)
            else cmd=(qemu-riscv32 /binout/kv-kernel); fi
            "${cmd[@]}" /in/model.a7q4c /in/model.a7q4c.sums /in/model.a7q4 >"/logs/$kind.txt" 2>&1
            tail -1 "/logs/$kind.txt"
        done
    '
