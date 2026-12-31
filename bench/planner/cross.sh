#!/bin/sh
# Build a separate executable in the existing offline Buildroot environment.
# The only inference is a numerical regression against the prior RV32 control.
set -eu
test "$#" = 3 || { echo "usage: $0 JOINT_BUILD COMPACT NEW_DIR" >&2; exit 2; }
test -f "$1/joint.h" && test -f "$2" && test -f "$2.sums" && test ! -e "$3" || exit 3
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
model=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
mkdir -p "$3/bin" "$3/logs"
out=$(cd "$3" && pwd)
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none \
    --mount "type=bind,source=$src,target=/src,readonly" \
    --mount "type=bind,source=$here/policies.c,target=/in/policies.c,readonly" \
    --mount "type=bind,source=$here/cross.sh,target=/in/cross.sh,readonly" \
    --mount "type=bind,source=$here/../../results/20261226/kv-index/raw/story/prompt.txt,target=/in/prompt.txt,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --mount "type=bind,source=$out,target=/out" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu -o pipefail
        ulimit -c 0
        cd /src
        cc=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
        {
            "$cc" --version
            sha256sum *.c *.h /in/*
            set -x
            "$cc" -O3 -ffp-contract=off -Wall -Wextra -Werror -static -s -pthread \
                stream.c layout.c compact.c run.c -lm -o /out/bin/a7-qwen-joint
            cc -O3 -std=c11 -Wall -Wextra -Werror -I/src /in/policies.c -o /tmp/choices
            set +x
            sha256sum /out/bin/a7-qwen-joint
            /tmp/choices | sha256sum
        } >/out/logs/build.txt 2>&1
        cd /in
        read -ra ids < prompt.txt
        set -- --ctx 1024 --new 2 --profile model.a7q4c "${ids[@]}"
        {
            echo "args $*"
            qemu-riscv32 /out/bin/a7-qwen-joint "$@"
            echo "exit rc=0"
        } >/out/logs/rv32.txt 2>&1
        tail -2 /out/logs/rv32.txt
    '
