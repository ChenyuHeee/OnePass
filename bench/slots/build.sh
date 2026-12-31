#!/bin/sh
# From the qwen-a7 root. Weights and toolchain are mounted read-only.
set -eu
test "$#" = 3 || { echo "usage: $0 COMPACT ORIGINAL NEW_DIR" >&2; exit 2; }
test -s "$1" && test -s "$1.sums" && test -s "$2" && test ! -e "$3"
absolute() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
mkdir -p "$3"/raw "$3"/bin
python3 bench/slots/instrument.py "$3/src"
out=$(cd "$3" && pwd)
docker run --rm --pull never --network none \
    --mount "type=bind,source=$out/src,target=/src,readonly" \
    --mount "type=bind,source=$out/bin,target=/binout" \
    --mount "type=bind,source=$out/raw,target=/logs" \
    --mount "type=bind,source=$PWD/bench/slots,target=/scripts,readonly" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --mount "type=bind,source=$(absolute "$1"),target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$(absolute "$1.sums"),target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$(absolute "$2"),target=/in/model.a7q4,readonly" \
    --entrypoint /bin/bash "$A7_IMAGE" /scripts/linux.sh
