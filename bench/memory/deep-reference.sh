#!/bin/sh
# Consume the exact target binary, board driver and model with QEMU in a local image.
set -eu
test "$#" = 4 || { echo "usage: $0 ELF COMPACT ORIGINAL NEW_DIR" >&2; exit 2; }
test -x "$1" && test -s "$2" && test -s "$2.sums" && test -s "$3" && test ! -e "$4"
absolute() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
: "${A7_IMAGE:=a7-build:local}"
mkdir -p "$4"
out=$(cd "$4" && pwd)
docker run --rm --pull never --network none \
    --mount "type=bind,source=$(absolute "$1"),target=/in/runner,readonly" \
    --mount "type=bind,source=$(absolute "$2"),target=/in/qwen2.5.reference.a7q4c,readonly" \
    --mount "type=bind,source=$(absolute "$2.sums"),target=/in/qwen2.5.reference.a7q4c.sums,readonly" \
    --mount "type=bind,source=$(absolute "$3"),target=/in/qwen2.5.reference.a7q4,readonly" \
    --mount "type=bind,source=$PWD/bench/memory/deep.sh,target=/in/deep.sh,readonly" \
    --mount "type=bind,source=$out,target=/results" \
    --entrypoint /bin/sh "$A7_IMAGE" -ec '
        ulimit -c 0
        cd /tmp
        ln -s /in/runner runner
        ln -s /in/deep.sh deep.sh
        sha256sum /in/* > /results/inputs.sha256
        rc=0
        A7_DEEP_TARGET=qemu A7_MODEL_DIR=/in sh ./deep.sh ref h1 > /results/ref.console 2>&1 || rc=$?
        echo "$rc" >/results/ref.rc
        cp ref-h1-*.txt /results/
        exit "$rc"
    '
