#!/usr/bin/env bash
# Keep diagnostic binaries and the ~31 MiB call trace outside the results archive.
set -euo pipefail
flags=(-O3 -ffp-contract=off -Wall -Wextra -Werror -I. -pthread)
options=(--policy B3 --profile --cache-mib 64 --tile-kib 512 --ctx 32 --batch 4 --new 16)
compile() {
    local compiler=$1 name=$2
    shift 2
    "$compiler" "${flags[@]}" "$@" -o "$d/$name" "$d/probe.c" stream.c layout.c compact.c -lm
}
measure() {
    local label=$1
    shift
    local rc=0
    {
        echo "probe name=$label mode=${A7_CALLS:-control}"
        "$@" "${options[@]}" "$model" 12522 5193 || rc=$?
        echo "exit rc=$rc"
    } >"$d/logs/$label.txt" 2>&1
    echo "$label rc=$rc"
    test "$rc" -eq 0
}
if [[ ${1:-} == --linux ]]; then
    cd /src
    d=/tmp/experiment
    model=/in/model.a7q4c
    rv=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
    export A7_TRACE=$d/calls.bin
    compile "$rv" rv32 -static -s
    compile cc linux
    A7_CALLS=record measure rv32 qemu-riscv32 "$d/rv32"
    measure linux-native "$d/linux"
    A7_CALLS=replay A7_DIFFERENCES="$d/logs/linux.csv" measure linux-replay "$d/linux"
    cd "$d"
    { "$rv" --version; getconf GNU_LIBC_VERSION; cc --version; qemu-riscv32 --version
      sha256sum calls.bin probe.c linux rv32 "$model" "$model.sums"
    } >logs/build.txt
    exit 0
fi
test "$#" = 2 || { echo "usage: $0 MODEL.a7q4c NEW_DIR" >&2; exit 2; }
test "$(uname -s)" = Darwin
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
test -s "$model" && test -s "$model.sums" && test ! -e "$2"
mkdir -p "$2/logs"
d=$(cd "$2" && pwd)
awk '{print}
    /#include <unistd.h>/ {print "#include \"bench/memory/math-probe.h\""}
    /r->compute_seconds = 0.0;/ {print "    math_pos = position;"}' run.c >"$d/probe.c"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none \
    --mount "type=bind,source=$PWD,target=/src,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$d,target=/tmp/experiment" \
    --mount "type=volume,source=$A7_TOOLCHAIN,target=/build,readonly,volume-nocopy" \
    --entrypoint /bin/bash "$A7_IMAGE" /src/bench/memory/math.sh --linux
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export A7_TRACE=$d/calls.bin
compile cc darwin
measure darwin-native "$d/darwin"
A7_CALLS=replay A7_DIFFERENCES="$d/logs/darwin.csv" measure darwin-replay "$d/darwin"
cd "$d"
{ cc --version | head -1; shasum -a 256 calls.bin darwin probe.c; } >logs/darwin-build.txt
