#!/bin/sh
# Verify the exact mapped-policy ELF and the 16 microbatches before starting the board run.
set -eu
test "$#" -eq 4 || { echo "usage: sh bench/final/reference.sh MODEL BINDIR FALLBACK NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test -f "$3" && test ! -e "$4" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
bin=$(cd "$2" && pwd)
test -x "$bin/b6" || exit 4
spare=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
prompt="$root/results/20261226/kv-index/raw/story/prompt.txt"
mkdir -p "$4"
out=$(cd "$4" && pwd)
: "${A7_IMAGE:=a7-build:local}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$bin/b6,target=/in/b6,readonly" \
    --mount "type=bind,source=$spare,target=/in/model.a7q4,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$prompt,target=/in/prompt.txt,readonly" \
    --mount "type=bind,source=$out,target=/out" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu -o pipefail
        ulimit -c 0
        cd /in
        {
            qemu-riscv32 --version | sed -n "1s/^qemu-riscv32 version \([0-9]*\)\.\([0-9]*\)\.\([0-9]*\).*/qemu-riscv32 major=\1 minor=\2 patch=\3/p"
            sha256sum b6 prompt.txt model.a7q4c model.a7q4c.sums model.a7q4
        } > /out/inputs.txt
        cat /out/inputs.txt
        read -ra ids < prompt.txt
        test "${#ids[@]}" -eq 64
        set -- --policy B0 --profile --cold --ctx 1024 --new 2 --batch 4 --fill eager \
            --cache-mib 64 --tile-kib 512 --budget-mib 80 --fallback model.a7q4 model.a7q4c "${ids[@]}"
        {
            echo "args $*"
            qemu-riscv32 /in/b6 "$@"
            echo "exit rc=0"
        } > /out/initial.txt 2>&1
        grep -E "^TOKEN |^exit " /out/initial.txt
    '
