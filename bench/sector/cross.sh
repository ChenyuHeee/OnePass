#!/bin/sh
# Build three matched decode paths with all file checks and fault handling enabled. No writes to baseline sources or inputs.
set -eu
test "$#" = 2 || { echo "usage: sh bench/sector/cross.sh MODEL NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cut="$root/results/20261230-handoff/raw/rv32/cut.ids"
mkdir -p "$2/out/bin" "$2/out/raw"
dir=$(cd "$2" && pwd)
python3 -B "$root/bench/sector/materialize.py" "$dir/src"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$dir/src,target=/src,readonly" \
    --mount "type=bind,source=$root/bench/sector/inject.py,target=/src-inject.py,readonly" \
    --mount "type=bind,source=$cut,target=/in/cut.ids,readonly" \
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
            gcc --version
            "$cc" --version
            qemu-riscv32 --version | sed -n "1s/^qemu-riscv32 version \([0-9]*\)\.\([0-9]*\)\.\([0-9]*\).*/qemu-riscv32 major=\1 minor=\2 patch=\3/p"
            sha256sum *.c *.h repeat.S onepass/* /in/* /src-inject.py
            flags=(-std=c11 -Wall -Wextra -Werror -ffp-contract=off -pthread -I. -Ionepass)
            sanitize=(-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all)
            gcc "${flags[@]}" "${sanitize[@]}" onepass/main.c onepass/plan.c stream.c compact.c -lm -o /tmp/engine
            gcc "${flags[@]}" "${sanitize[@]}" onepass/check.c onepass/plan.c stream.c compact.c -lm -o /tmp/check
            clang-19 --version
            clang-19 "${flags[@]}" -O1 -g -fno-omit-frame-pointer -fsanitize=thread onepass/main.c onepass/plan.c stream.c compact.c -lm -o /tmp/tsan
            make -C onepass CC="$cc" OUT=/out/bin LDFLAGS="-static -s" all /out/bin/check
            sha256sum /out/bin/*
        } >/out/raw/build.txt 2>&1
        tail -3 /out/raw/build.txt
        /tmp/check >/out/raw/sanitize-check.txt 2>&1
        for test in check; do
            qemu-riscv32 /out/bin/$test >/out/raw/qemu-$test.txt 2>&1
            tail -2 /out/raw/qemu-$test.txt
        done
        cd /in
        python3 -B /src-inject.py model.a7q4c /tmp/faulty >/out/raw/faults.txt
        run_case() {
            local tag=$1 name=$2
            shift 2
            {
                echo "args $*"
                if [[ "$tag" == qemu ]]; then
                    qemu-riscv32 /out/bin/a7-qwen-onepass "$@"
                elif [[ "$tag" == tsan ]]; then
                    TSAN_OPTIONS=halt_on_error=1 /tmp/tsan "$@"
                else
                    /tmp/engine "$@"
                fi
                echo "exit rc=0"
            } >"/out/raw/$tag-$name.txt" 2>&1
            grep "^done " "/out/raw/$tag-$name.txt"
        }
        for tag in qemu sanitize; do
            for mode in stock framed direct; do
                run_case "$tag" "$mode" --profile --new 4 --reader "$mode" model.a7q4c 12522 5193
            done
            for mode in framed direct; do
                run_case "$tag" "$mode-fault" --profile --new 4 --reader "$mode" --sums model.a7q4c.sums \
                    --fallback model.a7q4c /tmp/faulty 12522 5193
            done
        done
        {
            rc=0
            qemu-riscv32 /out/bin/a7-qwen-onepass --profile --new 4 --reader direct \
                --sums model.a7q4c.sums /tmp/faulty 12522 5193 || rc=$?
            echo "exit rc=$rc"
            test "$rc" -eq 1
        } >/out/raw/qemu-abort.txt 2>&1
        run_case tsan direct-fault --profile --new 4 --reader direct --sums model.a7q4c.sums \
            --fallback model.a7q4c /tmp/faulty 12522 5193
        read -ra ids <cut.ids
        run_case qemu cut --profile --new 3 --reader direct model.a7q4c "${ids[@]}"
    '
