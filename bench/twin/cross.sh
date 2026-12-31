#!/bin/sh
# Compare two interleaved four-lane rows to one shared 2 x 4 RV32 kernel.
set -eu
test "$#" = 2 || { echo "usage: sh bench/twin/cross.sh MODEL NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cut="$root/results/20261230-handoff/raw/rv32/cut.ids"
prompt="$root/results/20261226/kv-index/raw/story/prompt.txt"
mkdir -p "$2/out/bin" "$2/out/raw"
dir=$(cd "$2" && pwd)
python3 -B "$root/bench/twin/materialize.py" "$dir/src"
: "${A7_IMAGE:=a7-build:local}"
: "${A7_TOOLCHAIN:=a7-ssh-buildroot}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$dir/src,target=/src,readonly" \
    --mount "type=bind,source=$root/bench/sector/inject.py,target=/src-inject.py,readonly" \
    --mount "type=bind,source=$prompt,target=/in/prompt.txt,readonly" \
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
            "$cc" -I. -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -static \
                onepass/count.c onepass/dot4.S onepass/twin.S compact.c -lm -o /out/bin/count
            "$prefix-objdump" -d --disassemble=a7_raw_eight /out/bin/count > /out/raw/twin.asm
            "$prefix-objdump" -d --disassemble=a7_raw_four /out/bin/count > /out/raw/single.asm
            "$prefix-readelf" -A /out/bin/count
            sha256sum /out/bin/*
        } >/out/raw/build.txt 2>&1
        tail -3 /out/raw/build.txt
        /tmp/check >/out/raw/sanitize-check.txt 2>&1
        for test in check; do
            qemu-riscv32 /out/bin/$test >/out/raw/qemu-$test.txt 2>&1
            tail -2 /out/raw/qemu-$test.txt
        done
        qemu-riscv32 /out/bin/a7-qwen-onepass --pair-probe > /out/raw/qemu-probe.txt
        /tmp/engine --pair-probe > /out/raw/sanitize-probe.txt
        "$prefix-nm" -n /out/bin/count | grep -E " (single_four|together_four|after_one|after_four|main)$" > /out/raw/symbols.txt
        for width in 14 76; do
            qemu-riscv32 -one-insn-per-tb -d exec,nochain -D /tmp/run.trace /out/bin/count "$width" \
                > /out/raw/count-$width.txt
            # Retain the complete ordered guest PC trace, without ephemeral host pointers.
            sed -nE "s@^Trace [0-9]+: [^ ]+ \[[0-9a-fA-F]+/([0-9a-fA-F]+)/.*@\1@p" /tmp/run.trace > /tmp/pcs
            test "$(wc -l </tmp/pcs)" = "$(grep -c "^Trace" /tmp/run.trace)"
            test "$(wc -l </tmp/pcs)" -gt 2000
            python3 -c "import bz2,sys;sys.stdout.buffer.write(bz2.compress(sys.stdin.buffer.read()))" \
                </tmp/pcs >"/out/raw/rv32-$width.pc.bz2"
            cat /out/raw/count-$width.txt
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
            for mode in stock direct; do
                run_case "$tag" "byte-$mode" --profile --new 4 --dot byte --reader "$mode" model.a7q4c 12522 5193
            done
            for mode in stock framed direct; do
                run_case "$tag" "$mode" --profile --new 4 --dot word --reader "$mode" model.a7q4c 12522 5193
            done
            for mode in framed direct; do
                run_case "$tag" "$mode-fault" --profile --new 4 --dot word --reader "$mode" --sums model.a7q4c.sums \
                    --fallback model.a7q4c /tmp/faulty 12522 5193
            done
        done
        {
            rc=0
            qemu-riscv32 /out/bin/a7-qwen-onepass --profile --new 4 --dot word --reader direct \
                --sums model.a7q4c.sums /tmp/faulty 12522 5193 || rc=$?
            echo "exit rc=$rc"
            test "$rc" -eq 1
        } >/out/raw/qemu-abort.txt 2>&1
        run_case tsan direct-fault --profile --new 4 --dot word --reader direct --sums model.a7q4c.sums \
            --fallback model.a7q4c /tmp/faulty 12522 5193
        read -ra keys <prompt.txt
        for tag in qemu sanitize; do
            run_case "$tag" story --profile --new 2 --dot byte --reader stock model.a7q4c "${keys[@]}"
            run_case "$tag" integrated --profile --new 2 --dot word --reader direct model.a7q4c "${keys[@]}"
        done
        run_case qemu story-fault --profile --new 2 --dot word --reader direct --sums model.a7q4c.sums \
            --fallback model.a7q4c /tmp/faulty "${keys[@]}"
        read -ra ids <cut.ids
        run_case qemu cut --profile --new 3 --dot word --reader direct model.a7q4c "${ids[@]}"
    '
python3 -B "$root/onepass/trace.py" "$dir/out/raw" --binary "$dir/out/bin/count" --create --ranges
