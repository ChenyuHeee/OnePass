#!/usr/bin/env bash
# Only ever run inside the disposable build/test container created by build.sh.
set -euo pipefail
ulimit -c 0
cd /src
cross=/build/output/host/bin/riscv32-buildroot-linux-musl-gcc
flags=(-std=c11 -Wall -Wextra -Werror -ffp-contract=off -pthread)
sources=(run.c stream.c layout.c compact.c)
{
    "$cross" --version
    cc --version
    sha256sum *.c *.h /in/model.* /scripts/{build.sh,linux.sh,instrument.py,board.sh}
    set -x
    "$cross" -O3 -static -s "${flags[@]}" "${sources[@]}" -lm -o /binout/slot-probe
    cc -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
        "${flags[@]}" "${sources[@]}" -lm -o /tmp/check-probe
    set +x
    sha256sum /binout/slot-probe /tmp/check-probe
} >/logs/build.txt 2>&1

# Change only a freshly created in-container copy. Corrupt 3 different rows.
python3 - <<'PY'
import shutil
with open("/in/model.a7q4c","rb") as original, open("/tmp/fault.a7q4c","x+b") as data:
    shutil.copyfileobj(original,data)
    for offset, mask in [(147456+1512+20,5),(147456+1512+38,8),
                         (602112+100,128),(6094848+2735,255)]:
        data.seek(offset)
        byte = data.read(1)[0]
        data.seek(offset)
        data.write(bytes([byte ^ mask]))
PY
sha256sum /tmp/fault.a7q4c >>/logs/build.txt
for test in fault rv32; do
    if [[ $test == fault ]]; then
        cmd=(/tmp/check-probe)
        file=/tmp/fault.a7q4c
    else
        cmd=(qemu-riscv32 /binout/slot-probe)
        file=/in/model.a7q4c
    fi
    for mode in left right alternate prefetch; do
        policy=B1
        if [[ $mode == prefetch ]]; then policy=B2; fi
        echo "slot check $test $mode"
        args=(--policy "$policy" --profile --cold --ctx 16 --new 3 --batch 4 --fill eager
              --cache-mib 64 --tile-kib 512 --budget-mib 80 --sums /in/model.a7q4c.sums
              --fallback /in/model.a7q4 "$file" 12522 5193)
        rc=0
        log="/logs/$test-$mode.txt"
        {
            echo "case tag=$policy epoch=$(date -u +%s) variant=$mode"
            echo "args ${args[*]}"
            A7_SLOT_MODE="$mode" "${cmd[@]}" "${args[@]}" || rc=$?
            echo "exit rc=$rc epoch=$(date -u +%s)"
        } >"$log" 2>&1
        test "$rc" = 0
        sha256sum "$log" >>/logs/outputs.sha256
    done
done
