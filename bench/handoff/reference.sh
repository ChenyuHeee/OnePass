#!/bin/sh
# Run the original RV32 B6 ELF and the exact one-pass ELF on the fixed 241/3 vector.
set -eu
test "$#" -eq 3 || { echo "usage: sh bench/handoff/reference.sh MODEL BINDIR NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$3" || exit 3
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
bin=$(cd "$2" && pwd)
test -x "$bin/b6" && test -x "$bin/rv32/a7-qwen-onepass" || exit 4
mkdir -p "$3"
out=$(cd "$3" && pwd)
python3 -B - "$root" "$out" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "onepass"))
from replay import args
where = Path(sys.argv[2])
words = args("cut","b6")[-241:]
with (where / "cut.ids").open("x") as f:
    f.write(" ".join(words) + "\n")
PY
: "${A7_IMAGE:=a7-build:local}"
docker run --rm --pull never --network none --cpus=1 \
    --mount "type=bind,source=$bin/b6,target=/in/b6,readonly" \
    --mount "type=bind,source=$bin/rv32/a7-qwen-onepass,target=/in/new,readonly" \
    --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
    --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
    --mount "type=bind,source=$out,target=/out" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec '
        set -eu -o pipefail
        ulimit -c 0
        cd /in
        {
            qemu-riscv32 --version | sed -n "1s/^qemu-riscv32 version \([0-9]*\)\.\([0-9]*\)\.\([0-9]*\).*/qemu-riscv32 major=\1 minor=\2 patch=\3/p"
            sha256sum b6 new model.a7q4c model.a7q4c.sums /out/cut.ids
        } > /out/inputs.txt
        cat /out/inputs.txt
        read -ra ids < /out/cut.ids
        test "${#ids[@]}" -eq 241
        for program in b6 new; do
            extra=()
            if [[ "$program" == b6 ]]; then
                extra=(--ctx 1024 --policy B6 --fill first --batch 8 --pool-kib 65536 --cache-mib 64 --tile-kib 512)
            fi
            set -- --profile --new 3 "${extra[@]}" model.a7q4c "${ids[@]}"
            file=/out/$program.txt
            {
                echo "args $*"
                qemu-riscv32 /in/$program "$@"
                echo "exit rc=0"
            } >"$file" 2>&1
            grep -E "^TOKEN |^exit " "$file"
        done
    '
