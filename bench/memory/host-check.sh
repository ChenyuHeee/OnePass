#!/bin/sh
# From the qwen-a7 repository root, with compact weights, adjacent .sums and a fallback.
set -eu
test "$#" = 4 || { echo "usage: $0 native|asan|tsan WEIGHTS.a7q4c FALLBACK.a7q4 NEW_OUTPUT" >&2; exit 2; }
mode=$1
model=$2
spare=$3
target=$4
test -f "$model" && test -f "$model.sums" && test -f "$spare" || exit 3
test ! -e "$target" || { echo "refusing to overwrite $target" >&2; exit 4; }
mkdir -p "$target"
target=$(cd "$target" && pwd)
flags="-ffp-contract=off -Wall -Wextra -Werror"
case "$mode" in
    native)
        make -B -j3 OUT="$target/bin" CFLAGS="-O3 $flags" check all "$target/bin/a7-geometry"
        python3 bench/memory/host.py "$target/bin/a7-qwen" "$model" "$spare" "$target/host"
        "$target/bin/a7-qwen" --policy B5 --make-layout "$target/packed.a7layout" \
            --cache-mib 64 --tile-kib 512 --ctx 16 --budget-mib 80 "$model"
        "$target/bin/a7-geometry" "$model.sums" "$target/packed.a7layout" >"$target/tiles.csv"
        ;;
    asan|tsan)
        : "${A7_IMAGE:=a7-build:local}"
        absolute() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
        docker run --rm --pull never --network none --env "MODE=$mode" \
            --mount "type=bind,source=$PWD,target=/src,readonly" \
            --mount "type=bind,source=$(absolute "$model"),target=/weights/reference.a7q4c,readonly" \
            --mount "type=bind,source=$(absolute "$model.sums"),target=/weights/reference.a7q4c.sums,readonly" \
            --mount "type=bind,source=$(absolute "$spare"),target=/fallback.a7q4,readonly" \
            --mount "type=bind,source=$target,target=/results" \
            --entrypoint /bin/bash "$A7_IMAGE" -ec '
                cd /src
                flags="-O1 -g -ffp-contract=off -Wall -Wextra -Werror -fno-omit-frame-pointer"
                ulimit -c 0
                if [ "$MODE" = asan ]; then
                    cc=cc
                    flags="$flags -fsanitize=address,undefined -fno-sanitize-recover=all"
                else
                    cc=clang-19
                    flags="$flags -fsanitize=thread"
                    export TSAN_OPTIONS=halt_on_error=1
                fi
                "$cc" --version
                make -j3 CC="$cc" OUT="/tmp/$MODE" CFLAGS="$flags" check "/tmp/$MODE/a7-qwen"
                python3 bench/memory/host.py "/tmp/$MODE/a7-qwen" /weights/reference.a7q4c /fallback.a7q4 "/results/$MODE-linux"
            '
        ;;
    *) exit 2 ;;
esac
