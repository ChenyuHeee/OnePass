#!/bin/sh
# Run from qwen-a7. Supply an existing FlexInfer workdir and compact checkpoint.
set -eu
test "$#" = 3 || { echo "usage: $0 FLEX_WORK CHECKPOINT.a7q4c NEW_DIR" >&2; exit 2; }
work=$(cd "$1" && pwd)
model=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
test -s "$model" && test -s "$model.sums"
test -s "$work/qwen-q4_0.gguf" && test -x "$work/bin/llama-cli" && test -x "$work/bin-qwen846/flexinfer-cli"
test ! -e "$3"
mkdir -p "$3/raw"
dst=$(cd "$3/raw" && pwd)
: "${A7_IMAGE:=a7-build:local}"
for limit in 128 512; do
    docker run --rm --pull never --network none --cpuset-cpus 0,1 \
        --memory="${limit}m" --memory-swap="${limit}m" --ulimit memlock=536870912:536870912 \
        --mount "type=bind,source=$PWD,target=/src,readonly" \
        --mount "type=bind,source=$model,target=/in/model.a7q4c,readonly" \
        --mount "type=bind,source=$model.sums,target=/in/model.a7q4c.sums,readonly" \
        --mount "type=bind,source=$work,target=/work,readonly" \
        --mount "type=bind,source=$dst,target=/results" \
        --entrypoint /bin/bash "$A7_IMAGE" -ec '
            cd /src
            ulimit -c 0
            out=/results/$1
            mkdir "$out"
            { cc --version
              make OUT=/tmp/bin CFLAGS="-O3 -ffp-contract=off -Wall -Wextra -Werror" /tmp/bin/a7-qwen
              sha256sum /tmp/bin/a7-qwen /work/bin/llama-cli /work/bin-qwen846/flexinfer-cli
            } >"$out/build.txt" 2>&1
            exec python3 bench/external/paired/measure.py "$out"
        ' bench "$limit"
done
