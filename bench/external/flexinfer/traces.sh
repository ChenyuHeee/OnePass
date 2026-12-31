#!/usr/bin/env bash
# Execute independently of timing runs. The tracer changes wall time and memory.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
trace() {
    local name=$1 limit=$2 model=$3 am=$4 patched=$5
    LIMIT_MIB="$limit" QWEN846="$patched" "$scripts/container.sh" python3 /scripts/measure.py \
        "/work/$name" --model "/work/$model.gguf" --am "$am" --tokens 3 --repeats 1 --trace
}
trace smol360-trace192 192 smol360-q4_0 0.42450 0
trace smol-trace224 224 smol-f16 0.44 0
trace qwen-trace652 512 qwen-q4_0 0.652 1
