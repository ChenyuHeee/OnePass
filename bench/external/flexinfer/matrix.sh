#!/usr/bin/env bash
# From the external experiment directory. Run sequentially and keep all raw streams.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
run_set() {
    local name=$1 limit=$2 model=$3 am=$4 patched=$5
    echo "$name"
    LIMIT_MIB="$limit" QWEN846="$patched" "$scripts/container.sh" python3 /scripts/measure.py \
        "/work/$name" --model "/work/$model.gguf" --am "$am" --tokens 16 --repeats 6
}
run_set smol360-low 192 smol360-q4_0 0.42450 0
run_set smol360-high 512 smol360-q4_0 0.42450 0
run_set smol-low 224 smol-f16 0.44 0
run_set smol-high 512 smol-f16 0.44 0
run_set qwen-652 512 qwen-q4_0 0.652 1
