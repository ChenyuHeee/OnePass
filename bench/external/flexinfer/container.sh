#!/usr/bin/env bash
# Use from the experiment directory (containing FlexInfer/ and work/).
# No host network, hardware or home-directory mounts. Every call gets fresh /tmp.
set -euo pipefail
: "${A7_IMAGE:=a7-build:local}"
scripts=$(cd "$(dirname "$0")" && pwd)
test -d FlexInfer/.git && test -d work
opts=(--ulimit memlock=536870912:536870912)
if [[ -n ${LIMIT_MIB:-} ]]; then
    [[ $LIMIT_MIB =~ ^[0-9]+$ ]]
    opts+=(--cpuset-cpus 0,1 --memory="${LIMIT_MIB}m" --memory-swap="${LIMIT_MIB}m")
fi
if [[ ${QWEN846:-0} == 1 ]]; then
    opts+=(-e FLEX_BIN=/work/bin-qwen846)
fi
exec docker run --rm --pull never --network none "${opts[@]}" \
    --mount "type=bind,source=$PWD/FlexInfer,target=/artifact,readonly" \
    --mount "type=bind,source=$PWD/work,target=/work" \
    --mount "type=bind,source=$scripts,target=/scripts,readonly" \
    --entrypoint /bin/bash "$A7_IMAGE" -ec 'exec "$@"' run "$@"
