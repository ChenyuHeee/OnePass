#!/usr/bin/env bash
# One unmodified CLI smoke test per path, on the Linux filesystem.
set -euo pipefail
ulimit -c 0
label=${1:-probe}
model=${2:-qwen-q4_0.gguf}
budget=${3:-0.5}
bin=${FLEX_BIN:-/work/bin}
dest=/work/"$label"
mkdir "$dest"
cp /work/"$model" /tmp/model.gguf
cd /tmp
{
    uname -sm
    echo "max_locked_kib=$(ulimit -l)"
    echo "memory_max=$(cat /sys/fs/cgroup/memory.max)"
    sha256sum model.gguf
} >"$dest/environment.txt"
for mode in mmap sync prefetch; do
    case $mode in
        mmap) cmd=("$bin"/llama-cli) ;;
        sync) cmd=("$bin"/flexinfer-cli -am "$budget" -tp 0) ;;
        prefetch) cmd=("$bin"/flexinfer-cli -am "$budget" -tp 1) ;;
    esac
    cmd+=(-m /tmp/model.gguf -p "Once upon" -t 1 -tb 1 -c 512 -b 16 -ub 16 -n 3
          -s 1 --temp 0 --repeat-penalty 1 --no-warmup --verbose-prompt --no-display-prompt --simple-io)
    printf '%q ' "${cmd[@]}" >"$dest/$mode.cmd"
    echo >>"$dest/$mode.cmd"
    rc=0
    timeout -k 2s 45s "${cmd[@]}" >"$dest/$mode.stdout" 2>"$dest/$mode.stderr" || rc=$?
    echo "$rc" >"$dest/$mode.rc"
    echo "mode=$mode exit=$rc"
    grep -Ei 'FlexInfer\]|Using O_DIRECT|error|failed|eval time|assert|unknown|not supported' "$dest/$mode.stderr" | tail -14 || :
    tail -c 140 "$dest/$mode.stdout"
    echo
done
