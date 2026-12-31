#!/bin/sh
# Isolated experiment in the existing temporary session. No writes to the model directory.
set -eu
label=$1
test "$label" = kv
test -x ./kv-kernel
base=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}/qwen2.5.reference
file="$label-kernel.txt"
test ! -e "$file"
sha256sum kv-kernel "${0##*/}"
echo "start $label $(date -u +%s)"
rc=0
./kv-kernel "$base.a7q4c" "$base.a7q4c.sums" "$base.a7q4" >"$file" 2>&1 || rc=$?
tail -1 "$file"
sha256sum "$file"
echo "end $label $(date -u +%s)"
exit "$rc"
