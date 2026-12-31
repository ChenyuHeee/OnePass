#!/usr/bin/env bash
# Optional public checkpoint for an unmodified upstream streaming experiment.
# No code from the model repository is fetched. All five files are pinned by hash.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
prefix=${1:-smol}
case "$prefix" in
    smol) size=135M ;;
    smol360) size=360M ;;
    *) exit 2 ;;
esac
base="https://www.modelscope.cn/models/HuggingFaceTB/SmolLM2-$size/resolve/master"
mkdir -p "$prefix"
cd "$prefix"
while read -r hash file; do
    if [ ! -e "$file" ]; then
        curl --proto '=https' -fsSL --connect-timeout 15 --retry 2 --max-time 480 \
            "$base/$file" --output "$file.part"
        echo "$hash  $file.part" | shasum -a 256 -c -
        mv "$file.part" "$file"
    fi
done < "$here/$prefix.sha256"
shasum -a 256 -c "$here/$prefix.sha256"
