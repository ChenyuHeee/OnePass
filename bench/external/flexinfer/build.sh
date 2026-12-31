#!/usr/bin/env bash
# Run in a Linux container, with a read-only upstream and a fresh output directory.
set -euo pipefail
revision=20084147b094aaf4f948303162934c862fcfc605
variant=${1:-original}
case "$variant" in
    original) out=/work/bin ;;
    qwen846) out=/work/bin-qwen846 ;;
    *) exit 2 ;;
esac
test ! -e "$out"
mkdir /tmp/source
cp -R /artifact/. /tmp/source/
cd /tmp/source
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain)"
if [ "$variant" = qwen846 ]; then
    # Target only the Qwen2.5-0.5B CPU graph in this artifact. The same three
    # conditions guard release, asynchronous waiting and synchronous reads.
    file=ggml/src/ggml.c
    test "$(grep -c 'cgraph->n_nodes > 900' "$file")" = 3
    sed -i 's/cgraph->n_nodes > 900/cgraph->n_nodes > 800/g' "$file"
    git diff --unified=0 -- "$file"
    sha256sum "$file"
fi
uname -sm
git rev-parse HEAD
g++ --version
export PATH="/work/tools/cmake/data/bin:$PATH"
cmake --version
# Same CPU feature options as build-host.sh. Only build the five tools used
# by the experiment. A static library build keeps the CLI paths relocatable.
cmake -S . -B build-host -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_CXX_STANDARD=17
cmake --build build-host --config Release --parallel 4 --target \
    llama-cli llama-bench llama-quantize flexinfer-cli flexinfer-bench
mkdir "$out"
cp build-host/bin/{llama-cli,llama-bench,llama-quantize,flexinfer-cli,flexinfer-bench} "$out"
cd "$out"
sha256sum *
