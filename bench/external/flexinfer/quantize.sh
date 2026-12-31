#!/usr/bin/env bash
set -euo pipefail
cd /work
prefix=${1:-qwen}
case "$prefix" in qwen|smol|smol360) ;; *) exit 2 ;; esac
test ! -e "$prefix"-q4_0.gguf
bin/llama-quantize --align 4096 "$prefix"-f16.gguf "$prefix"-q4_0.gguf Q4_0 4
sha256sum "$prefix"-f16.gguf "$prefix"-q4_0.gguf
