#!/bin/sh
# From qwen-a7. A7_UART is the serial device. Only stage into a new temporary directory.
set -eu
: "${A7_UART:?set A7_UART to the board control port}"
: "${PYTHON:=python3}"
test "$#" = 2 || { echo "usage: $0 RUNNER NEW_SESSION" >&2; exit 2; }
runner=$1
session=$2
test -f "$runner"
test ! -e "$session/board-path"
uart() { "$PYTHON" bench/memory/uart.py "$session" "$@"; }
uart init
uart push "$runner" runner
for src in board.sh suite.sh system.sh matched.sh; do
    uart push "bench/memory/$src" "$src"
done
uart start system.sh system
