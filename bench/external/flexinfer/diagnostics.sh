#!/usr/bin/env bash
# Optional reconstruction of the exploratory runs. Some cases intentionally
# exercise upstream allocation failures. No core dumps, no global cache flush.
set -euo pipefail
c=$(cd "$(dirname "$0")" && pwd)/container.sh
"$c" bash /scripts/probe.sh probe qwen-q4_0.gguf 0.5
"$c" bash /scripts/probe.sh window qwen-q4_0.gguf 0.65
"$c" bash /scripts/probe.sh full qwen-q4_0.gguf 0.8
QWEN846=1 "$c" bash /scripts/probe.sh patched qwen-q4_0.gguf 0.65
"$c" bash /scripts/probe.sh smol-stream smol-q4_0.gguf 0.375
LIMIT_MIB=512 "$c" bash /scripts/probe.sh smol-f16 smol-f16.gguf 0.44
LIMIT_MIB=256 "$c" python3 /scripts/calibrate.py smol-budget \
    0.360 0.365 0.370 0.380 0.385 0.390 0.395 0.400 0.405
LIMIT_MIB=512 "$c" python3 /scripts/calibrate.py smol-stream-f16 \
    0.440 0.470 0.500 0.560 --model /work/smol-f16.gguf
LIMIT_MIB=512 "$c" python3 /scripts/calibrate.py smol360-budget \
    0.42255 0.42450 0.42740 0.43608 0.44500 --model /work/smol360-q4_0.gguf
LIMIT_MIB=512 QWEN846=1 "$c" python3 /scripts/measure.py /work/qwen-trace \
    --am 0.65 --repeats 1 --tokens 3 --trace
# At 0.65, observed failure depends on scheduling. The driver stops on the
# first failed case, keeping its .meta, .stdout and .stderr intact.
LIMIT_MIB=512 QWEN846=1 "$c" python3 /scripts/measure.py /work/qwen-compatible \
    --am 0.65 --repeats 6 --tokens 16
