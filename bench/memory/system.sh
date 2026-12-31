#!/bin/sh
# Collect non-identifying system metadata outside a timing round.
set -eu
root=${A7_MODEL_DIR:-/mnt/sd/workspace/qwen-a7}
model=$root/qwen2.5.reference.a7q4c
echo "session=$1 epoch=$(date -u +%s)"
uname -srm
head -n 1 /proc/cpuinfo
grep -E '^(isa|mmu)[[:space:]]' /proc/cpuinfo || :
grep -E '^(MemTotal|SwapTotal|Hugepagesize):' /proc/meminfo
echo "swappiness=$(cat /proc/sys/vm/swappiness)"
echo "read_ahead_kib=$(cat /sys/block/mmcblk0/queue/read_ahead_kb)"
echo "sector_bytes=$(cat /sys/block/mmcblk0/queue/logical_block_size)"
test ! -r /sys/block/zram0/disksize || echo "zram_bytes=$(cat /sys/block/zram0/disksize)"
awk '$2=="/mnt/sd"{print $2,$3}' /proc/mounts
# This BusyBox build has ls but no stat applet. Do not stream the model to count bytes.
for file in "$model" "$model.sums" "$root/qwen2.5.reference.a7q4"; do
    test -s "$file"
    ls -ln "$file" | awk '{print $5,$NF}'
done
sha256sum runner board.sh suite.sh matched.sh "${0##*/}" "$model.sums"
