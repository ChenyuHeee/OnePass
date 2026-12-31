#!/bin/sh
# One detached job runs serially on the board, without host polling or networking.
# Example via uart.py: start suite.sh trial r1 r2 r3
set -eu
prefix=$1
shift
failed=0
for round do
    case "$round" in
        r1) jobs='B3 B1 B5 B0 B6 B2 B4' ;;
        r2) jobs='B4 B2 B6 B0 B5 B1 B3' ;;
        r3) jobs='B0 B5 B4 B2 B3 B6 B1' ;;
        x1) jobs='first chunk long4 long8 long6 long6first' ;;
        x2) jobs='long6first long6 long8 long4 chunk first' ;;
        x3) jobs='long8 first long6 chunk long6first long4' ;;
        *) exit 12 ;;
    esac
    # jobs only comes from the literals above.
    sh ./board.sh "$prefix-$round" $jobs || failed=1
done
exit "$failed"
