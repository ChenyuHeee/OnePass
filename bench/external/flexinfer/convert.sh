#!/usr/bin/env bash
# Run on the host in the experiment directory after checking out FlexInfer.
# The local checkpoint directory may contain symlinks to the three input files.
set -euo pipefail
test "$(git -C FlexInfer rev-parse HEAD)" = 20084147b094aaf4f948303162934c862fcfc605
test -z "$(git -C FlexInfer status --porcelain --untracked-files=no)"
case ${1:-qwen} in
    qwen) name=Qwen2.5-0.5B; src=hf; prefix=qwen ;;
    smol) name=SmolLM2-135M; src=smol; prefix=smol ;;
    smol360) name=SmolLM2-360M; src=smol360; prefix=smol360 ;;
    *) exit 2 ;;
esac
test ! -e work/"$prefix"-f16.gguf
mkdir -p work
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
python3 FlexInfer/convert.py "$src" --do_sort --alignment 4096 --model-name "$name" \
    --outtype f16 --outfile work/"$prefix"-f16.gguf
