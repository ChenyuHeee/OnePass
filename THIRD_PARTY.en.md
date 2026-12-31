# External models, software, and hardware

[Apache-2.0](LICENSE) covers the original OnePass work. Upstream projects and models retain their respective licenses. The distribution excludes model weights, tokenizers, inference binaries, and build images.

| Source | Use in OnePass | Supporting material |
| --- | --- | --- |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Tensor shapes and tokenizer configuration | [Shape checks](https://github.com/ChenyuHeee/OnePass/blob/main/plan.py) and [input checksums](https://github.com/ChenyuHeee/OnePass/blob/main/results/20261226/flexinfer/raw/checkpoints.sha256) |
| [FlexInfer](https://github.com/MarmotTech/FlexInfer/tree/20084147b094aaf4f948303162934c862fcfc605) | External comparison on an ARM64 host | [Build and compatibility changes](https://github.com/ChenyuHeee/OnePass/tree/main/bench/external/flexinfer) and [measurements](https://github.com/ChenyuHeee/OnePass/tree/main/results/20261226/flexinfer) |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | External model configurations | [Checkpoint selection and validation](https://github.com/ChenyuHeee/OnePass/blob/main/bench/external/flexinfer/smol.sh) |
| [LiteSDCard](https://github.com/enjoy-digital/litesdcard) | SD controller behavior | [RTL experiment](https://github.com/ChenyuHeee/OnePass/blob/main/bench/storage/RTL.md) |

The build records identify the compiler, QEMU, and analysis tools. Model outputs in the logs support numerical verification. Interpret each comparison in the context of its platform, software revision, and quantization format.
