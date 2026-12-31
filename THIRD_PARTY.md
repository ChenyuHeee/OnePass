# 外部输入与实现

[Apache-2.0](LICENSE) 适用于本项目的原创内容。上游实现、模型和工具各自保留原有许可。源码包不带权重、分词器、推理器二进制或编译镜像。

| 来源 | 用途 | 留存材料 |
| --- | --- | --- |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | 张量布局与分词配置 | [形状校验](plan.py)、[转换输入摘要](results/20261226/flexinfer/raw/checkpoints.sha256) |
| [FlexInfer 固定版本](https://github.com/MarmotTech/FlexInfer/tree/20084147b094aaf4f948303162934c862fcfc605) | 外部 ARM64 对照 | [构建与兼容性改动](bench/external/flexinfer/README.md)、[运行结果](results/20261226/flexinfer/README.md) |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)、[SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | 外部模型配置 | [检查点选择与摘要校验](bench/external/flexinfer/smol.sh) |
| [LiteSDCard](https://github.com/enjoy-digital/litesdcard) | 存储控制器行为 | [RTL 实验条件](bench/storage/RTL.md) |

编译器、QEMU 和分析工具的版本与声明保留在构建记录中。日志中的模型输出用于数值核验。引用外部实验时请标明各自平台、实现版本与量化格式。
