# OnePass

[English](README.en.md) · [English technical report](docs/onepass/article.en.md) · [ACM-style LaTeX source and build instructions](docs/onepass/acm/)

OnePass 在 Nexys A7-100T 的单核 75 MHz RV32IMA 处理器上运行 Qwen2.5-0.5B。板上只有 128 MiB DDR2，量化矩阵占 264.98 MiB。引擎从 microSD 逐层读取权重，每个分片一次完成所有输入位置的投影，解码时复用留在内存中的权重和历史 KV。

[技术报告《128 MiB RV32 平台上的 Qwen2.5 推理优化》](docs/onepass/article.md) · [离线交互版](docs/onepass/index.html) · [实验索引](results/20261230/README.md)

在 GitHub 上可直接阅读报告正文。使用交互版时，下载 `docs/onepass/index.html`，在浏览器中打开即可放大矢量图、调整计算模型的参数，并下载图表对应的实验数据。

## 快速开始

在 macOS 或 Linux 上准备 Python 3.10 或更新版本、GNU Make、支持 C11 和 POSIX 线程的编译器以及 `patch`。取得源码后，以下检查可离线运行，无需开发板或模型权重。

```sh
make OUT=build all check
python3 -B tools/check_onepass.py
```

第一条命令构建权重工具和支持 `--policy B0` 至 `--policy B6` 的基线推理器。第二条命令在临时目录生成并测试双行四路版 OnePass。需要保留源文件和主机程序时，用一个尚不存在的目录执行以下命令。

```sh
python3 -B tools/check_onepass.py --keep build/twin
build/twin/out/onepass/a7-qwen-onepass --plan 64 2
```

`--plan` 只计算请求的内存布局和逻辑访问量。直接在 `onepass/` 下构建得到原四路版本。

## 目录

| 入口 | 内容 |
| --- | --- |
| [run.c](run.c) · [stream.c](stream.c) | 原推理器与流式权重读取 |
| [onepass/](onepass/) · [bench/twin/](bench/twin/) | 单遍实现和双行四路构建 |
| [plan.py](plan.py) · [pack.c](pack.c) · [repack.c](repack.c) | 模型布局与权重格式转换 |
| [bench/](bench/) · [results/](results/) | 实验脚本、原始记录和复核程序 |

## 文档与复核

- [运行指南](docs/run.md)说明模型转换、词元输入和输出核验。仓库不含权重或分词器。
- [归档说明](docs/public/README.md)记录原始实验与公开副本的差异。[报告构建说明](docs/onepass/README.md)提供重建网页、打印 PDF 和导出矢量图的命令。
- [B0–B6 复现步骤](bench/memory/README.md) · [单遍引擎板测协议](bench/onboard/README.md) · [FlexInfer 外部对照](bench/external/flexinfer/README.md)
- `python3 -B bench/recheck.py` 从归档复算结果。附加 `--article` 可校验报告，需要 Python-Markdown 3.6 和 Node.js。

## 许可

原创内容采用 [Apache-2.0](LICENSE)。模型、分词器和第三方推理实现未随仓库分发，见[第三方材料](THIRD_PARTY.md)。
