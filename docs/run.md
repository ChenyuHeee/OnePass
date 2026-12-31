# 从本地检查点到板端输入

以下命令从推理项目根目录运行。在本机已有可信的 Qwen2.5-0.5B 单文件 BF16 检查点时，可将 `MODEL_DIR` 指向该目录。仓库不含模型。请为输出使用新目录，确认有同时存放两种权重和校验表的空间。

只需复核存档时可跳过模型转换。B0–B6 的分组运行与表格重建见[内存实验](../bench/memory/README.md)，单遍各版本的输入要求见[板测协议](../bench/onboard/README.md)，外部基线的固定提交和环境见 [FlexInfer 复现步骤](../bench/external/flexinfer/README.md)。

## 生成紧凑矩阵

```sh
set -eu
: "${MODEL_DIR:?Set MODEL_DIR to the local checkpoint directory}"
make OUT=build all check
mkdir -p out
mkdir out/weights
python3 -B plan.py "$MODEL_DIR/model.safetensors" "$MODEL_DIR/config.json" out/weights/board.plan
build/a7-pack out/weights/board.plan "$MODEL_DIR/model.safetensors" out/weights/reference.a7q4
build/a7-repack out/weights/reference.a7q4 out/weights/reference.a7q4c
build/a7-check-weights out/weights/reference.a7q4c out/weights/reference.a7q4c.sums
```

[转换计划](../plan.py)检查层数、隐藏维度、张量形状和偏移。先对比[实验文件摘要](../results/20261226/host/inputs.sha256)中以 `reference.` 开头的三行。索引各行对应指定的紧凑文件，换权重时应重新生成。原格式文件仅在启用逐行恢复时作为备用。

## 在主机运行短请求

```sh
python3 -B tools/check_onepass.py --keep out/host
out/host/out/onepass/a7-qwen-onepass --reader stock --dot word --new 3 \
  --fallback out/weights/reference.a7q4 out/weights/reference.a7q4c 12522 5193
```

输入 `12522 5193` 对应 `Once upon`。同版检查点的贪心输出为 `264 882 11`。如需还原文本，安装 Python 的 `tokenizers` 后执行 `python3 text.py "$MODEL_DIR/tokenizer.json" decode 264 882 11`。不同平台的浮点运算可能改变分数，详见[数值核验](../results/20261226/NUMERICS.md)。

## 同一主机上的数值对照

```sh
python3 -B tools/check_onepass.py --model out/weights/reference.a7q4c
```

脚本先核对紧凑权重与索引，再用同一套编译选项构建 B0 和 I。在主机上固定 64 个输入和两个输出，I 使用普通缓冲读取。检查项目包括输出 ID、前五名分数和完整词表校验值。Mac 上若将根目录默认构建与单遍目录中的程序混用，可能得到相同的 ID 和不同的分数。这里两个程序均由同一次构建生成，并使用 `-ffp-contract=off`。主机结果用于核对两个实现，板端时间和 RV32 数值另以板测记录为准。

## 构建 RV32 程序

为 `A7_IMAGE` 指定已准备好的本地 Linux 镜像，为 `A7_TOOLCHAIN` 指定有 `output/host/bin/riscv32-buildroot-linux-musl-gcc` 的 Buildroot 卷。实验使用 GCC 14.3.0、musl 和 QEMU 10.1。镜像还需提供 Bash、Make、GCC、Clang 19、相应的检测运行库与 QEMU 用户模式工具。默认本地镜像名为 `a7-build:local`，源码包不提供镜像和构建卷。完整命令和日志在[交叉构建脚本](../bench/twin/cross.sh)及[构建记录](../results/20261230-twin/raw/validation/build.txt)。

```sh
sh bench/twin/cross.sh out/weights/reference.a7q4c out/rv32
```

该脚本构建并验证静态 RV32 程序。将 `out/rv32/out/bin/a7-qwen-onepass`、两种权重、索引和 [prompt.txt](../results/20261226/kv-index/raw/story/prompt.txt) 放入板上独立的可执行目录。先检查目标文件系统支持所选读法。

## 复测 64 输入、2 输出

在板上包含上述文件的目录执行。只有在使用仓库提供的纯整数输入时才按空格拆分词元 ID。

```sh
set -eu
set -- $(cat prompt.txt)
test "$#" -eq 64
./a7-qwen-onepass --plan 64 2
./a7-qwen-onepass --profile --new 2 --reader direct --dot word --cold \
  --fallback reference.a7q4 reference.a7q4c "$@"
```

首个输出包含预填充与词表投影，之后只有一步解码。核对 `TOKEN` 两行中的 ID、前五名、完整词表校验值和 `bypasses` 计数。出现回退时应单列。完整记录见 [B0](../results/20261230-final/raw/initial-b6.txt) 与 [I](../results/20261230-twin/raw/combined-twin.txt)。

原[板测驱动](../bench/twin/twin.sh)还固定了二进制摘要、SD 路径和输入文件名。它服务于已封存实验。自建程序请另存日志和版本信息，避免把新结果混入旧档案。
