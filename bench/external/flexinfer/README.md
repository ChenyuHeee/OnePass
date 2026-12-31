# FlexInfer 外部对照

本目录直接构建 [MarmotTech/FlexInfer](https://github.com/MarmotTech/FlexInfer/tree/20084147b094aaf4f948303162934c862fcfc605) 的 CMake 目标，固定提交 `20084147b094aaf4f948303162934c862fcfc605`。原论文为 Du 等人的 [FlexInfer，EuroMLSys 2025](https://doi.org/10.1145/3721146.3721961)。[官方构建说明](https://github.com/MarmotTech/FlexInfer/blob/20084147b094aaf4f948303162934c862fcfc605/docs/artifact.md) 说明同一代码树提供带预取和普通的两套可执行文件。源码、第三方二进制、模型文件都放在 Git 目录外。

[结果与失败条件](../../../results/20261226/flexinfer/README.md) · [90 次 CLI 结果](../../../results/20261226/flexinfer/runs.csv) · [独立的系统调用校验](../../../results/20261226/flexinfer/traces.csv) · [作者的 bench 结果](../../../results/20261226/flexinfer/upstream.csv)

## 直接核验现有记录

从推理仓库根目录执行。只需 Python 3.9 以上的标准库，不启动 Docker，不需要权重。

```sh
b=bench/external/flexinfer
d=results/20261226/flexinfer
v=$(mktemp -d)
python3 "$b/analyze.py" "$d/raw" "$v"
for f in medians runs traces upstream diagnostics; do
    cmp "$v/$f.csv" "$d/$f.csv" || exit 1
done
```

## 从权重重新构建

使用本地的 Linux ARM64 Docker 镜像，镜像中需要 Git、gcc/g++、make、Python 3、strace、GNU coreutils 和 Bash。容器禁网，默认镜像和板端交叉编译共用，可通过 `A7_IMAGE` 指定已有镜像。控制组需要 cgroup v2、CPU 0 和 1、支持直接读取和文件级缓存建议的 Linux 文件系统。镜像需要可执行本地生成的 ARM64 二进制。不要把 Linux 性能数据和开发板性能合并。

以下在 Mac 上从推理仓库根目录开始。宿主机的 Python 依赖见 [转换环境](../../../results/20261226/flexinfer/raw/conversion-environment.txt)。`QWEN_HF` 应指向含 `config.json`、`model.safetensors`、`tokenizer.json` 的 Qwen2.5-0.5B 本地检查点目录。实际输入见 [哈希清单](../../../results/20261226/flexinfer/raw/checkpoints.sha256)。不同的分词配置或其他转换元数据可以改变 GGUF 文件哈希。

```sh
set -eu
b="$PWD/bench/external/flexinfer"
d="$PWD/results/20261226/flexinfer"
root=$(mktemp -d "${TMPDIR:-/tmp}/flex.XXXXXX")
cd "$root"
git clone https://github.com/MarmotTech/FlexInfer.git
git -C FlexInfer checkout --detach 20084147b094aaf4f948303162934c862fcfc605
mkdir hf work
for f in config.json model.safetensors tokenizer.json; do
    ln -s "$QWEN_HF/$f" "hf/$f"
done
bash "$b/smol.sh" smol
bash "$b/smol.sh" smol360
shasum -a 256 -c "$d/raw/checkpoints.sha256"

# 若宿主机缺少 sentencepiece，装入本次专用目录
python3 -m pip install --no-deps --only-binary=:all: --target deps sentencepiece==0.2.1
# 镜像内若已有 CMake 可跳过 Linux ARM64 工具包
python3 -m pip install --no-deps --only-binary=:all: --platform manylinux2014_aarch64 \
    --target work/tools cmake==3.31.6
"$b/container.sh" bash /scripts/build.sh >work/cmake.txt 2>&1
"$b/container.sh" bash /scripts/build.sh qwen846 >work/cmake-qwen846.txt 2>&1
bash "$b/convert.sh" qwen >work/convert2.txt 2>&1
bash "$b/convert.sh" smol >work/convert-smol.txt 2>&1
bash "$b/convert.sh" smol360 >work/convert-smol360.txt 2>&1
"$b/container.sh" bash /scripts/quantize.sh qwen >work/quantize.txt 2>&1
"$b/container.sh" bash /scripts/quantize.sh smol >work/quantize-smol.txt 2>&1
"$b/container.sh" bash /scripts/quantize.sh smol360 >work/quantize-smol360.txt 2>&1
```

公开的 [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) 与 [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) 由 `smol.sh` 从 ModelScope 下载。只取配置、分词和 Safetensors 文件，逐份核对哈希。两个权重的 SHA-256 与 Hugging Face 官方页面相符。转换用仓库内 `convert.py --do_sort --alignment 4096`，量化用上游 `llama-quantize --align 4096 ... Q4_0`。实际 Q4_0 文件保留 Q8_0 词表。编译使用 Release、C++17 和静态 GGML 库，关闭 OpenMP 和 llamafile，仅构建需要的五个目标。

## 运行与归档

接着在刚创建的实验目录执行。每条命令创建专用容器，只有实验输出目录可写。文件只在 Linux 客户机的专用副本上执行 `POSIX_FADV_DONTNEED`，不会清空系统缓存。计时、strace 和上游合成输入分开测量。

```sh
bash "$b/traces.sh"
bash "$b/matrix.sh"
LIMIT_MIB=192 "$b/container.sh" bash /scripts/upstream.sh
python3 "$b/archive.py" work results/raw
python3 "$b/analyze.py" results/raw results
```

可选的 `bash "$b/diagnostics.sh"` 依次复核探索性设置。这个脚本包含已观察到的上游崩溃和内存不足，最后一组在首个失败时返回非零。容器禁用 core 文件，原始输出完整保留。若已运行诊断，可给归档命令加 `--diagnostics` 并用新的归档目录。新的工具链、调度时机和存储设备可能改变可运行的预算范围。

原版可执行文件在 `work/bin/`。Qwen 专用的兼容试验在新容器临时副本里只调整三处计算图门槛，构建到 `work/bin-qwen846/`。可直接检查 [构建日志中的完整差异](../../../results/20261226/flexinfer/raw/cmake-qwen846.txt)。两种构建都检查上游提交号及干净工作区。原版的 SmolLM2 结果只引用第一套文件。

`analyze.py` 检查构建和模型哈希、命令行、提示 token、每次退出状态、完整输出文本、解码步数、模型页驻留、锁页、启用的预取线程数、交换与 OOM。跟踪记录另查每次直接读的对齐和返回长度、各读线程及每次锁页结果。每组同模型与同输出长度须逐字节一致。CLI 没有导出全词表 logits，不能用文本一致代替数值等价。
