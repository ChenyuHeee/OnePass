# ARM64 Linux 上的同机对照

这是对 [FlexInfer 外部复现](../flexinfer/README.md) 的补充，回答同一台主机、同一内存上限、同一 Qwen 源模型下的系统开销。板端和 Linux 容器的时间表分开保存。此处 `B0` 至 `B6` 为本仓库同一份 C 代码的 Linux ARM64 原生构建，`llama` 取自上游原版 `llama-cli`，`sync` 与 `prefetch` 使用独立记录过的 Qwen 846 节点兼容构建。

两边从相同的 Qwen2.5-0.5B 检查点转换。输入为 `Once upon` 两个 token，ctx 512，不预热，固定贪心生成 3 个 token。两边输出均为 ` a time,`。单独多生成到 16 个 token 时，第 4 个 token 分别为 ` the` 和 ` there`，见 [token 对照](../../../results/20261226/paired/tokens.csv)。GGUF 侧 ID 由原 tokenizer 对其完整输出重新编码，A7 侧 ID 直接来自 runner。Q4 分组、词表精度、校验、算子、运行时与输出格式都存在差异，跨引擎结果反映端到端系统取舍。单项机制使用同一引擎内部的对照。

## 执行

先按 [FlexInfer 构建步骤](../flexinfer/README.md) 生成 `work/qwen-q4_0.gguf`、`work/bin/llama-cli` 与 `work/bin-qwen846/flexinfer-cli`。从推理仓库根目录执行。准备 A7 紧凑模型和相邻的 `.sums`，不需要备用文件。新建的结果目录不会被覆盖。

~~~sh
b=bench/external/paired
work=/path/to/external/work
m=/path/to/qwen2.5.reference.a7q4c
mkdir -p out
d=$(mktemp -d "$PWD/out/paired.XXXXXX")
paired_block() {
    id=$1
    "$b/run.sh" "$work" "$m" "$d/$id" >"$d/$id.console" 2>&1 || return 1
    cp "$d/$id.console" "$d/$id/raw/runner.txt"
    { date -u "+%FT%TZ"; uptime; } >"$d/$id/raw/host-sample.txt"
}
paired_block b1
# 可在不同时段执行余下两组
paired_block b2
paired_block b3
~~~

每个时段单独启动 128 MiB、512 MiB 两个断网容器，禁止交换，限 CPU 0、1。`memory.max` 是整个 cgroup 的上限，包含测量进程。兼容版 Qwen 单词表已超过 128 MiB，因此低内存档只对比上游 mmap，另加入本机的 B2、B4。高内存档增加兼容版同步和预取。两个档位共享 B0、B3、B6 和原版 mmap。静态 KV 按 512 位置预留 12 MiB，B3、B4 权重上限为 52 MiB。B6 权重与 KV 共用 64 MiB。两边实际预填充都只处理一批 2 个输入。

每个内存档用 6 行平衡拉丁方，所有方法各占每个执行位置一次，每个有序相邻组合出现一次。每次运行前只清理本容器复制的三份测试文件页，并用 mincore 核对驻留页数为零。`wait4` 采集每个进程的用时、峰值 RSS、缺页和块读量。独立的单调时钟从创建进程前量到退出。`wall_vs_llama` 按同一时段、相同上限、同一轮的进程墙钟时间相除，再汇总中位数。各引擎内部的解码时间边界并不完全相同。`inblock` 按 512 字节单位换算，反映 Linux 客户机计费的读取，不能当作物理闪存流量。

完整原始数据以时段为单位保存。每次执行含 `.stdout`、`.stderr` 和 `.meta`。`environment.txt` 和 `build.txt` 保存限制、顺序、模型与程序哈希。`runner.txt` 为另一份命令执行顺序和计时记录。`host-sample.txt` 是主机负载快照，只作环境备注。每个时段另跑两次 16-token 输出检查，排除在计时表之外。

## 复核

归档使用下面的目录结构。重新运行时以样例中的 `$d/report` 作为新目录，沿用相同输入和工具链。`tokens.py` 是唯一需要 Hugging Face tokenizers 的步骤。重算仓库内已有表格无需该依赖。

~~~sh
mkdir -p "$d/report/paired/raw"
cp -R results/20261226/host results/20261226/flexinfer "$d/report/"
for id in b1 b2 b3; do
    cp -R "$d/$id/raw" "$d/report/paired/raw/$id"
done
python3 "$b/tokens.py" /path/to/tokenizer.json "$d/report/paired/raw/b1/512" "$d/report/paired/tokens.csv"
python3 "$b/analyze.py" "$d/report" "$d/report/paired"

# 只核验已入库的数据
python3 "$b/analyze.py" results/20261226 "$d/recheck"
for name in runs blocks medians; do
    cmp "$d/recheck/$name.csv" "results/20261226/paired/$name.csv" || exit 1
done
~~~
