# FlexInfer 单独复现

**跑通了作者原版的 4 位流式推理。** 同一份 SmolLM2-360M Q4_0，192 MiB 上限时，预取将解码中位数由同步读取的 64.26 ms/token 降至 40.25，mmap 为 154.65。上限改为 512 MiB 后，mmap 达到 31.52，快于预取的 42.27。该结论限于本机 Linux 虚拟环境。下文的 Qwen 结果使用了兼容改动。

[复现命令](../../../bench/external/flexinfer/README.md) · [原始数据](raw/) · [逐次记录](runs.csv) · [统计表](medians.csv) · [系统调用](traces.csv) · [官方基准](upstream.csv) · [诊断记录](diagnostics.csv)

## 实验条件

- 作者 [MarmotTech/FlexInfer 20084147](https://github.com/MarmotTech/FlexInfer/tree/20084147b094aaf4f948303162934c862fcfc605)，同源 `llama-cli` 对比 `flexinfer-cli -tp 0` 和 `-tp 1`。原版 SmolLM2 全部使用 [原版构建](raw/cmake.txt)。复现对象是公开代码的运行机制和受限内存下的趋势。[论文实验](https://2025.euromlsys.eu/pdf/euromlsys25-38.pdf#page=5) 的模型、服务器、存储和线程数与此不同。
- Mac 上 Linux 6.12.72 ARM64 容器，CPU 0、1 可用，计算线程 1，预取组增加 1 个读线程。各组固定 cgroup v2 上限并禁用交换。上游参数 `-am` 用 GiB 做内部规划，实际内存边界由 cgroup 控制。比如 360M 组设置 `-am 0.42450`，扣除运行时和 KV 预留后，权重预算约 124.69 MiB。两档均保持相同规划。
- 每次启动新进程。每个模型的三条路径轮换全部 6 种顺序，每组 6 个样本。无预热，贪心，提示 `Once upon` 两个 token，生成 16 个 token，取每次 15 步解码的平均值，再跨 6 次取中位数。原始 `load time` 包含第一次求值，不与 `prompt eval time` 相加。
- 每次用 `mincore` 检查 Linux 客户机内模型文件驻留页为 0。虚拟磁盘的宿主缓存未清空。读量来自进程 `ru_inblock × 512`，反映客户机块 I/O 记账。每行的时间、RSS 与读量各自取中位数。同一模型 16-token 输出在各配置中逐字节一致。全量记录包含首轮慢样本。
- 文件大小分别为 219.02 MiB、258.44 MiB、336.37 MiB。Q4_0 是作者量化命令选择的格式，两个 Q4 模型的词表实际为 Q8_0。SmolLM2-135M 用 F16。不同模型间不可直接比较耗时。

## 90 次独立 CLI 计时

| 模型 / cgroup | mmap | 同步 | 预取 | 单位 |
|---|---:|---:|---:|---|
| 原版 360M Q4_0 / 192 MiB | 154.65 | 64.26 | **40.25** | ms/token |
| 原版 360M Q4_0 / 512 MiB | **31.52** | 62.85 | 42.27 | ms/token |
| 原版 135M F16 / 224 MiB | 164.37 | **50.01** | 53.51 | ms/token |
| 原版 135M F16 / 512 MiB | **16.06** | 51.10 | 53.56 | ms/token |
| 兼容版 Qwen2.5-0.5B Q4_0 / 512 MiB | **40.00** | 60.61 | 43.56 | ms/token |

360M 低内存组预取与 mmap 的中位耗时比约 1∶3.84，6 轮均胜过 mmap，5 轮胜过同步。预取范围 39.15–127.46 ms/token，首轮变慢明显。mmap 的每进程读量从低内存的 3700.06 MiB 降至高内存的 219.02 MiB。预取两档均约 2608.83 MiB，低内存的峰值 RSS 中位数为 172.82 MiB，锁页 109.61 MiB。135M F16 低内存组的预取在 6 轮中都慢于同步。能从流式管理中获益并不保证增加读线程能进一步提速。

独立运行 [作者原版 bench](raw/upstream/) 复核 360M 低内存组。程序使用合成 token 和内置预热，每项 3 次，以下为程序报告的算术均值。pp16 与 tg16 各按 16 位置规划 KV，因此 `-am` 调整为 0.4055791，以维持同一可用权重预算及同一驻留计划。上游日志把该 32 层模型归为 `llama 3B`，识别输入应以 [权重哈希](raw/upstream/environment.txt) 及 [官方检查点](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/model.safetensors) 为准。

| 作者原版基准 | mmap | 同步 | 预取 |
|---|---:|---:|---:|
| pp16，token/s | 30.50 | 35.98 | 35.19 |
| tg16，token/s | 6.56 | 15.88 | 21.54 |

## 核实读取路径

另有 9 次短推理使用 strace，不进入计时表。[360M 预取记录](raw/smol360-trace192/r01-prefetch.trace) 中以 `O_DIRECT` 打开 GGUF，2 个线程 ID 执行 607 次 pread，137 次 mlock 成功，所有模型读取按 4096 字节对齐且完整返回。同步组只有 1 个线程执行 pread。预取的两个读取者包括主线程的常驻初始化。上游参数打印为 `attention=2.6` 表示每层保留 2 个，另有 6 层多留一个。这是整数配额和余数。

## 失败和兼容边界

- Qwen 原版 [0.5 GiB](raw/probe/prefetch.stderr) 下同一个词表被输入和输出各分配一次，仅两份对齐数据就占约 276 MiB。规划打印的有效权重预算约 216 MiB，随后申请失败，剩余量出现无符号下溢。即使一份也大于 A7 的 128 MiB 物理内存。
- 原版 [0.65 GiB](raw/window/prefetch.stderr) 报告 846 个图节点，两条流式路径均以 139 退出。[上游源码](https://github.com/MarmotTech/FlexInfer/blob/20084147b094aaf4f948303162934c862fcfc605/ggml/src/ggml.c#L20047-L20108) 要求节点数大于 900 才会执行释放、预取等待和同步填充。原版 [0.8 GiB](raw/full/prefetch.stderr) 成功，但实际预取线程为 0，所有权重常驻。
- 仅将这三处门槛改为 800 的[兼容版](raw/cmake-qwen846.txt)，在 0.65 下 [3-token 测试](raw/patched/prefetch.stderr) 通过，但 [16-token 测试](raw/qwen-compatible/r01-prefetch.stderr) 在 `blk.23.attn_output.weight` 缺 91,776 字节。改为 [0.652 GiB](raw/qwen-652/r01-prefetch.stderr) 后，预取线程数为 1，使用后释放，三种模式共 18 次全部通过。该配置改变了驻留集合及余量，无法单独把失败归因于输出长度。这个阈值只用于本机兼容实验。
- 135M 默认 Q4_0 在[预算探测](raw/smol-budget/)中出现分配失败，改用 F16 后四个试验预算均可执行。360M Q4_0 的 [0.44500](raw/smol360-budget/0.44500.stderr) 也失败，0.42450 通过。分配器实际按页取整，计划按张量字节计费，预算变大也可能改变锁定数量。采样失败的组合保留原始输出和退出状态，未并入正式计时表。
- 没有在开发板执行原版 FlexInfer。A7 引擎以行分片流式处理绑定词表，B4/B5 采用等字节分层常驻。它们与原版算法的整张量锁页、三层窗口及直接读具有不同的存储和内存约束。
