# 逐层权重与 KV 实验复现

[结论和范围](../../results/20261226/kv-index/README.md) · [逐层报告](../../results/20261226/kv-index/report.html) · [主推理实验](../memory/README.md)

所有命令从独立仓库根目录执行。生产用的 `run.c`、`stream.c`、`layout.c` 和 A7 主程序保持不变。实验通过临时副本插入观测、改变解码或替换放置策略。运行器和脚本有身份校验，发现源文件或输入不一致时应先检查版本。

## 离线复核

只需 Python 3.10 及以上标准库，原始模型与板子均可离线。第一条重算保留的表格。第二条还检查单独随附的八份状态记录，依赖 NumPy，原环境为 2.3.5。最后一条是边界和反例测试。

~~~sh
r=results/20261226
python3 bench/kv/verify_kv.py "$r" --host-only
python3 bench/kv/verify_kv.py "$r" --host-only --states ../kv-states
python3 bench/kv/test_kv.py
~~~

`--host-only` 只核对主机实验、逐层放置和板端程序校准。省略此参数时还会复核主推理在 A7 的逐层记录与展示数据。本次单独注意力内核仅有编译校准。例中的状态目录指解压后的同级文件夹。都只在临时目录重新生成表格。

可选执行 `node bench/kv/test_readers.cjs`。该脚本用 Node 的标准库检查主报告、逐层报告和[策略计算器](../../results/20261226/planner/report.html)的静态目标、运行时生成的链接、数据范围及交互切换。它不测量浏览器中实际排版和颜色。

## 采集与复算

以下产生新记录，不改已归档结果。需要原始 Qwen 紧凑权重、相邻的行校验文件及原版 tokenizer。短故事与板端 64 个输入相同。输入构造脚本需要 tokenizers 0.22.1，也可以使用归档的输入 ID。编译用本机 C11 编译器。Mac 采样使用 `-O3` 且沿用编译器的浮点收缩设置，板端程序使用 `-ffp-contract=off`。两种构建分别核验自身的完整精度参考。

~~~sh
b=bench/kv
d=out/kv-experiment
m=/path/to/reference.a7q4c
f=/path/to/reference.a7q4
tok=/path/to/tokenizer.json
python3 "$b/inputs.py" "$tok" "$d/inputs"
python3 "$b/capture.py" "$m" "$d/inputs" "$d/exploration"
x="$d/exploration"
python3 "$b/measure.py" "$x/raw" "$x" "$x/masks"
python3 "$b/decode.py" "$m" "$x/raw" "$x" "$x/decodes"
python3 "$b/layerprobe.py" "$m" "$x" "$x" "$x/layer-runs"
python3 "$b/redistribute.py" "$m" "$x" "$x" "$x/weights/raw"
python3 "$b/holdout.py" "$d/frozen-inputs" --tokenizer "$tok" --model "$m" --out "$d/frozen"
~~~

- `capture.py` 分别编译原版和观测版。写入的状态文件为小端 FP32。预填充按每批八个输入、层号、批内位置排列。每行依次记录 128 维 K 和 V。解码逐步逐层先记录新增 K/V，随后每个头依次记录 64 维旋转后查询、全部历史点积分数、64 维输出。每个文件有 SHA-256，权重本身不写入。每组的两个版本必须具有相同的生成、前五名和全词表校验值。
- `measure.py` 使用这些状态按原顺序复核 QK、PV。Q4 每个通道用预填充的最小值和最大值，行间共享范围。尾部追加行裁剪到同一范围。FP32 代理分数仅用于挑候选。精排使用 C 原始分数。掩码按 KV 头合并，十六进制整数的低位对应早期位置。每行含 14 个头的保留质量和精确前 k 名上界。 `pv_relative_l2` 是合并全部样本的误差平方和与参考平方和之比的平方根。每个局部层的块比率等权平均。偏移 8 字节、2 KiB 的测算按单层请求独立计数。
- `decode.py` 与 `shadow.h` 用同一预填充恢复前缀，每种模式独立启动。固定历史时连续喂入完整精度参考 token，记录全词表负对数似然。自由生成时使用本组预测作为下一步输入。控制组与分组遍历须复现全部原始校验值。筛选版额外执行完整注意力供参考，并重新计算索引。禁止用这些日志中的墙钟报告稀疏推理速度。
- `layerprobe.py` 与 `tier.h` 在同一 B6 池内真正按层改变行宽。BF16 按最近偶数舍入，保留所有位置。压缩组仍向原分配器申请整 96 KiB 的倍数。分片驱逐逐步核对。临时检验数组及影子计算未计入 64 MiB 的权重和 KV 预算。只作数值和字节验证。
- `redistribute.py` 与 `balance.h` 使用相同的分片大小序列，优先分给累计常驻字节数较少的层。相同时按已分配片数、层号、片号破同分。 `weights.py` 另用 Python 从分片表复算分配并逐一核对。三次完整推理覆盖预填充阶段，另做十二次固定历史的同精度解码。
- `holdout.py` 在选择层之后对四条新输入单独采集与对照。标签、层号和输入在推理前固定。全部是自建文本，不使用外部投稿材料。

## 逐层分开选择 K 和 V 的精度

[预先固定的比较方法](../../results/20261226/kv-index/split/DESIGN.md)需要前文六条长输入的状态。归档已包含通过验证的前缀和参考 ID 对应关系。复算只需解开两份独立数据包，分别得到 `kv-states` 和 `split-logits`。将两者放在推理仓库旁边，从仓库根目录执行以下命令。

~~~sh
python3 bench/kv/verify_kv.py results/20261226 --host-only --states ../kv-states --logits ../split-logits
~~~

若要重新生成，准备匹配的紧凑权重与校验表，使用 Mac 本机的 NumPy 及 C 编译器。新建结果目录，第一轮自动比较 48 个单项与对照。第二轮从第一轮的度量重新选定 24 个项，执行六种等容量方案与两个端点。为便于追溯，脚本禁止覆盖已有试验目录。

~~~sh
r=results/20261226/kv-index
t=out/new-split
python3 bench/kv/split.py "$r" "$m" ../kv-states "$t/pilot" "$t/split-logits"
python3 bench/kv/split.py "$r" "$m" ../kv-states "$t/paired" "$t/split-logits" --pilot "$t/pilot"
~~~

每份 `.f32` 是按解码步排列的 151,936 个小端 FP32 logits。文件名来自全部原始字节的 SHA-256。相同内容共用一份。[试验表](../../results/20261226/kv-index/split/trials.csv)中两列摘要分别指向固定历史与自由生成的文件。日志中的 `vocabulary` 行记录维度和摘要。每步先独立检查按词表顺序计算的两个 32 位累加值、首选 ID 和目标负对数似然，再以双精度复算固定历史下的 KL 与总变差距离。两种生成一旦使用不同历史，不再逐步比较分布。

原始输入和预填充为先前版本，主程序未作修改。生成新实验树时使用原有的 `raw`、`layer-runs`、`holdout` 以及模型的 `tiles.csv`，新生成的 `pilot` 和 `paired` 放在新树的 `kv-index/split/`。执行 `python3 bench/kv/splitcheck.py 新结果树 --logits "$t/split-logits" --out "$t/tables"`。该脚本还能核对全精度与全层 BF16 相对于此前实现的完整校验值。

## 内存检查

对同一份长中文前缀，使用 Linux ARM64 的 GCC 15.2 和 ASan、UBSan，搭配按字节均衡的常驻顺序，复核分组注意力、两种挑选方式以及四种逐层组合。[七次完整日志](../../results/20261226/kv-index/sanitizer/)保留 151 个分片的放置、每步的 KV 容量、权重读量、输出和退出码。共 56 次解码。Mac 上的检查运行库在进入主函数前超时，归档的是 Linux 成功运行的数据。两种平台浮点计算可能不同，分组和常规遍历在同一 Linux 构建设置下比较全词表校验值。

以下使用解压得到的状态和匹配的模型及校验文件。在 Linux 仓库根目录执行，`$m` 指向文件名为 `reference.a7q4c` 的模型。重新运行会产生新的时间和主机状态数据。

~~~sh
python3 bench/kv/check_host.py results/20261226 "$m" ../kv-states out/kv-asan
python3 bench/kv/check_split.py results/20261226/kv-index "$m" ../kv-states out/kv-split-asan
~~~

## 独立 A7 注意力计时

这是可选的复现实验。此次按解析模型选择策略，未在实板启动独立内核计时。

`loops.py` 从原注意力循环和七头合并版本各生成 FP32 与 BF16 两个分支。`micro.c` 从本地模型读取经校验的第一层 Q/K/V 投影，使用与 1,024 位置容量实验相同的八个输入按周期重复，按各位置的 RoPE 生成第一层 KV。计时前核对原函数与抽出的 FP32 循环，并在每种精度内逐位比较 896 维输出。四轮轮换顺序平衡每个顺位和相邻组合。记录的时钟仅覆盖单层 QK、softmax、PV 与需要的 BF16 展开。每一长度先各运行一次校验，不纳入四轮计时。

主机上用本地离线工具链构建，权重只读。以下 `uart`、`collect` 与会话目录沿用[主实验说明](../memory/README.md)。在主测量和 SD 归档核验结束后再传输。独立实验只写会话临时目录。不可把模拟器耗时计入 A7 结果。

~~~sh
bench/kv/build.sh "$m" "$f" "$d/cross"
uart push "$d/cross/bin/kv-kernel" kv-kernel
uart push bench/kv/board.sh kv.sh
uart start kv.sh kv
uart status kv
collect kv
~~~

在新结果树中将 `cross/raw/` 放在 `kv-index/kernel/validation/`，把 `kv.rc`、`kv.console`、`kv-kernel.txt` 放在 `kv-index/kernel/board/`。运行 `python3 bench/kv/microcheck.py "$r" --out "$d/check"`，用 QEMU 同一 RV32 可执行文件的 6 个输出摘要核验，按轮配对统计时间差。主机校准有 ASan 与 UBSan，日志也保留。
