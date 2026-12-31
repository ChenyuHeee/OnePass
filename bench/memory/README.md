# 在 Nexys A7 上复现 B0–B6

命令从本仓库根目录运行。[结果和原始数据](../../results/20261226/) 与 [FlexInfer 复现](../external/flexinfer/README.md) 分开保存。已部署的 SD 卡应含同一来源的紧凑矩阵、行校验表和原格式备用权重。已有数据可以离线复核，重跑模型才需要这些大文件。

## 从原始记录重算

~~~sh
python3 bench/memory/verify.py results/20261226
python3 bench/memory/verify.py results/20261226 --checkpoint
python3 bench/memory/test_audit.py
python3 bench/slots/test_probe.py
python3 bench/kv/test_kv.py
python3 bench/planner/test_plan.py
~~~

主结果按[本轮板测范围](../../results/20261226/board-scope.txt)核对 70 次完整推理、三轮长输入、两次启动留下的 SD 备份、分层 KV 数据和[解析最优策略](../planner/README.md)。缓冲槽诊断和单独的注意力内核均只保留主机及 RV32 模拟校准。验证器对两者排除实板日志，防止把部分诊断当成已完成的数据。`--checkpoint` 另外按 `CHECKPOINT.sha256` 重建[12 月 27 日阶段归档](../../results/20261226/checkpoint/README.md)，复核当时 64 次已结束组的记录、3 次长输入及 5 个快照。

离线复核只用 Python 3.10+ 标准库。校验清单、每轮 SHA-256、退出码、提示词与配置、逐阶段内存和权重字节数、三套主机输出、板上输出、布局和恢复偏移。重建的 CSV 在临时目录与仓库存档逐字节比较，并核对[离线实验页](../../results/20261226/report.html)。外部复现和[同机对照](../external/paired/README.md)独立分析。后四条命令覆盖异常输入、缺损记录和地址边界。若另有八份前缀状态和 151 份全词表输出，见[原始张量复算](../kv/README.md)。

有另外保存的 RV32 数学函数原始轨迹时，可给第一条命令追加 `--trace /path/to/calls.bin`。校验程序会检查 32,605,952 字节的长度、两份构建记录中的 SHA-256、各函数调用总数，并以调用序号回查两份差异表中的 12,595 条输入和结果。[二进制格式和实验解释](../../results/20261226/NUMERICS.md)

## 运行参数

| 参数 | 用途 |
| --- | --- |
| `--policy B0` 到 `--policy B6` | 选择[读取方式](../../stream.c)与[常驻布局](../../layout.c)。逐组命令见下文 |
| `--ctx` | 设置可用的上下文位置上限 |
| `--cache-mib`、`--pool-kib` | 限制初始常驻量和 B6 的共享池总量。省略后者时沿用前者的容量 |
| `--fill eager`、`chunk`、`first` | 分别选择启动时预装、按块预装和首次前向填充 |
| `--budget-mib` | 检查显式分配估计，实际驻留量另看进程记录 |
| `--make-layout`、`--layout` | B5 创建或使用重排文件。创建时指定新文件名，保留原模型和行校验表 |

完整参数由[运行程序](../../run.c)解析。各策略的设计和对照见[技术报告](../../docs/onepass/article.md)。

## 编译和主机验证

Mac 或 Linux 上需要 C11、pthread、make 和 Python。主机完整检查额外需要与归档相符的权重及校验表。`out/` 在本仓库内已被忽略。以下脚本拒绝复用已有输出目录。测试在临时副本上注入错误。

~~~sh
mkdir -p out
d=$(mktemp -d "$PWD/out/memory.XXXXXX")
m=/path/to/qwen2.5.reference.a7q4c
f=/path/to/qwen2.5.reference.a7q4
make OUT="$d/check" check
bench/memory/host-check.sh native "$m" "$f" "$d/native"
python3 bench/memory/formats.py "$d/formats" "$d/native/host" --bin "$d/native/bin" --compact "$m" --original "$f"
python3 bench/memory/matched.py "$d/native/bin/a7-qwen" "$m" "$f" "$d/matched-host"
python3 bench/memory/matched.py "$d/native/bin/a7-qwen" "$m" "$f" "$d/sustained-host" --sustain
python3 bench/memory/context.py "$d/context" --runner "$d/native/bin/a7-qwen" --model "$m"
cmp "$d/native/tiles.csv" results/20261226/tiles.csv
~~~

`make check` 无需权重，覆盖点积、部分前向、预取同步、布局、KV 增长及两处行损坏。`native` 运行完整模型，检查新旧路径、多种填充、异常预算、损坏及截断的布局文件，并导出 603 个分片的布局。`formats.py` 在原格式与紧凑格式上分别执行 B0–B6，覆盖 16 到 2,048 KiB 的分片、单页 KV 池和禁止覆盖布局文件。`matched.py` 原样调用同一份 `matched.sh` 跑一轮，不请求清文件缓存。`context.py` 用重复的固定 token 序列，真实写入 1,023 个输入位置和 1 个解码位置。主机数据用于正确性和字节量验证，Mac 上没有 Linux 的文件页丢弃接口。

Linux 容器检查使用本地镜像，`asan` 同时启用 AddressSanitizer 与 UndefinedBehaviorSanitizer，`tsan` 使用 clang-19 的 ThreadSanitizer。两个配置分别编译，运行合成测试和真实模型。交叉编译使用只读 Buildroot 卷。容器禁用网络，可用 `A7_IMAGE`、`A7_TOOLCHAIN` 指定已有镜像与卷。

~~~sh
# PYTHON 指向已经安装 pyserial 的本机解释器。构建环境单独归档。
PYTHON=python3 bench/memory/environment.sh > "$d/build-host.txt"
bench/memory/host-check.sh asan "$m" "$f" "$d/asan"
bench/memory/host-check.sh tsan "$m" "$f" "$d/tsan"
bench/memory/cross.sh "$d/rv32"
bench/memory/oracle.sh "$d/rv32/a7-qwen" "$m" "$d/oracle"
bench/memory/deep-reference.sh "$d/rv32/a7-qwen" "$m" "$f" "$d/deep-reference"
bench/memory/reference.sh "$m" "$d/reference"
# 以下由 Mac 运行，只对临时源码副本插桩
bench/memory/math.sh "$m" "$d/math"
~~~

`oracle.sh` 用容器内的 qemu-riscv32 执行相同 ELF。短测试的参考值也在 Mac 上验证。对 16 个输出的长解码，板端每步必须匹配 RV32 无权重缓存的 B1，另检查所有主机的贪心 ID。`reference.sh` 通过 [legacy.py](legacy.py) 还原提交 `191fd0a` 中构建所需的 9 个文件，按 SHA-256 逐项核对后再交叉检查，无需早期 Git 历史。`math.sh` 记录完整函数调用，校验输入位模式再回放返回值，详见[跨平台数值复核](../../results/20261226/NUMERICS.md)。数值检查与实板计时分开。

## 通过 USB 运行

板子需已启动到 BusyBox shell 或本项目的 root 登录提示符。使用 115200 波特率串口，占用该串口的监视程序须先退出。Python 需要 pyserial。串口名只从环境或命令行读取。默认目录为 `/mnt/sd/workspace/qwen-a7`，文件名为 `qwen2.5.reference.a7q4c`、同名 `.sums` 和 `qwen2.5.reference.a7q4`。B5 额外需要约 266 MiB 可写 exFAT 空间。固件和原始模型保持原样。板子断电会清空 `/tmp` 中的记录，完成后及时取回。

~~~sh
export A7_UART=/dev/cu.YOUR_PORT
export PYTHON=python3
s="$d/serial"
bench/memory/stage.sh "$d/rv32/a7-qwen" "$s"
uart() { "$PYTHON" bench/memory/uart.py "$s" "$@"; }
collect() { "$PYTHON" bench/memory/collect.py "$s" "$1"; }
uart status system
collect system
~~~

新会话会先采集 `system`。本次实测在 core 结束与 extra 开始之间补采，板上 BusyBox 没有 `stat`，因此第一次环境采集返回 127。[原脚本和失败输出](../../results/20261226/board/attempts/)已保留。换用 `ls -ln` 后以新文件名运行，成功的[板端快照](../../results/20261226/board/system2.console)记录了模型大小、行校验索引、实际 ELF 和四份脚本的 SHA-256。权重本体的 SHA-256 来自[主机输入清单](../../results/20261226/host/inputs.sha256)。板上推理另有逐行校验。

每个 `start` 均为后台任务，输出保存在板端临时目录。运行期间不用保持串口连接。`status` 显示最近进度，`collect` 可重复调用，跳过已经校验的记录。只有套件结束后才会取回 `.rc` 和 `.console`。每组完成、退出值为 0 后再开始下一组。`.running` 防止同一会话同时运行两个任务。发生异常先保存原始记录，重跑使用新标签或新会话。

对可能跨越多小时的运行，可在轮次之间用 `"$PYTHON" bench/memory/collect.py "$s" deep --snapshot` 额外保留当时的控制台。将 `deep` 替换为实际组名。带校验的快照位于本地 `checkpoints/组名/`，以 `.partial` 结尾，不会当作完成记录。取得完整控制台时逐份核对快照是否仍为其原始前缀。

~~~sh
uart start board.sh prepare prepare
# 等到 status 显示 rc=0 后取回，每个运行组都按此顺序执行
uart status prepare
collect prepare
test "$(cat "$s/prepare.rc")" = 0 && uart start suite.sh core r1 r2 r3
~~~

~~~sh
uart status core
collect core
test "$(cat "$s/core.rc")" = 0
~~~

### 独立会话与断电保护

本轮 core 完成后发生一次[开发板重启](../../results/20261226/board/interrupted/README.md)。重启前已经取回、校验并归档了全部 core 数据。只保存了两次的旧 extra 组单列，不进入正式统计。以下步骤与完整重跑使用的驱动一致。新实验无需重启开发板。可在第一会话已结束后直接创建第二会话。

[persist.py](persist.py) 从原驱动生成副本，只在每份日志计算 SHA-256 后增加一条调用。[save.sh](save.sh) 在进程退出后复制、读回核对并同步写盘。套件结束后另存控制台和退出码。目录名为 `$A7_MODEL_DIR/会话目录名.records`，已存在时终止。主程序、模型和参数保持一致。备份时间在两次计时之间。新会话无需再次创建 B5 的大文件。

~~~sh
first_session="$s"
s="$d/protected"
src="$d/protected-drivers"
python3 bench/memory/persist.py "$src"
uart init
uart push "$d/rv32/a7-qwen" runner
for file in save.sh board.sh suite.sh matched.sh system.sh deep.sh slots.sh; do
    uart push "$src/$file" "$file"
done
uart start save.sh restart system.sh
# 等待 restart 结束再继续
uart status restart
collect restart
test "$(cat "$s/restart.rc")" = 0 && uart start save.sh extra suite.sh x1 x2 x3
~~~

~~~sh
uart status extra
collect extra
test "$(cat "$s/extra.rc")" = 0 && uart start save.sh matched matched.sh w1 w2 w3
~~~

~~~sh
uart status matched
collect matched
test "$(cat "$s/matched.rc")" = 0 && uart start save.sh sustain matched.sh d1 d2 d3 d4
~~~

~~~sh
uart status sustain
collect sustain
test "$(cat "$s/sustain.rc")" = 0 && uart start save.sh deep deep.sh h1 h2 h3
# 等待六次运行结束，按轮取回已完成的记录
uart status deep
collect deep
~~~

所有板测用 `--profile --cold --tile-kib 512 --budget-mib 80`。`--cold` 对本次文件请求 `POSIX_FADV_DONTNEED`，不进行全机 drop_caches，也不保证全设备冷启动。顺序见 [suite.sh](suite.sh)、[board.sh](board.sh) 和 [matched.sh](matched.sh)。

| 组 | 输入 → 输出个数 | 单轮配置 | 隔离的问题 |
| --- | --- | --- | --- |
| core | 2 → 3 | B0–B6，ctx 16，batch 4 | 映射、单缓冲、预取、常驻、重排与共享池 |
| extra | 2 → 3 | B3 first、chunk | 与 core B3 的 eager 对比启动代价 |
| extra | 8 → 2 | long4、long8 | B3 预填充 4 或 8 个 token 一批 |
| extra | 8 → 2 | long6、long6first | B6 65,400 KiB，使用第 9 个位置时触发驱逐，比较预装方式 |
| matched | 16 → 2 | wide4、wide6c、wide6 | 均为 ctx 1024、batch 8、权重和 KV 共 64 MiB。B4 静态 40+24 MiB、B6 权重上限 40 MiB、B6 权重可借用空闲 KV 空间 |
| sustain | 2 → 16 | seq2、seq3、seq4first、seq6first | ctx 32、batch 4，比较 B2 无常驻、B3 预装前缀、B4 与 B6 首次前向填充。四轮平衡顺序，每次有 15 步解码 |
| deep | 64 → 2 | deep4、deep6 | [延长同一条提示至 64 个 token](deep.sh)。与 matched 相同的两种 64 MiB 预算方案，分 8 批预填充，实际写入 65 个 KV 位置 |

另有[缓冲区轮换诊断](../slots/README.md)，使用独立程序和日志。此次只保留校准。长输入前两轮与第三轮分属两次启动，查看[跨重启恢复与回读证据](../../results/20261226/board/resume/README.md)。下方命令适用于从头连续完成一套新测量，不会重建丢失的收尾标记。

## 汇总一套新测量

~~~sh
mkdir -p "$d/report/board"
cp "$first_session"/core-*.txt "$first_session"/core.console "$first_session"/core.rc \
   "$first_session"/prepare.console "$first_session"/prepare.rc "$d/report/board/"
cp "$s"/*.rc "$s"/*.console "$s"/*.txt "$d/report/board/"
cp -R "$d/native/host" "$d/matched-host" "$d/sustained-host" "$d/oracle" "$d/deep-reference" "$d/native/tiles.csv" "$d/report/"
python3 bench/memory/analyze.py "$d/report/board" "$d/report" --suite core extra matched deep --repeats 3
python3 bench/memory/detail.py "$d/report"
python3 bench/memory/analyze.py "$d/report/board" "$d/report/sustained" --suite sustain --repeats 4
python3 bench/memory/detail.py "$d/report" --out "$d/report/sustained"
python3 bench/memory/effects.py "$d/report"
cp -R "$d/context" "$d/report/"
python3 bench/memory/report.py "$d/report"
~~~

- `runs.csv` 每次启动一行。`medians.csv` 先求本次解码各步的平均秒数，再取三次独立启动的中位数和范围。首 token 包含初始化与全部预填充。`first_token_s` 从程序内部的计时起点算起，模型打包、串口传输和 shell 启动另计。
- `phases.csv` 按实际步记录。非最终预填充只有 24 层矩阵，最终预填充与解码还含全词表。`read_bytes`、`hit_bytes` 和 `mapped_bytes` 为逻辑权重流量，不含预装、向量、输入行、校验表和异常重读。MMC 设备差值包含整个系统的读取，按 512 字节扇区换算。`peak_rss_mib` 来自 getrusage，`min_available_mib` 仅为各快照的最小值。
- `read_s` 可与计算重叠，`wait_s` 包含等待与异常恢复，B0 缺页耗时可计入 `check_s`。`vocab_s` 与校验和点积等字段有重叠，不能把这些耗时相加。`layers.csv` 的第一层计时也包含该阶段准备工作，词表单列。
- `tiles.csv` 由实际 C 布局器导出，-1 表示未常驻，层 0 为词表。`placement.csv` 中的连续段按逻辑文件字节相邻性计数，未测量 SD 卡物理碎片。`recoveries.csv` 按异常行记录，`retries` 是重读次数，同一行可能多次重读。行校验异常本身不足以定位硬件根因。
- 原始 `TOKEN` 行保留前五名及显示精度。`logits` 是按词表顺序对 FP32 位模式累加的两个 32 位校验值。它比只比较前五名覆盖更广，但仍可能碰撞。文件传输和归档使用独立的 SHA-256。

## 如何读同轮对照

[effects.py](effects.py) 只在同一实验组、同一轮、相同输入和输出长度内配对。[分析表](../../results/20261226/analysis/)中的统计量均可从阶段和逐次数据重新计算。

- `effects.csv` 的 `paired_pct` 先按轮计算 `100 × (variant / base − 1)` 再取中位数。`lower` 统计新配置读数更小的轮数。`min_pct` 和 `max_pct` 给出实测范围。相同输入的 core 和 extra 处在不同时间段，不将它们配对。
- `balance.csv` 逐解码步计算 24 层的最大耗时差与变异系数，再取各步中位数。变异系数为总体标准差除以均值。另列去掉第 1 层的结果，以减小准备工作对分布的影响。`mmc_reads` 为解码单步的设备完成读请求数中位数。
- `positions.csv` 按配置和前向起始位置汇总，`positions` 是该次结束后已经写入 KV 的位置数。`kv_used` 记录有效字节，`kv_reserved_bytes` 是静态路径按上下文上限预留的字节或 B6 已申请的整页字节。`cached_bytes` 是本次结束时的常驻矩阵字节，首次前向填充时也会增加，即使命中量为零。各轮的容量、累计驱逐片数、逻辑流量和全词表校验须一致。耗时、读卡量及阶段结束时 RSS 取各轮中位数。没有投影词表的中间批不写 `logits`。
- `row-checks.csv` 用主计算路径访问的矩阵行数作分母。每次完整前向访问 456,064 行，不投影词表的中间批访问 304,128 行。重复校验、预装、输入 embedding 和向量不计入分母。异常按进入恢复路径的行计，包括同一行在不同步骤多次发生。按原始文件偏移去重后列出 `distinct_canonical`。`resident` 包含正在填充常驻区的行，`hit` 仅含命中已有常驻数据的行。该比例不能解释为 SD 卡硬件误码率。
- `generation.csv` 将首 token 计时与后续相应步的 `elapsed` 累加，便于观察生成长度与缓存启动成本的关系。每个长度取独立启动之间的中位数。中间长度复用同一次运行的前缀。这个和略去解码步之间的日志和快照时间，完整请求耗时以 `runs.csv` 的 `total_s` 为准。
- `generation-pairs.csv` 按输出位置在同轮比较累计用时，`delta_s` 为各轮差值的中位数。`lower` 只计严格更短的轮次。见[四轮连续解码结果](../../results/20261226/sustained/README.md)。
