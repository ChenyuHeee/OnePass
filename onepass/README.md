# 单遍预填充与 RV32 四路点积

[文章](../docs/onepass/index.html) · [结果与原始数据](../results/onepass/README.md) · [此前固定分区求解器](../bench/planner/README.md)

`engineering/one-pass` 以 `a2b4ff3` 为基点。分支单独构建 `a7-qwen-onepass`，复用根目录的模型描述、流式读取、完整性校验、量化和单输入点积。原 `a7-qwen`、B0–B6 板测驱动及此前的记录均不改动。以下命令从推理仓库根目录执行。

## 无需设备或模型的复核

~~~sh
make -C onepass all check controls
out/onepass/a7-qwen-onepass --plan 512 17
python3 -B onepass/audit.py
python3 -B onepass/test_record.py
python3 -B onepass/pair.py
~~~

C11、POSIX 线程、Python 3.10 或更新版本即可。`--plan` 把一行字段写到标准错误，不打开权重文件。`check` 的最后一条要求 `--plan 1024 2` 被拒绝。`pair.py` 未传目录时仅检查两个启动顺序，不会打开串口。旧档另用 `python3 bench/memory/verify.py results/20261226` 完整复核。

工程包解压后有额外的 `artifacts` 目录。在根目录运行以下命令可比对 ELF、按地址解出的指令字和原始压缩 PC 轨迹。

~~~sh
python3 -B onepass/audit.py --binaries artifacts/bin --raw-pcs artifacts/pcs
~~~

代码仓库中用可读的连续地址段无损记录 PC 流。程序只执行解码和文件校验，不运行被检查的二进制。`SHA256SUMS` 封存新代码、证据及引用的旧文件。`--seal` 仅用于首次建立新实验清单，已有同名文件时拒绝写入。

## 内存与读取约束

- P 为提示词长度，G 为生成上限。两者为正且 `P + G − 1 ≤ 1024`。这 1,024 个位置是当前程序的容量。首个输出由预填充直接给出，遇到结束词元会提前结束。布局由 P 决定，计划读量按生成到上限估算。
- 显式预算 80 MiB。固定开销最多 8 MiB，包括两块读缓冲、一块故障恢复缓冲、校验表、元数据、输入 ID、栈与分配器余量。地址池最多 72 MiB。这里没有给操作系统页缓存或 RSS 设硬上限。
- [plan.h](plan.h) 的 `placement` 按词表分片取整。记 `C=64 MiB`、`A=72 MiB`、`T=524160`。预填充工作区 `W=34964P`，交还给词表的字节数 `H=ceil(max(0,W−8 MiB)/T)×T`，层区 `D=C−H`。峰值 `max(D+W,C+34964)≤A`。`view` 复用注意力和前馈数组，`to_decode` 只搬最后 3,584 字节。
- 每层分得 `B=4×floor(D/96)` 字节。第 l 层按零编号，已存位置 p 的 K 起点为 `(l+1)B−(p+1)×1024`，V 在其后 512 字节。本轮位置仍在临时数组，等 down 的分片释放后才写入池。历史 KV 不迁移。注意力仍完整遍历每个因果前缀。
- [plan.c](plan.c) 只在预取线程停下时重建分片描述。历史 n 个位置时，每层保留 `floor((B−1024n)/504)×504` 字节的矩阵前缀。最大前缀不超过 gate 末端，因此切口所在行宽恒为 504 字节。不同层之间和末端的对齐空隙共不足 `24×504` 字节。
- 首次词表读取走双缓冲。只有在 [main.c](main.c) 的 `classify` 中，消费者才将已经校验过的前 H 字节复制进退役空间。后续直接命中。两块读缓冲上限各 512 KiB，H 按完整 1,040 行分片增长。
- 同一模型的完整矩阵一次合计 `M=277853184` 字节。空程序缓存、固定的 FP32 历史、逐词生成且无跨请求复用时，每次解码至少重新请求 `M−C+24576n` 字节。实际按整行取整。`--plan` 给出整个请求的 `planned` 和累计差额 `gap`。`--profile` 中 `hit_bytes` 和 `read_bytes` 对应当前前向，`cached`、`kv_used` 与 `slack` 是该次前向完成后的状态。

[bounds.py](bounds.py) 读取已验证的原规划器切换区间，逐一计算所有合法长度的固定分区费用、下界及新布局费用，没有跑 524,800 次模型。每种长度组合的有序摘要与五组完整进程见[覆盖记录](../results/onepass/coverage.csv)。

## 主机推理、恢复和模型路径

主输入是已核验的紧凑 Q4 文件。和它同名加 `.sums` 的逐行校验表必须在旁边，或显式传 `--sums`。主文件为 278,344,704 字节。可用旧 40 字节块格式或紧凑格式作备用。工程包不含模型。真实输入的文件摘要见[历史记录](../results/20261226/deep-reference/inputs.sha256)。

~~~sh
M=/absolute/path/to/reference.a7q4c
W=/absolute/path/to/reference.a7q4
out/onepass/a7-qwen-onepass --profile --new 3 --fallback "$W" "$M" 12522 5193
python3 -B onepass/replay.py out/check-five --model "$M"
python3 -B onepass/replay.py out/check-five
python3 -B onepass/recovery.py out/check-recovery --model "$M" --original "$W" \
    --reference out/check-five/cut-b6.txt
sh onepass/paths.sh "$M" out/check-paths
~~~

输出目录须为新路径。`replay.py` 固定 2/16、64/2、241/3、512/17、1023/2，比较 B6 首填和新版，在 64 与 241 上额外对照同布局标量版本。自动重建字节表，比较每一步的候选行与全词表校验。传入的对照日志需与模型程序同平台。`recovery.py` 先复制到临时文件再翻转位，分别验证无备用文件、紧凑备用、原格式备用。输入不被修改。`paths.sh` 用 [paths.c](paths.c) 逐行核验全部矩阵并记录缩放路径。

[Linux 记录](../results/onepass/portable/x86_64/)采集时使用的两个源文件被归档在 [portable/source](../results/onepass/portable/source/)。随后加入了仅 RV32 启用的汇编分支，服务器重编译后的三个程序摘要与首次采集时全部相同。用 `audit.py` 验证历史快照，用 `replay.py` 验证当前源码新生成的目录。

Linux 上额外检查内存和未定义行为的命令如下。需要已安装对应工具。

~~~sh
valgrind --error-exitcode=97 --leak-check=full --show-leak-kinds=definite out/onepass/check
make -C onepass OUT=../out/safe2 \
    CFLAGS="-O1 -g -fsanitize=undefined -fsanitize-undefined-trap-on-error -fno-omit-frame-pointer" all check
~~~

## RV32 与负结果

[dot4.h](dot4.h) 负责缩放、偏置校正与异常路径。[dot4.S](dot4.S) 在 RV32 上实现四路原始整数累计。`-DONEPASS_PORTABLE` 让 RV32 使用四路 C，`-DONEPASS_SCALAR` 让 [main.c](main.c) 使用同一内存布局的标量点积。默认编译关闭浮点融合。计数使用 [count.c](count.c) 的两组固定输入。

本次交叉工具链为 Buildroot 2025.02.9、GCC 14.3.0、musl、QEMU 10.1（补丁 0）。四份构建日志在仓库中用独立字段记载模拟器版本，原始构建日志及对应压缩轨迹完整保存在工程包的 `artifacts/pcs` 中。已有 Docker 镜像与 Buildroot 卷可沿用，`A7_IMAGE`、`A7_TOOLCHAIN` 可覆盖本地名称。脚本只挂入所需文件，禁用网络和自动拉取。

~~~sh
sh onepass/cross.sh "$M" out/cross
python3 -B onepass/trace.py out/cross/record --binary out/cross/bin/count --create --ranges
python3 -B onepass/trace.py results/onepass/rv32
python3 -B onepass/stage.py portable out/repro-portable
python3 -B onepass/stage.py packed out/repro-packed
python3 -B onepass/stage.py separate out/repro-separate
~~~

`stage.py` 按对应原始构建清单提取源文件并打印复跑命令。`packed` 和 `separate` 只运行内核和地址检查。`trace.py` 对每个承载一条访客指令的翻译块读出 PC，按测试函数入口及实际返回地址切片，使用 ELF 指令字核对调用边界，并计入软件浮点子函数。这是固定数据的动态指令计数。不会据此给出 CPU 周期数、A7 延迟或端到端加速比。

## 下次接板

当前阶段没有新版板测。下面是一个预先固定的对照。板端使用原部署的三个模型文件、原 `a7-qwen` 可执行文件和新版 RV32 程序。两者均为冷启动请求、首次填充、同一份 64 token 输入、两个输出。不会重刷 FPGA 或改写既有程序。通过串口将小文件送入单独的临时目录。一次运行时间较长，确认板子持续供电后再启动。

~~~sh
S=out/a7-pair
U=bench/memory/uart.py
python3 "$U" "$S" init
python3 "$U" "$S" push artifacts/bin/b6 b6
python3 "$U" "$S" push artifacts/bin/rv32/a7-qwen-onepass new
python3 "$U" "$S" push onepass/board.sh board.sh
python3 "$U" "$S" start board.sh pair ab
python3 "$U" "$S" status pair
~~~

沿用已有的 `A7_UART` 和 pyserial。需要第二种顺序时，在新标签下使用 `ba`。每轮完成独立进程后才备份至 SD 的唯一新目录并比较摘要，备份时间排除在进程计时外。运行中的进程遇到断电将丢失未完成的那一份。等 `status` 显示退出码为零，再取回原始文件。

~~~sh
python3 "$U" "$S" fetch pair.console pair.rc pair-b6.txt pair-new.txt
python3 -B onepass/pair.py "$S"
~~~

脚本核对程序身份、实际参数、两个 RV32 输出、每步字节计数、系统配置与设备扇区计数。SD 单独取回的目录应含 `inputs.sha256` 和两个进程日志。串口目录额外核对原始文件与控制台摘要。若标签有改动，传 `--label`。只在相同板卡、模型和设置下解释时间。单次配对可检查路径，估计速度还需要考虑运行顺序和波动。

## 离线文章

[单文件 HTML](../docs/onepass/index.html) 内嵌三张 SVG 和一份计算演示。Markdown 与同目录三张图可单独拿去写博客，无发布日期和私有工作区地址。重建使用 Python Markdown 3.6，交互数字检查额外使用 Node.js。

~~~sh
python3 -B docs/onepass/build.py --check
python3 -B docs/onepass/validate.py
~~~

去掉 `--check` 可按源文件重新生成离线页面和插图。
