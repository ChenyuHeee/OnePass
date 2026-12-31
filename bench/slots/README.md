# 将缓冲区轮换与并发预取拆开测量

本轮只保存基于[主实验原始记录](../../results/20261226/slots/core-offsets.csv)的偏移分析、完整的主机故障注入和模拟校准。独立四组诊断没有在 A7 执行。下文的上板命令供另行排查时使用。

核心实验中，B1 复用同一块缓冲区，B2 在另一线程交替预取到两块缓冲区。两者同时改变了缓冲区个数与线程调度。[最初的逐行记录](../../results/20261226/recoveries.csv)显示，B1 的异常集中在分片开头。选择每片前 16 KiB 作为观测窗口，按行起点归类。此阈值来自首次观察，后续四组固定使用同一阈值。

## 只改变读取目的地和预取方式

[构建器](instrument.py)生成独立的临时源码树，复用原版计算、行校验和恢复代码。诊断版单独编译。各组都分配两块 512 KiB 缓冲区，预先写入每个 4 KiB 区间的第一个字节，将两块缓冲和一块备用空间计入预算。每次推理采用同一对输入、三个贪心输出、无权重常驻，配置与核心 B1/B2 一致。

| 模式 | 执行读取的线程 | 每一前向的左 / 右槽使用次数 |
|---|---|---:|
| left | 主线程，固定左槽 | 603 / 0 |
| right | 主线程，固定右槽 | 0 / 603 |
| alternate | 主线程，按分片交替 | 302 / 301 |
| prefetch | 预取线程，按分片交替 | 302 / 301 |

四轮顺序由 [board.sh](board.sh) 固定。每个模式恰好各占一次第 1 到第 4 顺位，轮内每个有向相邻组合出现一次。左、右表示分配顺序，进程间虚拟地址和物理页不保证相同。`alternate` 与 `prefetch` 的差异还包括线程切换、同步与读取时机。

消费者逐片核对传入的指针和预期槽。遇到校验不符，[诊断代码](probe.h)先保存恢复路径中那一行的副本，再比较验证通过的恢复行。只记录差异位置、字节数、位数与从 0 到 1 的位数。`offset` 为行起点相对分片的字节偏移，`first` 和 `last` 是行内偏移，从 0 开始。实际观测点在校验失败并复制到恢复缓冲之后。日志无法直接确定异常发生在 SD、驱动、内存、缓存还是计算路径。

## 复现

从本仓库根目录执行。沿用[主实验](../memory/README.md)的工具链、权重和 USB 串口配置。原权重只读挂载。注入损坏只作用于一次性容器中的新副本。构建脚本拒绝使用已有目标目录。

~~~sh
b=bench/slots
probe="$d/slot-probe"
"$b/build.sh" "$m" "$f" "$probe"
python3 "$b/test_probe.py"
~~~

校准组在 Linux ARM64 用 ASan 和 UBSan 检查四种模式。在分片 0、1、14 中各改一行，分别翻转 3、1、8 位，含跨字节和长行尾部。每行先在损坏的主文件重读一次，再从备用原格式恢复。三次前向的每一处都核对位置、差异和输出。另用 QEMU 执行对应的 RV32 ELF，四种模式均用完好模型。[校准日志](../../results/20261226/slots/validation/)

主实验全部结束后再上传，以免串口传输影响计时。`uart`、`collect` 函数及 `s` 定义见[主实验](../memory/README.md)。以下使用完成 deep 的第二会话，其中已包含增加备份步骤的 `slots.sh`。

~~~sh
uart push "$probe/bin/slot-probe" slot-probe
uart start save.sh slots slots.sh p1 p2 p3 p4
# 进行中只取已结束的推理，最后一次等待退出码 0
uart status slots
collect slots
test "$(cat "$s/slots.rc")" = 0 && uart push bench/memory/sd-proof.sh sd-proof.sh
uart start sd-proof.sh sd
# 完成后再次读回 SD 中的全部归档文件摘要
uart status sd
collect sd
~~~

在已有主实验分析目录中合并，仅使用相同来源的 `host`、`tiles.csv`、`phases.csv` 和 `recoveries.csv`。重算已有归档时只需最后一条命令，并把根目录换成 `results/20261226`。可用 `--out 新目录` 避免写入存档。

~~~sh
mkdir -p "$d/report/slots/board"
cp -R "$probe/raw" "$d/report/slots/validation"
cp "$s"/slots-*.txt "$s"/slots.console "$s"/slots.rc "$d/report/slots/board/"
cp "$s"/sd.console "$s"/sd.rc "$d/report/board/"
python3 "$b/audit.py" "$d/report"
~~~

输出包含原始实验的分片头部统计、每次启动的测量、逐行差异和汇总。汇总的时间、RSS 和读量为各次中位数，异常、位差、重试和备用恢复是总次数。诊断包含额外的校验和日志开销，性能数据与核心 B0–B6 分开。

`exposure.csv` 把每种模式按槽、预填充或解码、行起点距分片开头是否小于 16 KiB 分组，给出访问次数、进入恢复路径的行数、每百万次访问的恢复次数和组内去重后的行数。分片长短和每行字节数不同，左右槽各自的行数按实际布局计算。一次启动包含一次预填充、两次解码，每次访问 456,064 行。重复读取、校验和输入 embedding 都不增加分母。
