# 128 MiB RV32 平台上的 Qwen2.5 推理优化

[离线阅读](index.html) · [正文](article.md) · [板测与复核方法](../../bench/onboard/README.md) · [实验前的基线约定](../../bench/final/PROTOCOL.md)

`index.html` 可离线打开。标题下方的目录关联 12 节正文。图中的 Zoom 放大到可滚动视图，Fit 还原，SVG 保存可编辑的矢量图，Data 保存这张图用到的计数、日志或配置。表 2 是实验索引，点图号或表号可跳到对应位置。未取得完整测量的单元格显示 `-`。各表的 Data 提供对应的汇总数据或核验记录。表 2a 下载跨平台逐步数值与数学函数回放差异，图 9 下载实板进程日志。SVG 的文字和图形按部件分组。外部链接只供查阅，打开页面无需联网。图中的英文和中文图注分别用于描述图形与说明实验条件。

| 范围 | 构图与证据 |
| --- | --- |
| [板级架构](hardware.svg) · [缓存与页数](locality.svg) · [读写队列](pressure.svg) | [工程配置](../../results/20261230-sd/raw/design.txt)、依赖加载实测、页数对照和 [RTL 逐周期记录](../../results/20261230-sd/raw/pressure.csv) |
| [模型遍历](passes.svg) · [推理架构](system.svg) | 预填充、独立读取线程、双槽、常驻前缀、校验、层内 KV 与词表交接 |
| [读法对照](media.svg) · [跨槽行](datapath.svg) | [文件窗口](../../results/20261230-sd/raw/storage-path.txt) 与 [请求数下界](../../results/20261230-sector/SLOTS.md) |
| [四路布局](lanes.svg) · [逐层板测](board.svg) | 完整 A7 进程日志与模型先验预测。按进程区分重复，层时间不当作独立样本 |
| [指令开销](kernel.svg) · [双行内核](twin.svg) | [原版指令轨迹](../../results/onepass/rv32/counts.csv)、[内循环计数](../../results/20261230-twin/loop.csv) |
| [KV 位置对](kv.svg) · [工作区复用](handoff.svg) | [对齐条件](../../bench/row/README.md)与 [524,800 种长度组合](../../results/onepass/coverage.csv) |
| 表 6a、6b | [按头选行与共同选块](../../results/20261226/kv-index/plans.csv)、[逐层干预](../../results/20261226/kv-index/sensitivity.csv)与[等容量精度对照](../../results/20261226/kv-index/split/summary.csv)，全部为主机实验 |
| 表 8、8a | [页数对照的差值预测](../../results/20261230-lanes/LONG.md)与[基于短批次的绝对用时估计](../../results/20261230-lanes/DURATION.md)，分别和 [B](../../results/20261230-handoff/README.md)、[E](../../results/20261230-lanes/README.md) 的长请求核对 |
| 表 9、9a | [直接读取与整字点积](../../results/20261230-word/README.md)及[恢复行偏移核对](../../results/20261230-word/FOLLOWUP.md) |
| 表 12、12a | [90 次外部基线计时](../../results/20261226/flexinfer/runs.csv)、[上游基准程序](../../results/20261226/flexinfer/upstream.csv)与[九次独立跟踪](../../results/20261226/flexinfer/traces.csv) |
| [B6 与交错单遍](endpoint.svg) | 同一份 64 输入、2 输出的首词、整次、解码、设备读取及 RSS |
| [B0 与组合版](integrated.svg) | [按批次划分的计时和读取](../../results/20261230-final/phases.csv)、[内存采样](../../results/20261230-final/memory.csv)、[串口查询与换页](../../results/20261230-onepass/QUERIES.md)和[相对变化](../../results/20261230-final/effects.csv) |

## 重建

从推理仓库根目录执行。需要 Python 3.10 或更新版本、Python-Markdown 3.6 和 Node.js。无需模型、容器或串口。

~~~sh
python3 -B docs/onepass/samples.py --sync
python3 -B docs/onepass/build.py
python3 -B docs/onepass/build.py --check
python3 -B docs/onepass/validate.py
~~~

[数据汇入](evidence.py)调用板测校验器读取原始日志。新组取回后，用对应校验器生成分组表，再用 [samples.py](samples.py) 将已核对的数据写入 Markdown。只有表体会被更新，正文与图注保留。常规检查不加 `--sync`。对表 8、9a 和 14，校验器按板端退出状态、主机文件和 SD 回读摘要独立确认哪些结果格应有数值。两端均有记录后才显示百分比。[图形](systems.py)和[实测图](plots.py)由[矢量绘制代码](vector.py)生成。[下载索引](downloads.py)限定页面内嵌的数据文件。验证器逐字节核对下载内容并扫描图号、内部链接、图表数据和三个交互演示。

## 印刷与界面检查

本地额外安装 Playwright、Chrome 或 Chromium、Poppler 后，可从同一页生成 A4 报告以及宽 174 mm 的英文 SVG/PDF 图集。默认保存到 `out/output/pdf/`。正文与图注采用系统中文字体。图中文字最小约 7.9 pt，按论文通栏尺寸设计，单栏排版可拆开并列的子图。

~~~sh
python3 -B docs/onepass/publish.py --test --figures
~~~

版式参考 [Systems Figures 架构练习](https://chenyuheee.github.io/systems-figures/#/lessons)和[性能图练习](https://chenyuheee.github.io/systems-figures/#/plots)。结构取自本工程，图形与图例均为本地绘制。
