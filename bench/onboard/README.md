# 在同一片 A7 上核对首出、缓存分块与内存交还

[配对方案](PROTOCOL.md) · [页数和交错布局](../lanes/PROTOCOL.md) · [分块方案](../l1/PROTOCOL.md) · [交还方案](../handoff/PROTOCOL.md)

从推理仓库根目录运行。当前实验与此前的 [B0–B6 和 FlexInfer 归档](../../results/20261226/README.md)及[离线引擎验证](../../results/onepass/README.md)分开保存。旧文档中“尚无新版实测”描述的是当时的状态。

## 先离线复核

[两次上电的实测汇总](../../results/20261230-onepass/README.md)区分了完整请求与单独保存的中断日志。使用 `python3 -B bench/recheck.py` 进行全量检查。追加 `--article` 可校验离线 HTML、SVG 和内嵌数据包。分组检查可使用下列命令。

Python 3.10 或更新版本。下列命令无需模型、容器或开发板。

~~~sh
python3 -B bench/onboard/review.py
python3 -B bench/onboard/test_review.py
python3 -B bench/onboard/test_interrupted.py
python3 -B bench/onboard/observations.py
python3 -B bench/onboard/test_observations.py
python3 -B bench/onboard/test_quiet.py
python3 -B bench/l1/geometry.py
python3 -B bench/l1/verify.py
python3 -B bench/l1/test_prediction.py
python3 -B bench/handoff/verify.py
python3 -B bench/lanes/verify.py
python3 -B bench/lanes/duration.py
python3 -B bench/lanes/test_duration.py
python3 -B bench/row/verify.py
python3 -B bench/storage/verify.py
python3 -B bench/sector/verify.py
python3 -B bench/word/verify.py
python3 -B bench/twin/verify.py
python3 -B bench/final/verify.py
python3 -B bench/final/test_final.py
~~~

工程包解压后，另可用 `python3 -B bench/onboard/review.py --binaries artifacts/bin`、`python3 -B bench/l1/verify.py --binaries artifacts/l1` 和 `python3 -B bench/lanes/verify.py --binaries artifacts/lanes` 复核 ELF。交错版还需要常用的 `patch` 工具，仅在新临时目录核对改动后的源文件。各组 `SHA256SUMS` 的相对路径基于仓库根目录。`--emit` 在验证原始记录后新建缺少的表，并逐字节复核已有表。报告可以先使用已完成的部分，后续组仍可补充。`--seal` 只在依赖项已封存并且本组记录齐备后创建不可覆盖的清单。完整复核不需要这两个选项。L1 的对照误差始终使用仓库归档的两个 B 基线，替换基线需要单独保存预测。再跑出来的日志放在新会话里，用 `--session` 对照当初固定的程序、输入和脚本。新板的时钟、环境和计数由本次记录提供，不能直接沿用旧数据。

## 复建时所需的输入

工程包的 `artifacts/bin/b6` 来自先前的板测，`artifacts/bin/rv32/a7-qwen-onepass` 是两种请求共用的新版。`artifacts/bin/rv32/scalar` 为关闭四路点积的版本。`artifacts/l1` 下的 `probe` 和 `a7-qwen-onepass` 属于独立缓存分块实验。程序名称可能相同，用不同目录隔开。请保留版本和摘要对应关系。

若从源文件重建，准备原紧凑模型 `M` 和同名加 `.sums` 的索引、镜像 `A7_IMAGE`、Buildroot 工具链卷 `A7_TOOLCHAIN`。镜像与卷的默认名称见脚本。只挂入运行需要的内容，模型只读，禁止拉取镜像及网络访问。为每次复建选择不存在的输出目录。

~~~sh
sh bench/onboard/build-control.sh "$M" out/new-control
sh bench/handoff/reference.sh "$M" artifacts/bin out/new-reference
python3 -B bench/handoff/verify.py --reference out/new-reference
sh bench/l1/cross.sh "$M" out/new-window
python3 -B bench/l1/verify.py --build out/new-window/out/raw --binaries out/new-window/out/bin
sh bench/lanes/cross.sh "$M" out/new-lanes
python3 -B bench/lanes/verify.py --build out/new-lanes/out/raw --binaries out/new-lanes/out/bin
~~~

`bench/lanes/materialize.py` 根据原始清单复制必要输入，再把交错布局的补丁应用在新目录。`artifacts/lanes/pages` 是页数对照，`artifacts/lanes/a7-qwen-onepass` 是交错程序 E。两者不影响原有二进制文件。

`bench/l1/assemble.py` 在新目录检查并复制旧版源文件，只替换预填充的投影循环。分块内核继续调用相同的 RV32 整数汇编。若编译器、输入或 ELF 摘要不同，应另建实验记录，原驱动会拒绝与固定摘要不符的对照。没有工程包时，A/B 的原始摘要与启动参数可由 `python3 -B onepass/pair.py` 输出。

## 接板与取回

本次使用 USB 串口，不依赖网线。板上已启动 Linux，SD 卡以 exFAT 可写方式挂在 `/mnt/sd`。模型目录 `/mnt/sd/workspace/qwen-a7` 含 `qwen2.5.reference.a7q4c`、`qwen2.5.reference.a7q4c.sums` 与 `qwen2.5.reference.a7q4`。首次运行前核对环境和校验表。板上程序逐行校验并保留恢复信息。主机准备 `pyserial` 并让 `A7_UART` 指向唯一空闲的串口。不要在串口工具同时打开它。

~~~sh
S=out/new-a7-session
U=bench/memory/uart.py
python3 "$U" "$S" init
python3 "$U" "$S" push artifacts/bin/b6 b6
python3 "$U" "$S" push artifacts/bin/rv32/a7-qwen-onepass new
python3 "$U" "$S" push onepass/board.sh board.sh
python3 "$U" "$S" start board.sh pair ba
~~~

本次实测的 B6 从板上之前的记录复制到新临时目录，再核对摘要。上面演示从包里传输完全相同的文件。每项任务都在板上独立运行，串口断开不会取消进程。`status` 只查询一次。长任务如需手动查看，可用 `python3 -B bench/onboard/observe.py "$S" pair new`。最后两项分别是标签和程序名，输出存在新会话的 `observations`。这需要在单核板上运行额外命令，会竞争内存、缓存与调度。快照仅用于检查进度，不能替代进程内计时。查询的时间和所在批次见[观察范围](../../results/20261230-onepass/QUERIES.md)。每次等到相应标签显示 `rc=0` 后才取回和开始下一项，避免传输影响测量。在板上有 `.running` 时不要重启任务。驱动会在新 SD 目录中保存每个已完成进程的日志和输入摘要。未完成任务的临时文件会随断电丢失。

~~~sh
python3 "$U" "$S" fetch pair.console pair.rc pair-new.txt pair-b6.txt
python3 -B bench/onboard/readback.py "$S" pair
python3 -B onepass/pair.py "$S" --label pair
~~~

对下表中的 `initial`、`combined`、`cut` 或 `longer`，也可以在上传所需文件后使用被动等待。该方式按本次实际选中的组合固定参数，另起一次实验时可用它替代对应的 `start`。同一个标签只启动一次。示例为交错四路的长请求。

~~~sh
python3 -B bench/onboard/quiet.py "$S" longer
~~~

脚本发送一次启动命令后，仅在主机监听串口。驱动退出、归档校验、写入退出码和释放运行标记后，板上的父进程才回送状态。返回码为零时继续 `fetch` 和 SD 回读。若串口中断，板上任务可能仍在运行，需等预计结束后核实已有的退出码，不直接重启。

下面各行按顺序执行。**每行独立启动后等到退出，取回所列文件并复核 SD，再进入下一行。** 使用 `python3 "$U" "$S" push 源路径 目标文件名`，`start`、`status` 和 `fetch` 的用法与首轮相同。`readback.py` 最后一个参数替换成对应标签。

| 标签 | 开始前再传入 | `start` 后的参数 | `fetch` 后的文件 |
| --- | --- | --- | --- |
| pages | `bench/lanes/lanes.sh` → `lanes.sh`，`artifacts/lanes/pages` → `pages` | `lanes.sh pages` | `pages.console pages.rc pages-pages.txt` |
| storage | `bench/storage/storage.sh` → `storage.sh`，`artifacts/storage/path` → `path` | `storage.sh storage` | `storage.console storage.rc storage-path.txt` |
| early | `results/20261226/kv-index/raw/story/prompt.txt` → `prompt.txt`，`artifacts/lanes/a7-qwen-onepass` → `lanes` | `lanes.sh early` | `early.console early.rc early-lanes.txt` |
| control | `bench/onboard/scalar.sh` → `scalar.sh`，`artifacts/bin/rv32/scalar` → `scalar` | `scalar.sh control` | `control.console control.rc control-scalar.txt` |
| late | 沿用 E | `lanes.sh late` | `late.console late.rc late-lanes.txt` |
| reverse | 沿用 A 与 B | `board.sh reverse ab` | `reverse.console reverse.rc reverse-b6.txt reverse-new.txt` |
| probe | `bench/l1/probe.sh` → `probe.sh`，`artifacts/l1/probe` → `dots` | `probe.sh probe` | `probe.console probe.rc probe-dots.txt` |
| cache | 仅在下述条件满足时传 `bench/l1/window.sh` → `window.sh`，`artifacts/l1/a7-qwen-onepass` → `window` | `window.sh cache` | `cache.console cache.rc cache-window.txt` |
| rowfit | `bench/row/row.sh` → `row.sh`，`artifacts/row/a7-qwen-onepass` → `row`，沿用 64 输入 | `row.sh rowfit` | `rowfit.console rowfit.rc rowfit-row.txt` |
| sector | `bench/sector/sector.sh` → `sector.sh`，`artifacts/sector/a7-qwen-onepass` → `sector` | `sector.sh sector` | `sector.console sector.rc sector-s1.txt sector-f1.txt sector-d1.txt sector-d2.txt sector-f2.txt sector-s2.txt` |
| word | `bench/word/word.sh` → `word.sh`，`artifacts/word/a7-qwen-onepass` → `word` | `word.sh word direct` 或 `word.sh word stock` | `word.console word.rc word-b1.txt word-w1.txt word-w2.txt word-b2.txt` |
| micro | `bench/twin/twin.sh` → `twin.sh`，`artifacts/twin/a7-qwen-onepass` → `twin` | `twin.sh micro` | `micro.console micro.rc micro-twin.txt` |
| initial | `bench/final/base.sh` → `base.sh`，沿用 b6 和 64 输入 | `base.sh initial` | `initial.console initial.rc initial-b6.txt` |
| combined | 通过双向筛选才测，沿用 micro 的 twin、twin.sh 与 64 输入 | `twin.sh combined 读法 点积` | `combined.console combined.rc combined-twin.txt` |
| single | 若双行筛选未通过，`bench/final/single.sh` → `single.sh`，沿用 word 和 64 输入 | `single.sh single 读法 点积` | `single.console single.rc single-word.txt` |
| cut | `bench/handoff/cut.sh` → `cut.sh`，`results/20261230-handoff/raw/rv32/cut.ids` → `cut.ids` | `cut.sh cut` | `cut.console cut.rc cut-new.txt` |
| longer | 若两次 E 的首词均快于同侧 B，沿用 early 的 lanes、lanes.sh 与 cut 的 241 输入 | `lanes.sh longer` | `longer.console longer.rc longer-lanes.txt` |

`pages` 取回后执行 `python3 -B bench/lanes/verify.py --session "$S"`，记录整模型的时间差估计。`storage` 是在首轮运行期间追加的独立文件读取实验，不改变主对照的次序。读取同一段词表，运行后下一轮依然从冷缓存提示开始。`rowfit` 是 2 KiB 双位置注意力的单次扩展。`sector` 是独立的解码对照，六个相互独立的进程各自校验并归档。`word` 是[整字点积](../word/README.md)的附加对照，仅在完整时间窗口内运行。先检查 `python3 -B bench/sector/verify.py --session "$S"` 的输出。只有 `direct_decode_pass=1` 时才传 `direct`，否则传 `stock`。`micro` 和 `combined` 的条件与输入选择在[双行内核说明](../twin/README.md)中。`initial` 使用 B0 策略，二进制名称沿用 `b6`。`combined` 与 `single` 根据双行小核判据二选一，参见[整请求对比](../final/PROTOCOL.md)。`probe` 取回后执行 `python3 -B bench/l1/verify.py --session "$S"`。只有两个方向的分块加权耗时都低于原始四路整行时，才测 `cache`。同次启动可以沿用已上传的程序和输入。板卡重启后需重新传输临时目录里的文件，并核对摘要。下方的 `--session` 指向同一目录，分两次启动时只汇集完整标签，保留每个标签的原始日志、退出码、控制台输出和 SD 回读记录。未完成的旧标签存入单独目录。

~~~sh
python3 -B bench/onboard/review.py --session "$S"
python3 -B bench/l1/verify.py --session "$S"
python3 -B bench/handoff/verify.py --session "$S"
python3 -B bench/lanes/verify.py --session "$S"
python3 -B bench/storage/verify.py --session "$S"
python3 -B bench/row/verify.py --session "$S"
python3 -B bench/sector/verify.py --session "$S"
python3 -B bench/word/verify.py --session "$S"  # 仅在本轮运行了 word 时
python3 -B bench/twin/verify.py --session "$S"  # 取回 micro 后一次，若做了 combined 再复核一次
python3 -B bench/final/verify.py --session "$S"
~~~

若只保住 SD 目录，`onepass/pair.py` 可根据 `inputs.sha256` 和两个进程日志核对 A/B。只剩单边或缺失串口回执时要说明缺口，不能假定其余程序已完成。
