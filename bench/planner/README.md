# 给定输入和生成长度，直接计算分配

[输入与输出计算器](../../results/20261226/planner/report.html) · [模型、结论与边界](../../results/20261226/planner/README.md) · [主实验](../memory/README.md) · [逐层精度](../kv/README.md)

从独立推理仓库根目录运行。离线计算和复核只需 Python 3.10 及以上标准库，不会访问开发板、网络或权重。下例计算 64 个输入、2 个输出，需要写入 65 个位置。最后一枚输出尚未重新输入模型。

## 联合选择批量与共享池

~~~sh
python3 bench/planner/width.py --prompt 64 --new 2
python3 bench/planner/width.py --prompt 512 --new 17
python3 bench/planner/width.py --verify
python3 bench/planner/boundary.py
~~~

`width.py` 以 80 MiB 总预算选择一份请求期间固定的工作区和一份最大 64 MiB 的共享池。输出 `width`、`first`、`prefill` 依次给出批量上限、首批输入数和预填充批数。`stock` 是现有 B6 首次填充读量，`optimized8` 是批量上限 8 的最小读量，`joint` 是允许扩批后的最小读量。各项容量和读取量均用字节。传入 `--out 新目录` 可生成两张表和一份 C 决策流的参考摘要。

下列命令给出可选构建和数值验证流程。第一条创建独立的 `a7-qwen-joint` 和同一编译器下的原版对照。第二条演示 2 个输入、16 个输出。可按原有用法增加 `--fallback`。新程序根据长度自行选择参数，勿再另设 `--batch` 或 `--pool-kib`。

~~~sh
python3 bench/planner/joint.py out/joint-native
m=/path/to/reference.a7q4c
out/joint-native/a7-qwen-joint --profile --new 16 "$m" 12522 5193
~~~

如需重新采集全部数值对照，使用原紧凑权重和校验表，及已有的本地 Buildroot 卷与离线镜像。各输出目录均须全新。交叉检查会编译成独立的 RV32 可执行文件，并在 QEMU 上单独检查 64 / 2 输入。板上程序和 SD 模型不会被修改。

~~~sh
b=bench/planner
python3 "$b/joint.py" out/joint-src --model "$m" --out out/joint-logs
sh "$b/cross.sh" out/joint-src "$m" out/joint-target
python3 "$b/width.py" --out out/joint-tables --logs out/joint-logs --cross out/joint-target/logs
python3 "$b/boundary.py" --build out/joint-src --model "$m" --out out/joint-switch
~~~

切换点脚本默认核对归档的同一批主机二进制文件。换编译器构建后，应将 `--root` 指向有相同输入、控制表和新一批 `planner/joint/build.txt` 的结果副本。数值回归包含 512 / 17 的完整控制与联合策略。比较每步 ID、打印前五名、全词表校验值、实际批次、预算和矩阵读取量。单独核验 C 调度器不需要模型。

~~~sh
mkdir -p out
if [ "$(uname -s)" = Darwin ]; then export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"; fi
cc -O3 -std=c11 -Wall -Wextra -Werror bench/planner/policies.c -o out/choices
out/choices | shasum -a 256 -c results/20261226/planner/policy.sha256
~~~

## 保留现有批量上限 8

~~~sh
python3 bench/planner/solve.py --prompt 64 --new 2 --layers
python3 bench/planner/solve.py --prompt 64 --new 2 --args-only
python3 bench/planner/solve.py --verify
python3 bench/planner/limits.py --verify
python3 bench/planner/calc.py --verify
python3 bench/planner/test_plan.py
~~~

- `solve.py` 读取原始分片表，以 24 层、64 MiB 共享池、FP32 KV 和批量上限 8 为条件。以输入和生成上限计算请求字节数，假设没有提前停止。单次前向时 B2 与所有首次填充方法读取相同，直接选择 B2。需要复用时，现有程序建议 B6 首次填充。该选择按字节成本作出。`--args-only` 仅打印现有引擎可直接接收的参数，模型、备用权重及实际输入 ID 延用原调用。`--layers` 显示延后写入原型的末次前向读量和结束时的分区。
- `limits.py --out 新目录` 对每个输入长度用动态规划尝试所有批次切分，再枚举所有输出长度，比较每批前按页预留、逐层延后按页写入、逐层延后按单个位置写入三种界。使用整数交叉相乘找最大节省比例。生成 `deferred.csv` 与 `worst.csv`。数字不需要读取时间或设备性能。验证模式还会核对原型的两条输出轨迹。
- `--out 新目录` 从归档重新计算五张表。`capacity.csv` 给出 256 个容量档。固定长度下还以子集和计算原 19 个分片的最优单层上界，不能将各位置上单独求出的布局自动拼成可执行的增长轨迹。`replay.csv` 检查已有 A7 请求，不将日志中的计时送入优化器。
- `test_plan.py` 另用动态规划对每个长度尝试所有前序批界，逐一核对闭式解。位集合复算整片界值。逐个地址检查 49,152 行 K/V 的互斥、增长及对齐，并核验独立的输出对照。
- `calc.py --out 新文件.html` 以相同容量表和配对观测重新生成离线计算器。`node bench/kv/test_readers.cjs` 可另行检查各报告的链接、交互和字节计算，无需安装依赖。
- 单位为字节。仅在解读时换算 MiB。取整影响权重驻留量与跨行拼接，不应提前四舍五入。

## 可选实现

### 层末写入，单个位置分配

`deferred.py` 在下面分页版本的源码副本上修改写入时机，借用已有批工作区处理当前层新增 KV。`token-kv.h` 用层号和位置直接计算地址，每层每位置 1 KiB，按 4 字节对齐。权重流式读取顺序保持不变。工作线程退出前不改分片描述符，下一次前向才使用缩短后的前缀。记录中的 `hit_bytes` 对应前一次结束时的常驻量，`cached` 对应本次结束时的常驻量。`evicted_kib` 从首批结束开始累计。

~~~sh
python3 bench/planner/deferred.py out/token-check
python3 bench/planner/deferred.py out/token-model --model /path/to/reference.a7q4c --out out/token-logs
python3 bench/planner/limits.py --logs out/token-logs
~~~

第一条只编译和检查地址、混合行及校验，无须模型。第二条使用同一份模型和校验表，检查短输入及最后一个可写位置。第三条对照原 Mac 数值和最少读量。没有使用这些输出估算 A7 速度。

### 每批前预留，四个位置分配

`build.py` 在指定的新目录生成实验版源码，保持已测推理引擎不变。原生编译使用与先前精度对照相同的浮点收缩开关。命令只编译和检查人工字节样本，无需模型。输出的可执行程序是本机版。

~~~sh
python3 bench/planner/build.py out/page-plan --check
~~~

生成的 `a7-qwen-pages` 只支持 Compact36、共享池 64 MiB、512 KiB 缓冲上限、批量上限 8、最多 1,024 个写入位置。若需复核已有 Mac 功能用例，使用与原实验同一份紧凑模型和同目录校验表。去掉 `--build`、`--model`、`--out` 可直接检查归档，无需权重。

~~~sh
python3 bench/planner/check_output.py --model /path/to/reference.a7q4c --build out/page-plan --out out/plan-validation
~~~

`pages.h` 用层号直接给出固定分区起点。每层的 KV 从高地址向下生长。首个 up 分片占分区低地址的 524,160 字节，后面连续放置 gate 前缀。保留字节从 1,744,896 到 2,793,472，均能由这两个矩阵提供。增长时仅调整 gate 的边界，仍保留的权重不搬动。

`resize.h` 每层固定用 6 个描述符表达 gate 的 4,864 行，多出 1 个描述符。完整常驻行直接使用缓存。至多一行横跨边界，首次校验通过后保留行首。之后从文件读取该行的剩余部分，与缓存中的行首在预取槽里拼合，再按原始行号校验。这样任一时点每层至多拼接 503 字节。新增描述符、行首复制和预取调度有成本。对比总池只含权重和 KV，进程中的工作区、预取槽、行校验表以及操作系统页缓存另计。

为避免混淆，程序输出 `policy=layer-pages` 和 `evicted_pages`，后者为首次布局之后让出的 4 KiB 页数。B6 旧日志以整片计数。输出检查只用于推理等价性和字节守恒。未经 A7 性能验证。
