# 单输入的 RV32 整字点积

[位宽推导与整机判断条件](PROTOCOL.md) · [内核](word.h) · [调用改动](word.patch) · [四次独立点积](count.c) · [原始指令及输出](../../results/20261230-word/raw/validation/)

H 从交错激活与扇区读取程序构建。它保留相同的权重文件、激活大小、完整 KV 和四路点积。激活在量化时直接配成相隔四项的两两组合，这样就能用 RV32 自然对齐的加载取得一个字里的八个权重。执行此优化无需更改操作系统和卡上文件。

## 本地复核

从仓库根目录执行。`materialize.py` 检查旧版源码摘要，依次应用 E、G、H 的改动，输出到尚不存在的新目录。`check` 包含对逐组整数、完整输出、异常比例值及标量尾项的检查。PC 文件是无损压缩的动态指令地址序列。仓库内保留无损的连续地址区间 CSV 以及压缩前后的两道摘要。工程包 `artifacts/word/pcs` 另存原始压缩文件。复核会从 CSV 重新展开并比较两道摘要。

~~~sh
python3 -B bench/word/materialize.py out/new-word
make -C out/new-word/onepass all check controls
python3 -B bench/word/test_word.py
python3 -B bench/word/verify.py --preview
~~~

重建 RV32 程序与交叉验证需要[离线镜像和只读模型](../onboard/README.md)。`M` 指向紧凑模型，同目录必须有同名的 `.sums`。故障注入只改容器内的临时文件。

~~~sh
sh bench/word/cross.sh "$M" out/word-cross
python3 -B bench/word/verify.py --build out/word-cross/out/raw --binaries out/word-cross/out/bin
~~~

## 板端开关

同一个 ELF 支持 `--dot byte` 和 `--dot word`。不传参数时保留 `byte` 和 `--reader stock`。`--reader direct` 仅作用于解码中的流式读段，取决于板上文件系统的支持。跨槽行、逐行校验与重读恢复在比较时都开启。板测不靠手工挑选最优值，脚本根据同一会话的六份 G 日志重算读法，检查四次 H 进程是否使用了相同的读法和输入。

~~~sh
python3 -B bench/sector/verify.py --session "$S"
# 只有 direct_decode_pass=1 时用 direct，其余用 stock
python3 -B bench/word/verify.py --session "$S"
~~~

两条命令分别用于 G、H 日志取回后。[启动及取回顺序](../onboard/README.md)给出了传输文件、标签和参数。核对时同时检查输出词元、前五名、全词表摘要、SD 副本及文件请求。不要用模拟器耗时推断板上提速。
