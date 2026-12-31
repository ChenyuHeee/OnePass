# 两行权重 × 四个输入的 RV32 点积

[寄存器、页号和验证方案](PROTOCOL.md) · [汇编](twin.S) · [定点与整行回退](twin.h) · [实板小核](probe.h) · [原始计数](../../results/20261230-twin/raw/validation/counts.csv)

## 在本机复建

从推理仓库根目录执行。`materialize.py` 从已核对的 H 源文件创建新目录，仅在新目录中加入双行内核、测试和对应调用。不会改写原版和先前的对照。准备好 Python 3.10+、`patch`、Make 和 C11 编译器。

~~~sh
python3 -B bench/twin/materialize.py out/new-twin
make -C out/new-twin/onepass all check controls
out/new-twin/out/onepass/a7-qwen-onepass --pair-probe
out/new-twin/out/onepass/a7-qwen-onepass --plan 64 2
python3 -B bench/twin/shape.py
python3 -B bench/twin/test_twin.py
python3 -B bench/twin/verify.py --preview
~~~

Mac 或 Linux 主机执行 C 路径。探针检查所有合成输出，计时只说明所运行的平台。两种实现都不修改 Q4 文件或索引。RV32 静态编译与整模型验证需要[已有的离线环境](../onboard/README.md)和原始紧凑模型。

~~~sh
sh bench/twin/cross.sh "$M" out/twin-cross
python3 -B bench/twin/verify.py --build out/twin-cross/out/raw --binaries out/twin-cross/out/bin
~~~

`raw/validation/rv32-*.csv` 是可无损重放的 PC 序列，压缩版另存于工程包的 `artifacts/twin/pcs`。`single.asm` 和 `twin.asm` 均由这个版本的指令计数程序反汇编。复核逐条比对反汇编与动态执行的指令字，传入 `--binaries` 时还读取 ELF。

## 实板

严格按[接板与复核](../onboard/README.md)在同一个独立会话中启动 `micro`。`python3 -B bench/twin/verify.py --session "$S"` 检查测量次序，计算两次预估值。只有 `twin_probe_pass=1` 且有足够时间才继续 `combined`。如 G 的 `direct_decode_pass` 为 1，读法选 `direct`，否则为 `stock`。如 H 的 `word_decode_pass` 为 1，单输入用 `word`，否则用 `byte`。只在前面核验过的平台、模型和文件系统上使用直接读取。

所有完整四路的预填充投影在本构建内自动走双行四路。`--dot` 仅控制标量尾项、词表及逐词解码。`--reader` 仅控制解码的流式部分。不传参时使用 `byte` 与 `stock`。若生产时选择直接读，请查看 `reader` 记录的 `bypasses`，否则很容易把中途回到普通文件读取的结果误记为直接路径。
