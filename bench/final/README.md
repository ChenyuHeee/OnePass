# 64 输入、2 输出的同负载对比

[比较方案](PROTOCOL.md) · [运行顺序](../onboard/README.md) · [原始数据](../../results/20261230-final/raw/) · [独立复核](verify.py)

两次运行都使用[同一组输入](../../results/20261226/kv-index/raw/story/prompt.txt)。可执行文件 `b6` 同时实现 B0–B6。[基线脚本](base.sh)选择只读映射 B0，四个输入一批。对照端按三组预先规定的判据选择读法、单输入点积和预填充内核。

| 证据 | 验证范围 |
| --- | --- |
| `raw/rv32/` | 在 QEMU 内重放 B0。核验模型、输入、ELF、各批关联字节、输出和词表摘要。舍弃模拟时间与宿主机内存占用 |
| `raw/initial-b6.txt` | 板上 B0。核对控制台、SD 回读、退出码、位置、逐层时钟和整机计数 |
| [解码读法 G](../sector/PROTOCOL.md) · [单输入点积 H](../word/PROTOCOL.md) | 从两种顺序下的原始日志重建选择条件 |
| [双行微测 I](../twin/PROTOCOL.md) | 两个方向的按行数加权测量均胜出时使用 `combined-twin.txt`。否则使用[单行脚本](single.sh)的独立记录 |

B0 的 `read_bytes` 为零，只读映射用 `mapped_bytes` 统计矩阵需求。组合程序用 `read_bytes`。两端的设备读取均为整机扇区增量乘以 512 B。`effects.csv` 的 `reduction_pct` 取正值表示耗时或用量下降，`change_pct` 是有符号的相对变化。`rate_gain_pct` 只针对固定大小请求的吞吐量和每 MiB 设备读取所支持的请求数。`peak_rss_mib` 是进程高水位，`sampled_max_anon_kib` 和 `sampled_max_file_kib` 分别取各阶段采样的最大值，二者不可相加当作高水位。

`memory.csv` 逐阶段保存 [Linux 采样](../../profile.h)。每个进程从启动到初始化结束记作 `ready`，此后逐批记录预填充和解码。带 `delta_` 前缀的列取相邻采样的整机计数差，其中 MMC 的扇区数乘以 512 才是字节数。`RssFile_kib`、`RssAnon_kib`、`VmSwap_kib` 等为进程在该时刻的值，zram 数值为系统设备字节数。系统换出计数不能直接归入推理进程。每步设备读量和 `phases.csv` 核对，总和再与 `requests.csv` 核对。

## 离线检查

~~~sh
python3 -B bench/final/verify.py --preview
python3 -B bench/final/test_final.py
~~~

完整归档后的校验不带 `--preview`。工程包可加 `--binaries artifacts/bin` 复核 B0 的程序摘要。重跑实板时把全部会话日志放在同一目录，使用 `--session 会话目录`，校验器会从对应的 G、H、I 日志重新推断所选内核。每条结果必须和相同输入的 RV32 参考逐步核对。

重新生成 B0 的 RV32 记录需要原始权重、校验表、本地容器镜像和 RV32 静态程序。下例中第三个参数为备用模型，第四个是从未使用的新目录。

~~~sh
sh bench/final/reference.sh ../compact/reference.a7q4c artifacts/bin ../reference.a7q4 out/new-b0-rv32
~~~
