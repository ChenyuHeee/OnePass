# 重启后找回第二轮长输入

12 月 29 日重新连接时 Linux 已重启，原来的临时目录不在了。SD 上的 `a7bench.ofbNii.records` 仍保留了前两轮的四份长输入记录。第一轮先 B4 后 B6，第二轮顺序相反。12 月 27 日最后一次取回的[控制台](../../checkpoint/raw/deep-console-2.partial)停在第二轮 B4 启动处。

1. 在旧 SD 目录用 `sha256sum *` [回读 63 份文件](readback-1.sha256)。包括 7 份驱动、1 个主程序、8 份控制台或退出码、43 份完整的 extra、matched、sustain 日志和 4 份长输入日志。前三份长输入的摘要与旧控制台一致。
2. 用 USB 取回 [h2 B4](../deep-h2-deep4.txt)。完整文件 11,817 字节，和两次板端 SHA-256 读数相符。逐字节核对断开前的 [32](../../checkpoint/raw/deep-h2-deep4-32.partial)、[48](../../checkpoint/raw/deep-h2-deep4-48.partial)、[56](../../checkpoint/raw/deep-h2-deep4-56.partial) 个位置的前缀。日志含 8 批预填充、1 次解码、两个输出与进程退出码 0。两个全词表校验值和打印的前五名均与 [RV32 参考](../../deep-reference/ref-h1-deep4.txt)相符。
3. 新建独立临时目录，从旧 SD 归档复制[同一个主程序与七份驱动](stage.sha256)，与本地源文件生成的版本逐一核对。板上离线时钟已按 Mac UTC 校准。[新环境](restart.console)和[旧环境](../restart.console)记录只差时间和备份目录。新备份目录为 `a7bench.NPDhch.records`。
4. 新会话只启动 `save.sh deep deep.sh h3`。新 `deep.console` 和 `deep.rc` 只覆盖 h3。旧会话总退出码与 h2 结束标记没有取回。前两轮用四份独立进程退出码、SD 摘要和原始快照校验，不重建丢失的标记。所有配对均在同一轮、同一启动会话内进行。

三次断电保护快照的传输发生在 h2 B4 运行时，串口处理可能影响这一次的耗时。三次快照属于同一进程，不增加样本数。

## 离线核对

在推理仓库根目录执行。第一条复核旧 SD 数据和跨会话证据。第二条单独重建 12 月 27 日的阶段数据，便于核对当时的结论。

~~~sh
python3 bench/memory/resume.py results/20261226
python3 bench/memory/verify.py results/20261226 --checkpoint
~~~

如需在同一 SD 卡仍挂载时再次独立读取旧记录，可设定 `A7_UART`，然后执行 `python3 bench/memory/resume.py results/20261226 --read-sd out/recovery-copy`。输出目录须为新路径。仅在采集时需要 pyserial。

## 最终核对

[新会话控制台](deep.console)与[套件退出值](deep.rc)覆盖 h3 的 B4、B6 两次运行。两次进程均成功退出，完整文件摘要与控制台相符。[本次三份控制台快照](prefixes/)的文件名保留采集时的 SHA-256，分别核对重启控制台的一段和 h3 的两段前缀。此前的三份 h2 B4 进度快照另行留存在原归档。

计时结束后使用[只读核对脚本](../../../../bench/memory/sd-proof.sh)，确认新 SD 目录的 14 个文件逐一匹配，见[回读记录](sd.console)与[退出值](sd.rc)。再结合旧目录已读回的 63 个文件，合计核对 77 个备份条目。其中有重复的程序和脚本，不能用这个数字代替实验次数。最终索引有 70 次完整主推理，逐次列出程序、启动会话、开始及结束时间、输出数量和校验证据。
