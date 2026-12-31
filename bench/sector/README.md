# 可重建的三路解码对照

[原理与事先写下的判断条件](PROTOCOL.md) · [读卡窗口测量](../../results/20261230-sd/README.md) · [运行前预测](../../results/20261230-sector/FORECAST.md) · [读槽最小容量](../../results/20261230-sector/SLOTS.md) · [实验驱动](sector.sh) · [读者实现](sector.patch)

每一轮独立打开模型。`stock`、`framed` 和 `direct` 在同一个二进制文件内，初始化、读槽分配、预填充、矩阵计算和校验都相同。`stock` 保留 E 的逻辑读取方式。额外对齐和时间记录在三种模式下一致，故不把它冒充之前编译的 E。`framed` 使用扇区对齐并在两槽之间接续残行。`direct` 又将流式解码部分的文件读取改成 `O_DIRECT`。首个输出由预填充产生。

## 离线验证

~~~sh
python3 -B bench/sector/materialize.py out/new-sector
make -C out/new-sector/onepass all check controls
python3 -B bench/sector/estimate.py
python3 -B bench/sector/forecast.py
python3 -B bench/sector/extents.py
sh bench/sector/cross.sh ../compact/reference.a7q4c out/sector-cross
python3 -B bench/sector/verify.py --build out/sector-cross/out/raw --binaries out/sector-cross/out/bin
~~~

生成代码只落在指定的新目录。Linux 验证使用只读模型和一份容器临时副本，临时副本用于四个跨界位置的故障注入。RV32 测试与历史实板同一组输入核对，内存与线程检查使用相应软件平台的 B6 参考，避免不同浮点实现的舍入差异。非 Linux 主机可以验证普通读路径与布局，`direct` 需要操作系统和文件系统支持。模拟器时间不用于排名。

## 板上复核

按照[串口说明](../onboard/README.md)把已核验的 RV32 程序命名为 `sector`，驱动命名为 `sector.sh`。启动后等待它自行完成，保存六份日志、进程顺序、退出码和 SD 备份回执。每次运行单独在板上留一份副本。不要把诊断中的 32 MiB 读取速度当作整模型速度。

~~~sh
python3 -B bench/sector/verify.py --session "$S"
python3 -B bench/sector/test_sector.py
~~~

查看 `reader` 记录时，`issued_bytes` 是不含异常重试的文件请求区间之和，`bridge_bytes` 是向下一槽复制的行首字节总数。`worker_cpu_s` 是读取工作线程的 CPU 时间，`read_s` 是该线程读取和通知页缓存的墙钟计时，`wait_s` 是前台取数据的计时，含重读修复。三者重叠。`mmc_sectors` 是 Linux 块层全设备计数，与模型的逻辑矩阵读量、SD 总线上出现的全部字节各有区别。
