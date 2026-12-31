#!/usr/bin/env python3
"""Build the cross-experiment index. Each input table is checked independently by recheck.py."""
from argparse import ArgumentParser
import csv
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/"results/20261226"
INDEX = ROOT/"results/20261230/README.md"
POLICIES = ["只读 mmap", "同步单缓冲", "异步双缓冲", "前缀常驻",
            "分层常驻", "分层常驻并重排文件", "权重与 KV 共享"]
NAMES = {"A":"B6 首遍填充", "B":"原四路", "C":"标量", "D":"L1 分段",
         "E":"交错四路", "F":"2 KiB 位置对"}
MODEL = {"smol360":"SmolLM2-360M Q4_0", "smol":"SmolLM2-135M F16",
         "qwen":"Qwen2.5-0.5B Q4_0 兼容版"}


def group(name):
    return INDEX.parent.with_name("20261230-"+name)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, count=None):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    need(rows and (count is None or len(rows)==count), "unexpected row count "+str(path))
    return rows


def num(x, places=2):
    return f"{D(x).quantize(D(1).scaleb(-places),rounding=ROUND_HALF_UP):,.{places}f}"


def table(header, rows, labels=1):
    def fmt(row):
        need(len(row)==len(header) and all("|" not in str(v) for v in row),"table shape")
        return "| " + " | ".join(map(str,row)) + " |"
    return "\n".join([fmt(header),fmt(["---"]*labels+["---:"]*(len(header)-labels)),
                      *[fmt(row) for row in rows]])


def historical():
    before = {r["tag"]:r for r in read(OLD/"medians.csv")}
    need(len(read(OLD/"index.csv"))==70,"old board coverage")
    rows = []
    for i, label in enumerate(POLICIES):
        r = before[f"B{i}"]
        need(r["n"]=="3","core replicates")
        rows.append([f"B{i} {label}",*(num(r[k]) for k in
                     ("first_s","decode_s","total_s","peak_rss_mib","mmc_mib"))])
    return table(["策略","首词秒","解码秒/词元","整次秒","峰值 RSS MiB","设备读取 MiB"],rows)


def external():
    data = read(OLD/"flexinfer/medians.csv",15)
    rows = []
    for suite in dict.fromkeys(r["suite"] for r in data):
        title = MODEL[suite.split("-")[0]]
        case = [r for r in data if r["suite"]==suite]
        times = {r["mode"]:num(r["decode_ms"]) for r in case}
        cap, = {r["cap_mib"] for r in case}
        need(all(r["n"]=="6" for r in case) and len(times)==3,"external replicates")
        rows.append([title,cap,times["mmap"],times["sync"],times["prefetch"]])
    return table(["模型","内存上限 MiB","mmap","同步","预取"],rows)


def story():
    rows = read(group("lanes")/"story.csv",7)
    order = "".join(r["run"][-1] for r in rows)
    need(order=="BAECEAB","unexpected order")
    window = group("l1")/"request.csv"
    probe = read(group("l1")/"probe.csv",6)
    run = all(r["below_whole"]=="1" for r in probe if r["method"]=="window")
    need(window.exists()==run,"L1 protocol")
    if run:
        rows.extend(read(window,1))
    rows.append(read(group("row")/"story.csv",3)[-1])
    need([int(r["start_epoch"]) for r in rows]==sorted(int(r["start_epoch"]) for r in rows),"timeline")
    body = []
    for i, r in enumerate(rows,1):
        key = r["run"][-1]
        body.append([f"{i} · {key} {NAMES[key]}",num(r["first_s"],3),num(r["body_s"],3),
                     num(r["total_s"],3),num(r["mmc_mib"]),num(r["peak_rss_mib"]),
                     r["retries"],r["fallback_rows"]])
    grid = table(["按实测顺序","首词秒","24 层秒","整次秒","设备读取 MiB","峰值 RSS MiB",
                  "重试","备用行"],body)
    lines = []
    for old in ("A","B"):
        effects = []
        for i,j in ((1,2),(5,4)) if old=="A" else ((0,2),(6,4)):
            a,b = D(rows[i]["first_s"]),D(rows[j]["first_s"])
            effects.append(f"{num(a-b,3)} 秒（{num(100*(a-b)/a)}%）")
        lines.append(f"- E 相对 {old} 的两次首词节省分别为"+"、".join(effects)+"。")
    errors = read(group("lanes")/"prediction-error.csv",4)
    parts = [num(r["observed_minus_predicted_s"],3) for r in errors if r["metric"]=="first_s"]
    lines.append("- 按同一方向配对，B 到 E 的首词节省量减去页数实验的预估分别为 "+"、".join(parts)+" 秒。")
    if run:
        forecasts = read(group("l1")/"prediction-error.csv", 2)
        need([row["baseline"] for row in forecasts]==["pair-B","reverse-B"], "L1 baselines")
        errors = "、".join(num(row["observed_minus_predicted_s"], 3) for row in forecasts)
        desc = ("D 的两个加权内核时间均低于原版。一次整机请求分别与两次 B 比较，24 层预填充"
                f"节省量减去[分段预测](../20261230-l1/prediction-error.csv)为 {errors} 秒。")
    else:
        desc = "D 在两次内核测试中未能同时胜出，按事先方案停止，该项没有整机计时。"
    return grid+"\n\n"+"\n".join(lines)+"\n\n"+desc


def longer():
    base = group("handoff")/"request.csv"
    second = group("lanes")/"long-request.csv"
    measured = {r["run"]:D(r["first_s"]) for r in read(group("lanes")/"story.csv", 7)}
    eligible = measured["early-E"]<measured["pair-B"] and measured["late-E"]<measured["reverse-B"]
    need(second.exists()==eligible,"241-token follow-up and 64-token decision disagree")
    rows = []
    for title,path in (("B 原四路",base),("E 交错四路",second)):
        if path==second and not path.exists():
            continue
        r, = read(path,1)
        need((r["prompt"],r["outputs"])==("241","3"),"long request shape")
        rows.append([title,num(r["first_s"],3),num(r["total_s"],3),num(D(r["matrix_bytes"])/2**20,3),
                     num(r["mmc_mib"]),num(r["peak_rss_mib"]),r["gap_bytes"]])
    result = table(["程序","首词秒","整次秒","逻辑矩阵 MiB","设备读取 MiB","峰值 RSS MiB","高于下界的字节"],rows)
    if eligible:
        errors = read(group("lanes")/"long-error.csv",4)
        parts = [num(r["observed_minus_predicted_s"],3) for r in errors if r["metric"]=="first_s"]
        need(len(parts)==2,"two long predictions, one board pair")
        result += ("\n\n同一对 B、E 的实测首词节省量减去两种页数预测，分别得到 " +
                   "、".join(parts)+" 秒。[预测偏差](../20261230-lanes/long-error.csv) · "
                   "[B 分层时间](../20261230-handoff/layers.csv) · [E 分层时间](../20261230-lanes/long-layers.csv)")
        b,e = read(base,1)[0],read(second,1)[0]
        def delta(k):
            return 100*(1-D(e[k])/D(b[k]))
        need(b["mmc_sectors"]==e["mmc_sectors"] and b["matrix_bytes"]==e["matrix_bytes"],
             "241-token read totals")
        result += (f"\n\n同一读量下，E 的首词时间比 B 低 {num(delta('first_s'))}%，整次耗时低 {num(delta('total_s'))}%。"
                   "两端各有一次长请求。")
    return result


def short(section):
    binary = section=="word"
    folder = group(section)
    path = folder/"runs.csv"
    if binary and not path.exists():
        need((folder/"NO_BOARD.md").is_file(),"missing board result")
        return "H 仅完成离线核对。[实板记录范围](../20261230-word/NO_BOARD.md)"
    rows = read(path,4 if binary else 6)
    output = []
    for r in rows:
        title = r["mode"]+(" / "+r["dot"] if binary else "")
        cpu = D(r["decode_worker_cpu_s"])
        output.append([r["key"]+" · "+title,num(r["first_s"],3),num(r["decode_s"],3),
                       num(D(r["decode_s"])/3,3),num(cpu,3) if cpu>=0 else "不可用",
                       num(r["decode_wait_s"],3),r["decode_requests"],r["decode_retries"],
                       r["decode_fallback_rows"],r["bypasses"]])
    key = "word_decode_pass" if binary else "direct_decode_pass"
    decision = (folder/"decision.txt").read_text().strip()
    need(decision in (key+"=0",key+"=1"),"invalid selection")
    name = "整字点积" if binary else "直接读取"
    status = "通过" if decision.endswith("1") else "未通过"
    return table(["进程","首词秒","解码合计秒","解码秒/词元","读线程 CPU 秒","前台等待秒",
                  "设备请求","重试","备用行","旁路"],output)+f"\n\n{name}{status}双向计时与零旁路条件。"


def combined():
    path=group("twin")/"request.csv"
    if not path.exists():
        need((group("twin")/"LIMITS.md").is_file(),"missing account of the last test")
        return "[测量范围](../20261230-twin/LIMITS.md)"
    r,=read(path,1)
    rows=[["I",r["reader"],r["single"],num(r["first_s"],3),num(r["body_s"],3),
          num(r["total_s"],3),num(r["mmc_mib"]),num(r["peak_rss_mib"]),
          r["retries"],r["fallback_rows"],r["bypasses"]]]
    return table(["版本","解码读法","单输入点积","首词秒","24 层秒","整次秒","设备读取 MiB",
                 "峰值 RSS MiB","重试","备用行","旁路"],rows,3)


def endpoints():
    base, final = read(group("final")/"requests.csv", 2)
    changes = {r["metric"]:r for r in read(group("final")/"effects.csv", 7)}
    labels = {"combined-I":"双行四路", "single-H":"交错四路"}
    need(base["run"]=="initial-B0" and final["run"] in labels, "matched engine names")
    rows = []
    for k, label in (("first_s","首词等待 s"), ("total_s","整次 s"), ("decode_s","一步解码 s"),
                     ("body_s","预填充 24 层 s"), ("matrix_bytes","逻辑矩阵 MiB"),
                     ("mmc_mib","设备读取 MiB"), ("peak_rss_mib","峰值 RSS MiB")):
        effect = changes[k]
        scale = (1<<20) if k=="matrix_bytes" else 1
        a, b = D(base[k]), D(final[k])
        need((a,b)==(D(effect["before"]),D(effect["after"])), "effect denominator")
        delta = D(effect["change_pct"])
        rows.append([label, num(a/scale,3), num(b/scale,3), ("+" if delta>0 else "")+num(delta)+"%"])
    result = table(["指标","B0 · 映射", labels[final["run"]],"变化"],rows)
    select = f"组合程序采用 {labels[final['run']]}，读法 {final['reader']}，单输入点积 {final['single']}。"
    gain = num(changes["total_s"]["rate_gain_pct"])
    io = num(changes["mmc_mib"]["rate_gain_pct"])
    return result + "\n\n" + select + f"等长请求吞吐提高 {gain}%，每 GiB 设备读取支持的请求数提高 {io}%。"


def render():
    return f"""# Nexys A7 上的 Qwen 推理实验总表

[技术报告](../../docs/onepass/index.html) · [复核与接板](../../bench/onboard/README.md) · [实验代码](../../bench/) · [历史报告](../20261226/report.html)

同一块 75 MHz 单核 RV32IMA 开发板，128 MiB DDR2，Qwen2.5-0.5B 紧凑 Q4，INT8 激活，FP32 KV。先按输入输出长度分组，再在组内比较。以下的首词包含初始化。设备读取是 Linux 对整张卡的统计。内核仿真、主机数据和外部实现单列。

## 64 输入、2 输出 · 原始映射与组合实现

[比较方案](../../bench/final/PROTOCOL.md) · [分步时间与读量](../20261230-final/phases.csv) · [B0 原始记录](../20261230-final/raw/) · [组合原始记录](../20261230-twin/raw/) · [内存采样](../20261230-final/memory.csv) · [相对变化](../20261230-final/effects.csv)

同板、同一份权重、同一组 64 个输入 ID 和 2 个输出。B0 按四输入分批，组合版按层一次预填充，均保留 1,024 个上下文位置和 FP32 KV。两端各一个进程。只读映射的逻辑访问按 mapped_bytes 计。整机扇区数另计，指令和页数实验不计入端到端耗时。

{endpoints()}

## 2 输入、3 输出 · B0 至 B6

每种策略 3 次独立进程，逐列取中位数。3 个输出中有 2 个逐词解码步。B4 在这一组中另有静态 KV 空间，B6 与 KV 共用 64 MiB。比较同预算和不同生成长度可看[全部 70 次实板实验](../20261226/README.md)与[逐次索引](../20261226/index.csv)。另列[分片内异常分布](../20261226/slots/core-offsets.csv)、[数值核验](../20261226/NUMERICS.md)、[逐层权重与 KV 质量实验](../20261226/kv-index/README.md)以及[批宽与容量规划](../20261226/planner/README.md)。

{historical()}

## 64 输入、2 输出 · 同一段故事

[原始 A/B 和标量 C](../20261230-onepass/raw/) · [四路交错 E](../20261230-lanes/raw/) · [预估误差](../20261230-lanes/prediction-error.csv) · [L1 分块 D](../20261230-l1/raw/) · [2 KiB 对齐 F](../20261230-row/raw/)

A 是 B6 首遍填充。A 至 F 是新对照的程序名。首词前的 24 层时间按批相加，不含词表。整次列包含一次解码。B、A 与 E 在前后两侧相反排序。E 是看到 B 进度后追加的实验。C 与 F 各一个进程，各层与各词元不重复算作样本。

{story()}

## 241 输入、3 输出 · 交还工作区后继续解码

[原始时间线](../20261230-handoff/raw/) · [交错布局的长请求记录](../20261230-lanes/raw/) · [长度范围和读量证明](../onepass/README.md) · [长度外推](../20261230-lanes/DURATION.md) · [实测误差](../20261230-lanes/duration-error.csv)

241 个位置分成 60 个完整的四路组，末尾一个位置采用标量内核。预填充结束后保留最后一个隐藏向量，归还工作区，将已校验的部分词表常驻。下界只统计正常逻辑矩阵请求。

{longer()}

## 2 输入、4 输出 · 解码阶段的 SD 权重读取

[三种模式与对照条件](../../bench/sector/PROTOCOL.md) · [读取器原始日志](../20261230-sector/raw/) · [卡与控制器](../20261230-sd/README.md) · [槽容量证明](../20261230-sector/SLOTS.md) · [请求数差额](../20261230-sector/device-delta.csv)

G 在同一程序内切换整行读取、扇区接续、扇区接续加直接读取。以下两张表除首词外各列只计 3 个解码步。读线程 CPU 与前台等待不能直接相加。每一行对应独立进程。每个方向分别判断，重试与备用修复计入时间。

{short("sector")}

## 同一解码请求 · 改变 RV32 取数方式

[单输入点积与判断条件](../../bench/word/PROTOCOL.md) · [离线计数](../20261230-word/instructions.csv) · [原始记录](../20261230-word/raw/)

H 另编一个程序，读法由 G 的两轮结果决定。比较 H 内部逐字节与整字加载。H 和 G 的进程不配成一对。

{short("word")}

## 64 输入、2 输出 · 双行四路组合

[内核设计和准入条件](../../bench/twin/PROTOCOL.md) · [汇编指令](../20261230-twin/loop.csv) · [原始记录](../20261230-twin/raw/) · [整机与微测差值](../20261230-twin/README.md)

I 让两行权重共用四个输入，读法和单输入点积由前两组判断。与 E 使用同一输入。组合结果只说明整个程序的表现，各项节省不能直接相加。

{combined()}

## FlexInfer · ARM64 Linux 容器

[公开实现的独立复现](../20261226/flexinfer/README.md) · [原始日志](../20261226/flexinfer/raw/) · [逐进程结果](../20261226/flexinfer/runs.csv)

Mac 上每种设置 6 次，每次生成 16 个词元，表列解码的中位数，单位为**毫秒/词元**。共 90 次计时，另做 9 次系统调用跟踪。Qwen 兼容版调整了图节点门槛。没有在 A7 上运行 FlexInfer，跨设备不计算加速比。

{external()}

## 复核方法

从推理仓库根目录运行 `python3 -B bench/recheck.py`。它核对全部分组的原始记录、输出、计算表与本页。工程包解压后可加 `--artifacts artifacts` 核对 ELF 与原始压缩轨迹。公式与校验所需的数据均保存在仓库内，重新运行模型需要另备权重和对应工具链。

**注**　部分板测中的[串口查询](../20261230-onepass/QUERIES.md)可能影响文件页驻留和推理耗时，现有数据无法单独量化这一偏差。
"""


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--emit",action="store_true",help="create, never replace, the completed index")
    args = cli.parse_args()
    source = render()
    for link in re.findall(r"\]\(([^)]+)\)",source):
        target = (INDEX.parent/link).resolve()
        need(ROOT in target.parents and target.exists(),"missing relative link "+link)
    if args.emit:
        INDEX.parent.mkdir(exist_ok=True)
        with INDEX.open("x") as f:
            f.write(source)
    need(INDEX.read_bytes()==source.encode(),"summary differs from checked tables")
    print("Cross-experiment report verified.")


if __name__=="__main__":
    main()
