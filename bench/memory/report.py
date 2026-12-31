#!/usr/bin/env python3
"""Build the standalone experiment reader from verified per-run tables. No network or packages."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import csv
import json
from analyze import require, SUITES
from inventory import primary_only

HERE = Path(__file__).resolve().parent
CORE = sorted(SUITES["core"][1])
MIB = 2**20


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def generation(root):
    tags = ["seq2","seq3","seq4first","seq6first"]
    if not (root/"sustained"/"runs.csv").exists():
        return []
    times = {(r["tag"],int(r["generated"])):float(r["first_plus_decode_s"])
             for r in records(root/"analysis"/"generation.csv") if r["tag"] in tags}
    deltas = {(r["variant"],int(r["generated"])):(float(r["delta_s"]),int(r["lower"]))
              for r in records(root/"analysis"/"generation-pairs.csv") if r["base"]=="seq2"}
    require(len(times)==64 and len(deltas)==48,"sustained generation coverage")
    return [[[times[tag,n],*deltas.get((tag,n),(None,None))] for tag in tags] for n in range(1,17)]


def external(root):
    if not (root/"flexinfer"/"medians.csv").is_file():
        return []
    groups = records(root/"flexinfer"/"medians.csv")
    points = []
    for suite in ("smol360-low","smol360-high","smol-low","smol-high","qwen-652"):
        modes = {r["mode"]:r for r in groups if r["suite"]==suite}
        limits = {int(r["cap_mib"]) for r in modes.values()}
        require(len(limits)==1 and len(modes)==3 and all(int(r["n"])==6 for r in modes.values()),
                "incomplete external comparison")
        points.append([limits.pop(),*[float(modes[m]["decode_ms"]) for m in ("mmap","sync","prefetch")]])
    return points


def progress(root,groups):
    folder = root/"checkpoint"
    if "deep4" in groups and (root/"kv-index"/"report.html").is_file():
        banner=('<p class="note"><strong>70 次主推理板测</strong> · '
                '<a href="kv-index/report.html">逐层查看权重、KV 和注意力</a> · '
                '<a href="board/resume/README.md">断开后的数据核对</a></p>')
        effects={r["metric"]:float(r["paired_delta"]) for r in records(root/"analysis"/"effects.csv")
                 if r["suite"]=="deep" and r["base"]=="deep4" and r["variant"]=="deep6"}
        note=('<div id="long-prompt"><h3>64 个输入，2 个输出，B6 相对 B4 的变化</h3>'
              f'<p class="note">均提前加载，共用相同的 64 MiB 预算。三轮配对取中位数。整次 {effects["total_s"]:+.2f} 秒，'
              f'读卡 {effects["mmc_mib"]:+.2f} MiB，峰值 RSS {effects["peak_rss_mib"]:+.2f} MiB。'
              '静态预留的 KV 在写入前可以不占实际物理页。'
              '<a href="analysis/effects.csv">逐项变化与范围</a> · '
              '<a href="kv-index/report.html">查看 24 层</a></p></div>')
        if (root/"index.csv").is_file():
            index=records(root/"index.csv")
            if primary_only(root):
                require(len(index)==70 and all(r["program"]=="a7-qwen" for r in index),
                        "expected 70 main measurements")
                banner=('<p class="note"><strong>70 次主推理板测已收齐</strong> · '
                        '<a href="planner/report.html">按输入与输出长度选策略</a> · '
                        '<a href="kv-index/report.html">逐层查看权重和 KV</a> · '
                        '<a href="index.csv">原始记录索引</a> · '
                        '<a href="board/resume/README.md">跨重启核对</a></p>')
                example,=[x for x in records(root/"planner"/"joint.csv")
                          if x["prompt"]=="64" and x["output"]=="2"]
                banner+=('<p class="note"><strong>另外计算的联合策略</strong> · 64 个输入、2 个输出时，'
                         f'把 8 批预填充合为 {example["prefill"]} 批，相对 B6 首次填充的逻辑矩阵读取量'
                         f'从 {int(example["stock"])/MIB:,.2f} 降至 {int(example["joint"])/MIB:,.2f} MiB。'
                         '原型已在 Mac 和 RV32 模拟器核对输出，未在 A7 计时。'
                         '<a href="planner/README.md">查看假设和证明</a></p>')
                return banner,note
            require(len(index)==86 and sum(r["program"]=="a7-qwen" for r in index)==70,
                    "expected 70 main and 16 diagnostic trials")
            banner=('<p class="note"><strong>实板记录已收齐</strong> · '
                    '<a href="index.csv">70 次主推理与 16 次缓冲槽诊断</a> · '
                    '<a href="kv-index/report.html">逐层查看权重、KV 和注意力</a> · '
                    '<a href="board/resume/README.md">跨重启核对</a></p>')
            rows=records(root/"slots"/"summary.csv")
            labels={"left":"同步固定左槽","right":"同步固定右槽","alternate":"同步交替","prefetch":"异步交替"}
            require({r["mode"] for r in rows}==set(labels) and
                    len(rows)==4 and all(int(r["n"])==4 for r in rows),"slot checks")
            modes=[]
            for row in rows:
                modes.append(f'<tr><td>{labels[row["mode"]]}</td><td>{float(row["decode_s"]):.2f}</td>'
                             f'<td>{int(row["suspect"])}</td><td>{int(row["head_suspect"])}</td>'
                             f'<td>{int(row["fallback"])}</td></tr>')
            note+=('<div id="slot-results" style="margin-top:24px"><h3>独立缓冲槽诊断</h3>'
                   '<p class="note">各 4 次，单项覆盖 5,472,768 次矩阵行访问。解码取中位数，'
                   '恢复路径行数与备用读取行数为四次合计。首段按分片内行起点小于 16 KiB 归类。</p>'
                   '<table><thead><tr><th>方式</th><th>解码 s/t</th><th>恢复行</th><th>首段恢复</th>'
                   '<th>备用行</th></tr></thead><tbody>'+''.join(modes)+'</tbody></table>'
                   '<p class="note">诊断增加了观测开销。左、右表示进程内的分配顺序。'
                   '数据不足以确定异常的硬件来源。<a href="slots/README.md">详细解释</a> · '
                   '<a href="slots/differences.csv">逐行差异</a> · <a href="slots/exposure.csv">分组分母</a></p></div>')
        return banner,note
    if "deep4" in groups or not (folder/"index.csv").exists():
        return "",""
    index = records(folder/"index.csv")
    closed = sum(r["status"]=="closed" for r in index)
    rows = [r for r in index if r["suite"]=="deep"]
    require(closed==64 and len(index)==67 and
            [(r["round"],r["policy"],r["status"]) for r in rows]==[
                ("h1","B4","pair"),("h1","B6","pair"),("h2","B6","unpaired")],
            "unexpected interrupted suite")
    require(all(r["file"]==f'board/deep-{r["round"]}-deep{r["policy"][1]}.txt' for r in rows),
            "unexpected deep log path")
    banner = ('<p class="note"><strong>12 月 27 日阶段结果</strong> · '
              f'<a href="checkpoint/index.csv">{len(index)} 份完整板测记录</a>，'
              f'其中 {closed} 份来自已结束的组，另有 <a href="#long-prompt">3 份长输入记录</a>。'
              '缓冲槽诊断尚未上板。</p>')
    body = []
    for r in rows:
        label = f'第 {r["round"][1]} 轮 {r["policy"]}'
        entries = "".join(f'<td>{float(r[k]):.2f}</td>' for k in ("total_s","peak_rss_mib","mmc_mib"))
        body.append(f'<tr><td><a href="{r["file"]}">{label}</a></td>{entries}<td>{int(r["evicted"])}</td></tr>')
    a,b = rows[:2]
    def saving(key):
        return float(a[key])-float(b[key])
    table = ('<div id="long-prompt"><h3>64 个输入，2 个输出 · 仅一轮配对</h3>'
             '<p class="note">每次写入 65 个 KV 位置。B4 和 B6 的权重和 KV 总预算均为 64 MiB。'
             '表中每行对应一次运行，点击轮次可看原始日志。</p>'
             '<table><thead><tr><th>记录</th><th>整次 s</th><th>RSS MiB</th><th>读卡 MiB</th>'
             '<th>驱逐片数</th></tr></thead><tbody>'+''.join(body)+'</tbody></table>'
             f'<p class="note">第一轮 B6 少读 {saving("mmc_mib"):.2f} MiB，整次快 {saving("total_s"):.2f} 秒，'
             f'峰值 RSS 高 {-saving("peak_rss_mib"):.2f} MiB。'
             '第二轮 B4 的最后一份快照只到第 56 个输入位置，该轮 B6 单列。'
             '<a href="checkpoint/phases.csv">逐步数据</a> · <a href="checkpoint/README.md">统计范围</a></p></div>')
    return banner,table


def render(root):
    runs = records(root/"runs.csv")
    if (root/"sustained"/"runs.csv").exists():
        runs.extend(records(root/"sustained"/"runs.csv"))
    phases = records(root/"phases.csv")
    layers = records(root/"layers.csv")
    geometry = records(root/"placement.csv")
    counters = ["first_s","decode_s","total_s","peak_rss_mib","mmc_mib","avg_wait_s","init_s",
                "avg_check_s","avg_matvec_s","avg_vocab_s","direct","kswapd","retries","evicted"]
    data = {}
    for tag in sorted({r["tag"] for r in runs}):
        items = [r for r in runs if r["tag"]==tag]
        rows = {k: [float(r[k]) for r in items] for k in counters}
        group = dict(m={k:median(v) for k,v in rows.items()}, files=[r["file"] for r in items],
                     values=rows)
        if tag in CORE:
            place = next(p for p in geometry if p["policy"]==tag)
            decode = {(p["file"],p["pos"]) for p in phases if p["tag"]==tag and p["phase"]=="decode"}
            group.update(segments=int(place["file_segments"]), matrix=int(place["matrix_bytes"])/MIB,
                         vocab=int(place["vocab_bytes"])/MIB, layer=[])
            for index in range(1,25):
                matches = [l for l in layers if (l["file"],l["pos"]) in decode and int(l["layer"])==index]
                missed = {int(m["nonresident_bytes"]) for m in matches}
                require(len(matches)==2*len(items) and len(missed)==1,"incomplete decode layer")
                group["layer"].append([missed.pop()/MIB,round(median(float(m["elapsed_s"]) for m in matches),5)])
        data[tag] = group
    require(set(CORE)<=data.keys(),"missing core data")
    order = ["static","paged","elastic"]
    growth = records(root/"context"/"growth.csv")
    cases = [[g for g in growth if g["case"]==k] for k in order]
    summary = {r["case"]:r for r in records(root/"context"/"summary.csv")}
    accum = [int(summary[k]["preload_bytes"]) for k in order]
    require([len(c) for c in cases]==[129]*3,"context length")
    timeline = []
    for group in zip(*cases):
        require(len({c["positions"] for c in group})==1,"positions")
        line = [int(group[0]["positions"])]
        for i,r in enumerate(group):
            accum[i] += int(r["matrix_read_bytes"])
            w,kv = int(r["cached_bytes"]),int(r["reserved_kv_bytes"])
            require(w+kv<=64*MIB,"capacity")
            line.append([w/MIB,kv/MIB,int(r["evicted"]),accum[i]])
        timeline.append(line)
    for i,k in enumerate(order):
        require(accum[i]==sum(int(summary[k][s]) for s in ["matrix_read_bytes","preload_bytes"]),"traffic")
    payload = json.dumps(dict(runs=data,kv=timeline,steps=generation(root),flex=external(root)),
                         ensure_ascii=False,separators=(",",":"),allow_nan=False)
    template = (HERE/"report.html.in").read_text()
    require(template.count("@@DATA@@")==1,"report placeholder")
    banner,long_prompt = progress(root,data)
    if "deep4" in data and (root/"kv-index"/"report.html").is_file():
        extra='<a href="kv-index/report.html">分层实验</a>'
        if (root/"planner"/"report.html").is_file():
            extra+='<a href="planner/report.html">策略计算器</a>'
        if (root/"index.csv").is_file() and not primary_only(root):
            extra+='<a href="#slot-results">缓冲槽</a>'
        template=template.replace("</nav>",extra+"</nav>")
    template = template.replace("@@CHECKPOINT@@",banner).replace("@@LONG_PROMPT@@",long_prompt)
    return template.replace("@@DATA@@",payload.replace("<",r"\u003c"))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    (a.out or a.root/"report.html").write_text(render(a.root))
