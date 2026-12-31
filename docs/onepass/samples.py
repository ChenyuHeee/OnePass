"""Keep the manuscript's experimental cells in sync with completed A7 measurement groups."""
from argparse import ArgumentParser
from decimal import Decimal as D, ROUND_HALF_UP
from statistics import median
from pathlib import Path
import csv
import re

import english

from vector import RES
from evidence import traces, lanes, captured

HERE=Path(__file__).resolve().parent
DASH="-"
NAMES={"2a":"numerics","10a":"offsets","12a":"flex-paths","9a":"slot-locations",3:"prefill-runs",4:"l1",5:"pairs",6:"rowfit","6a":"kv-candidates","6b":"kv-precision",8:"long-story","8a":"duration",9:"decode-runs",
       11:"other-policies",14:"matched-b0"}


def group(name):
    return RES/("20261230-"+name)


def data(name, filename):
    file=group(name)/filename
    if not file.exists():
        return []
    with file.open() as f:
        return list(csv.DictReader(f))


def one(name, filename):
    records=data(name,filename)
    if not records:
        return None
    row,=records
    return row


def num(x,n=2):
    return f"{D(x).quantize(D(1).scaleb(-n),rounding=ROUND_HALF_UP):,.{n}f}"


def cells(r, fields):
    return [num(r[k],n) if r else DASH for k,n in fields]


def table(head, rows, left=1):
    def line(r):
        if len(r)!=len(head):
            raise ValueError("table width")
        return "| "+" | ".join(r)+" |"
    return "\n".join([line(head),line(["---"]*left+["---:"]*(len(head)-left)),*[line(x) for x in rows]])


def numerics():
    with (RES/"20261226/numerics.csv").open() as f:
        records=list(csv.DictReader(f))
    runs={platform:[r for r in records if r["platform"]==platform]
          for platform in ("rv32","mac","cc","clang-19")}
    assert all([int(s["step"]) for s in run]==list(range(1,17)) for run in runs.values())
    def mismatched(run,k):
        return [i for i,(a,b) in enumerate(zip(runs["rv32"],run,strict=True),1) if a[k]!=b[k]]
    rows=[]
    for key,title in (("mac","Mac · ARM64"),("cc","Linux · ARM64 GCC"),("clang-19","Linux · ARM64 Clang")):
        run=runs[key]
        diff=[mismatched(run,k) for k in ("token","top_five","logits")]
        for checks,field in zip(diff[1:],("rv32_top5_match","rv32_checksum_match"),strict=True):
            assert checks==[int(s["step"]) for s in run if s[field]=="0"]
        steps="、".join(map(str,diff[2])) if diff[2] else "无"
        rows.append([title]+[str(len(a)) for a in diff]+[steps])
    return table(["主机构建","ID","前五名","词表校验","校验差异所在步"],rows)


def offset_rates():
    with (RES/"20261226/slots/core-offsets.csv").open() as f:
        records=list(csv.DictReader(f))
    rows=[]
    for r in records:
        total,front,events,early=[int(r[k]) for k in ("rows","head_rows","events","head_events")]
        assert total==int(r["steps"])*456064 and 0<front<total and 0<=early<=events
        rate=lambda v,n:num(D(v)*1000000/n)
        rows.append([r["tag"],{"prefill":"预填充","decode":"解码"}[r["phase"]],f"{total:,}",
                     str(events),str(early),rate(early,front),rate(events-early,total-front)])
    assert len(rows)==6
    return table(["策略","阶段","总访问行","异常","头部异常","头部 / 百万","其余 / 百万"],rows,2)


def flex_paths():
    with (RES/"20261226/flexinfer/traces.csv").open() as f:
        raw=list(csv.DictReader(f))
    traces={(s["model"],s["mode"]):s for s in raw}
    assert len(traces)==len(raw)==9
    rows=[]
    for model,name in (("smol360","SmolLM2-360M"),("smol","SmolLM2-135M"),("qwen","Qwen 兼容版")):
        mmap,sync,prefetch=[traces[model,mode] for mode in ("mmap","sync","prefetch")]
        assert (mmap["direct"],mmap["pread_calls"])==("0","0")
        assert (sync["reader_tids"],prefetch["reader_tids"])==("1","2")
        assert sync["direct"]==prefetch["direct"]=="1"
        assert sync["mlock_requested_bytes"]==prefetch["mlock_requested_bytes"]
        rows.append([name,sync["pread_calls"],prefetch["pread_calls"],
                     num(D(sync["pread_bytes"])/2**20),num(D(prefetch["pread_bytes"])/2**20),
                     num(D(sync["mlock_requested_bytes"])/2**20)])
    return table(["模型","同步次数","预取次数","同步 MiB","预取 MiB","申请锁定 MiB"],rows)


def prefill(runs):
    rows=[]
    for name, label in (("pair-A","A₁ · B6 First-Fill"),("reverse-A","A₂ · B6 First-Fill"),
                        ("pair-B","B₁ · Token-Major"),("reverse-B","B₂ · Token-Major"),
                        ("control-C","C · Scalar"),("early-E","E₁ · Group-Interleaved"),
                        ("late-E","E₂ · Group-Interleaved"),("cache-D","D · L1-Blocked")):
        r=runs.get(name)
        if name=="cache-D" and not r:
            probes=[s for s in data("l1","probe.csv") if s["method"]=="window"]
            if probes and not all(p["below_whole"]=="1" for p in probes):
                label="D · 未入选"
        rows.append([label]+cells(r,[("first_s",2),("body_s",2),("wait_s",3),("total_s",2),("mmc_mib",2)]))
    return table(["实现","首词延迟 (s)","24 层 (s)","分片等待 (s)","总延迟 (s)","设备读取 (MiB)"],rows)


def window():
    records=data("l1","probe.csv")
    rows=[]
    for method, title in (("whole","整行"),("rows","仅调整行数"),("window","每段 5 组")):
        for turn in (1,2):
            r=next((x for x in records if x["method"]==method and int(x["round"])==turn),None)
            rows.append([title,("正序" if turn==1 else "反序")]+cells(r,[("short_s",4),("long_s",4)])+
                        [(num(r["reduction_pct"])+"%") if r else DASH])
    return table(["内核 D","次序","896 维 (s)","4,864 维 (s)","加权降幅"],rows,2)


def pairs():
    times={}
    raw=group("twin")/"raw"
    if (raw/"micro.sd").is_file():
        for r in lanes.r.fields((raw/"micro-twin.txt").read_text(),"probe"):
            k=(int(r["pass"]),int(r["width"]),r["mode"])
            assert k not in times and r["equal"]=="6144"
            times[k]=D(r["seconds"])
        assert len(times)==8
    rows=[]
    for w in (896,4864):
        for i in (1,2):
            rawrow=[f"{w:,}","正序" if i==1 else "反序"]
            if times:
                x,y=times[i,w,"single"],times[i,w,"twin"]
                rawrow+=[num(x,4),num(y,4),num(100*(x-y)/x)+"%"]
            else:
                rawrow+=[DASH]*3
            rows.append(rawrow)
    return table(["内核 I · 行宽","次序","单行四路 (s)","双行四路 (s)","耗时降幅"],rows,2)


def kvtest(runs):
    rows=[]
    for key, label in (("early-E","E₁ · 逐位置"),("late-E","E₂ · 逐位置"),("rowfit-F","F · 2 KiB 位置对")):
        rows.append([label]+cells(runs.get(key),[("first_s",3),("decode_s",3),
                    ("total_s",3),("mmc_mib",3),("peak_rss_mib",2)]))
    return table(["KV 布局","首词延迟 (s)","解码 (s)","总延迟 (s)","设备读取 (MiB)","峰值 RSS (MiB)"],rows)


def kv_candidates():
    root=RES/"20261226/kv-index"
    def by_mode(filename):
        with (root/filename).open() as f:
            return {(r["case"],r["method"],r["r"],r["k"]):r for r in csv.DictReader(f)}
    plans,quality=by_mode("plans.csv"),by_mode("quality.csv")
    rows=[]
    for case,title in (("register","长台账"),("voyage","观测日记")):
        for method,size,label in (("rows","256","逐头 256"),("rows","128","逐头 128"),
                                  ("shared","256","共享 256")):
            key=case,method,size,"64"
            plan,trial=plans[key],quality[key]
            assert plan["heads"]=="2688" and plan["steps"]==trial["steps"]=="8"
            rows.append([title,label]+[num(D(plan[k])*100)+"%" for k in ("k_block","recall","mass")]+
                        [trial["free_prefix"]+"/8"])
    return table(["输入","候选","块覆盖率","前 64 名召回率","概率质量","一致前缀"],rows,2)


def kv_precision():
    with (RES/"20261226/kv-index/split/summary.csv").open() as f:
        tests={r["trial"]:r for r in csv.DictReader(f) if r["group"]=="evaluation"}
    rows=[]
    for code,label in (("control","全 FP32"),("keys","仅 K"),("values","仅 V"),
                       ("early","前 12 层"),("late","后 12 层"),("low","低 KL 的 24 项"),
                       ("high","高 KL 的 24 项"),("all","全 BF16")):
        r=tests[code]
        assert (r["cases"],r["steps"])==("4","32")
        assert int(r["kv_used"])==(24 if code=="control" else 12 if code=="all" else 18)<<20
        rows.append([label,num(D(r["kv_used"])/(1<<20),0),num(D(r["read_bytes"])/(1<<20)),
                     num(r["mean_kl"],6),r["forced_match"]+"/32",r["free_complete"]+"/4"])
    return table(["存储方案","KV (MiB)","矩阵读取 (MiB)","平均 KL","首选一致","整段一致"],rows)


def longer():
    rows=[]
    for label,name,prefix in (("B · 输入优先","handoff",""),("E · 量化组交错","lanes","long-")):
        r=one(name,prefix+"request.csv")
        phases=data(name,prefix+"phases.csv")
        if r:
            assert (r["prompt"],r["outputs"])==("241","3") and len(phases)==3
            values=[num(r["first_s"],2),num(phases[1]["elapsed_s"],2),num(phases[2]["elapsed_s"],2),
                    num(r["total_s"],2),num(D(r["matrix_bytes"])/2**20,3),num(r["mmc_mib"],2)]
        else:
            values=[DASH]*6
        rows.append([label]+values)
    return table(["预填充","首词延迟 (s)","解码 1 (s)","解码 2 (s)","总延迟 (s)","矩阵读取 (MiB)","设备读取 (MiB)"],rows)


def durations():
    source=data("lanes","duration-error.csv")
    assert [(r["order"],r["engine"]) for r in source]==[("1","B"),("1","E"),("2","B"),("2","E")]
    measured={"B":data("handoff","phases.csv")[0],"E":data("lanes","long-phases.csv")[0]}
    rows=[]
    for r in source:
        engine=r["engine"]
        actual=D(r["observed_s"])
        assert measured[engine]["phase"]=="prefill" and actual==D(measured[engine]["body_s"])
        def error(field):
            delta=100*(D(r[field+"_s"])-actual)/actual
            assert num(abs(delta))==num(r[field+"_abs_pct"])
            return ("−" if delta<0 else "+" if delta>0 else "")+num(abs(delta))+"%"
        rows.append([r["order"],engine,num(actual),num(r["linear_s"]),error("linear"),
                     num(r["predicted_s"]),error("predicted")])
    return table(["标定轮","版本","实测 (s)","线性 (s)","线性误差","修正 (s)","修正误差"],rows,2)


def decode():
    rows=[]
    for name, methods, order in (("sector",{"s":"G · 整行缓冲","f":"G · 对齐缓冲","d":"G · 直接 I/O"},
                                  "s1 f1 d1 d2 f2 s2"),
                                 ("word",{"b":"H · 逐字节","w":"H · 32 位打包"},"b1 w1 w2 b2")):
        measured={r["key"]:r for r in data(name,"runs.csv")}
        assert not measured or list(measured)==order.split()
        for key in order.split():
            r=measured.get(key)
            values=cells(r,[("first_s",2),("decode_s",2),("decode_worker_cpu_s",2),
                            ("decode_wait_s",2),("decode_requests",0),("decode_retries",0),("bypasses",0)])
            if r and D(r["decode_worker_cpu_s"])<0:
                values[2]="无计数"
            rows.append([methods[key[0]],key[1]]+values)
    return table(["I/O 或点积","轮次","首词延迟 (s)","解码 (s)","读取 CPU (s)","分片等待 (s)","请求","重试","回退"],rows)


def locations():
    samples={r["key"]:r for r in data("word","slot-focus.csv")}
    samples["final"]=one("final","slot-focus.csv")
    out=[]
    for key,label in (("d1","G · 直接 I/O 1"),("d2","G · 直接 I/O 2"),("b1","H · 逐字节 1"),
                      ("w1","H · 32 位打包 1"),("w2","H · 32 位打包 2"),("b2","H · 逐字节 2"),
                      ("final","完整 OnePass")):
        r=samples.get(key)
        def count(x):
            return f'{int(r[x+"_anomalies"]):,} / {int(r[x+"_rows"]):,}' if r else DASH
        out.append([label,"64 / 2" if key=="final" else "2 / 4",
                    *[count(x) for x in ("slot0","slot1","focus")]])
    return table(["版本","输入 / 输出","槽 0","槽 1","Up 首个分片后半区"],out,2)


def historic():
    with (RES/"20261226/index.csv").open() as f:
        records=list(csv.DictReader(f))
    rows=[]
    for tag, label in (("first","B3 首次遍历驻留"),("chunk","B3 分块预装"),("long4","B3 批宽 4"),
                       ("long8","B3 批宽 8"),("long6","B6 预装"),("long6first","B6 首次遍历驻留"),
                       ("wide4","B4 固定"),("wide6c","B6 限额"),("wide6","B6 共享"),
                       ("deep4","B4 固定"),("deep6","B6 共享"),("seq2","B2 双槽"),
                       ("seq3","B3 预装"),("seq4first","B4 首次遍历驻留"),("seq6first","B6 首次遍历驻留")):
        tests=[r for r in records if r["tag"]==tag]
        assert len(tests)==(4 if tag.startswith("seq") else 3)
        load,={r["inputs"]+" / "+r["outputs"] for r in tests}
        keys=["first_s","decode_s","total_s","mmc_mib"]
        rows.append([load,label,str(len(tests))]+[num(median([D(r[k]) for r in tests])) for k in keys])
    return table(["输入 / 输出","策略","次数","首词延迟 (s)","解码 (s/token)","总延迟 (s)","设备读取 (MiB)"],rows,2)


def endpoints():
    records=data("final","requests.csv")
    if records:
        base,opt=records
        assert base["run"]=="initial-B0" and opt["run"] in ("combined-I","single-H")
        return base,opt
    raw=group("final")/"raw"
    if captured("final","initial"):
        text=(raw/"initial-b6.txt").read_text()
        assert lanes.r.control(text)==lanes.r.REFERENCE
        return lanes.r.profile(text,"initial-B0","b0")[0],None
    return None,None


def final_table():
    base,opt=endpoints()
    rows=[]
    for title,k,scale,n,reciprocal in (("首词延迟 (s)","first_s",1,3,False),
            ("端到端延迟 (s)","total_s",1,3,False),("单步解码 (s)","decode_s",1,3,False),
            ("逻辑矩阵访问 (MiB)","matrix_bytes",1<<20,3,False),("设备读取 (MiB)","mmc_mib",1,3,False),
            ("峰值 RSS (MiB)","peak_rss_mib",1,2,False),("吞吐 (请求/h)","total_s",3600,3,True),
            ("读取效率 (请求/GiB)","mmc_mib",1024,3,True)):
        def value(record):
            x=D(record[k])
            return scale/x if reciprocal else x/scale
        def cell(record):
            return num(value(record),n) if record else DASH
        pct=DASH
        if opt:
            delta=100*(value(opt)/value(base)-1)
            pct=("+" if delta>0 else "−" if delta<0 else "")+num(abs(delta))+"%"
        rows.append([title,cell(base),cell(opt),pct])
    return table(["指标","B0 · 内存映射","完整 OnePass","相对 B0"],rows)


def all_tables():
    runs={s["run"]:s for s in traces()}
    for g,n in (("l1","request.csv"),("row","story.csv")):
        for r in data(g,n):
            runs[r["run"]]=r
    return {"2a":numerics(),"10a":offset_rates(),"12a":flex_paths(),3:prefill(runs),4:window(),5:pairs(),6:kvtest(runs),
            "6a":kv_candidates(),"6b":kv_precision(),8:longer(),"8a":durations(),
            9:decode(),"9a":locations(),11:historic(),14:final_table()}


def sync(text, *, en=False):
    for number,table_text in all_tables().items():
        if en:
            table_text=english.table(table_text)
        marker=f"Table {number}. " if en else f"表 {number}　"
        pattern=r"^(?:\|[^\n]*\n)+(?=\n\*"+re.escape(marker)+")"
        text,count=re.subn(pattern,table_text+"\n",text,flags=re.M)
        assert count==1, number
    return text


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--sync",action="store_true")
    args=parser.parse_args()
    for name in ("article.md","article.en.md"):
        file=HERE/name
        old=file.read_text()
        result=sync(old,en=name=="article.en.md")
        if args.sync and result!=old:
            file.write_text(result)
        if file.read_text()!=result:
            raise ValueError("refresh article tables with samples.py --sync")
        print(f"{name}: verified measurements in {len(NAMES)} experimental tables.")
