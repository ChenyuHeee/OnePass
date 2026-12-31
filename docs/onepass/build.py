#!/usr/bin/env python3
"""Render the A7 technical report. python -m pip install markdown==3.6 for rebuilds only."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import re

import markdown
import figures
import samples

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
from html import escape
from downloads import source_archive, tabular

NAV=[("hardware","板级架构"),("model","模型与流程"),("architecture","系统设计"),
     ("storage","权重读取"),("prefill","激活布局"),("projection","投影内核"),
     ("attention","注意力与 KV"),("handoff","工作区复用"),("decode","逐词解码"),
     ("policies","B0–B6"),("flexinfer","FlexInfer"),("results","整机对比")]

WIDGET="""<aside id="comparison" class="details" hidden>
<details><summary>计算模型　512 个输入词元的批次划分与读取量</summary>
<p>固定分区按已知的输出长度选择批宽，阶段复用仅依赖输入长度。下列数值为按容量计算的逻辑矩阵读取量。</p>
<div class="control" lang="en">
<label for="length">Output tokens <output id="selected" for="length">17</output></label>
<input id="length" type="range" min="1" max="513" value="17" step="1">
</div>
<div class="choices" lang="en"><span>Breakpoints</span>
"""+"".join(f'<button type="button" data-g="{g}">{g}</button>' for g in (1,16,17,239,240,513))+"""
</div>
<div id="result" aria-live="polite" aria-atomic="true">
<div class="plan" lang="en">
<div><span>Static partition</span><strong id="static"></strong><span id="oldReads"></span></div>
<div><span>Workspace reuse</span><strong>512</strong><span id="newReads"></span></div>
</div>
<p class="difference" id="delta"></p><p class="explain" id="explain"></p>
</div></details></aside>"""

PAGE_MODEL="""<aside id="page-model" class="details" hidden>
<details><summary>计算模型　四项 DTLB 的循环替换</summary>
<p>以下按填入次序替换，命中时队列不变。虚拟页号仅用于推演，结果未使用硬件事件计数。</p>
<div lang="en">
<div class="page-top"><div class="page-buttons" role="group" aria-label="Page count">
<button type="button" data-pages="3">3 pages</button>
<button type="button" data-pages="4">4 pages</button>
<button type="button" data-pages="5">5 pages</button>
</div><div class="page-value"><span>Steady-state refills</span><strong id="refill-count"></strong></div></div>
<div class="page-caption">Access order</div>
<div class="visits" role="group" aria-label="Current memory access">
<button type="button" data-visit="0">W<strong></strong></button>
<button type="button" data-visit="1">X0<strong></strong></button>
<button type="button" data-visit="2">X1<strong></strong></button>
<button type="button" data-visit="3">X2<strong></strong></button>
<button type="button" data-visit="4">X3<strong></strong></button>
</div>
<div class="page-caption">DTLB before access · oldest first</div>
<div class="slots"><span></span><span></span><span></span><span></span></div>
<div aria-live="polite"><p id="refill-why"></p></div>
<button type="button" id="refill-next"></button>
</div></details></aside>"""

CARRY_MODEL="""<aside id="carry" class="details" hidden>
<details><summary>计算模型　读槽容量与跨界矩阵行</summary>
<p>文件读取次数与设备请求数覆盖一步解码的所有矩阵。下图以扇区对齐的矩阵起点为例，展示前四个读槽边界两侧的行片段长度。</p>
<div lang="en">
<div class="choices capacities" role="group" aria-label="Read slot size in KiB">
<span>Slot size (KiB)</span>
<button type="button" data-kib="64">64</button>
<button type="button" data-kib="128">128</button>
<button type="button" data-kib="256">256</button>
<button type="button" data-kib="512">512</button>
</div>
<div class="plan" aria-live="polite" aria-atomic="true">
<div><span>File reads</span><strong id="file-calls"></strong><span>per step</span></div>
<div><span>Device requests</span><strong id="card-requests"></strong><span>minimum per step</span></div>
</div>
<div class="select-carry">
<div class="choices" role="group" aria-label="Weight row size">
<button type="button" data-stride="504">Up · 504 B</button>
<button type="button" data-stride="2736">Down · 2,736 B</button>
</div>
<div class="choices" role="group" aria-label="Read number">
<span>Read</span>
<button type="button" data-cut="1">1</button><button type="button" data-cut="2">2</button>
<button type="button" data-cut="3">3</button><button type="button" data-cut="4">4</button>
</div></div>
<div aria-live="polite" aria-atomic="true">
<div class="seam-label"><span id="rownum"></span><span id="offset"></span></div>
<div class="seam" aria-hidden="true"><div id="prefix"></div><div></div></div>
<div class="seam-legend"><span id="prefix-label"></span><span id="suffix-label"></span></div>
<p id="carry-text"></p>
</div></div></details></aside>"""


def intervals():
    with (ROOT/"results/20261226/planner/intervals.csv").open() as f:
        return [[int(r[k]) for k in ("min_output","max_output","width")]
                for r in csv.DictReader(f) if int(r["prompt"])==512]


def javascript():
    with (ROOT/"results/20261230-sector/buffer.csv").open() as f:
        slots={}
        for row in csv.DictReader(f):
            kib=int(row["slot_bytes"])//1024
            values=[int(row["calls"]),int(row["fixed_read_min_requests"])]
            assert slots.setdefault(kib,values)==values
    return ("const intervals="+json.dumps(intervals())+";\nconst slotCounts="+json.dumps(slots)+";\n"+
            (HERE/"reader.js").read_text())


def inline_svg(xml):
    """Shorten simple attributes in HTML only. Standalone SVGs remain XML."""
    def tag(match):
        # A slash adjacent to an unquoted value becomes part of that value.
        return re.sub(r'="([A-Za-z0-9_#.,:/()%-]+)"(/>)?',
                      lambda m: "="+m[1]+(" />" if m[2] else ""), match[0])
    return re.sub(r"<[a-zA-Z][^<>]*>", tag, xml)


def render(art):
    front,body=(HERE/"article.md").read_text().split("\n\n## ",1)
    title,*abstract=front.split("\n\n")
    title=title.removeprefix("# ")
    heading=escape(title).replace("Qwen2.5 推理优化","<span>Qwen2.5 推理优化</span>")
    lead=abstract[0].removeprefix("**摘要**").strip()
    intro=markdown.markdown("\n\n".join(abstract)).replace("Qwen2.5-0.5B","Qwen2.5&#8209;0.5B")
    body=markdown.markdown("## "+body,extensions=["tables","fenced_code"])
    nav="".join(f'<a href="#{key}"><b>{i:02d}</b>{short}</a>' for i,(key,short) in enumerate(NAV,1))
    headings=iter(NAV)
    def section(m):
        key,_=next(headings)
        number=[t[0] for t in NAV].index(key)+1
        before={"projection":PAGE_MODEL,"prefill":CARRY_MODEL,"decode":WIDGET}.get(key,"")
        return before+f'<h2 id="{key}" data-section="{number:02d}">{m[1]}</h2>'
    body=re.sub(r"<h2>(.+?)</h2>",section,body)
    assert next(headings,None) is None
    seen=[]
    def figure(m):
        alt,name,number,caption=m.groups()
        seen.append(name)
        key=name.removesuffix(".svg")
        assert len(seen)==int(number)
        return (f'<figure id="fig-{key}" aria-labelledby="cap-{key}">'
                f'<div class="figwrap" tabindex="0" lang="en" aria-label="{alt}">'+inline_svg(art[name])+"</div>"
                f'<figcaption id="cap-{key}" class="figline"><span class="fig-tools" lang="en">'
                '<button class="zoom-button" type="button" aria-pressed="false">Zoom</button>'
                f'<button class="vector" type="button" data-file="a7-{name}">SVG</button>'
                +source_archive(key)+f'</span><span class="caption"><b>图 {number}</b>'
                +caption+'</span></figcaption></figure>')
    body,n=re.subn(r'<p><img alt="([^"]+)" src="([^"]+)" /></p>\s*<p><em>图 (\d+)　(.+?)</em></p>',figure,body)
    assert seen==list(art),seen
    def tab(m):
        table,number,caption=m.groups()
        number_key=int(number) if number.isdecimal() else number
        tag,source=samples.NAMES.get(number_key,"table-"+number),None
        if tag in tabular():
            source=tag
        if "固定分区最优值" in table:
            tag="volume"
        if "内存策略" in table.partition("</thead>")[0]:
            tag=source="policies"
        if "内存上限 (MiB)" in table:
            tag=source="flexinfer"
        if "相对变化" in table:
            tag="endpoint"
        table=re.sub(r' style="text-align: (?:right|left);"','',table)
        table=table.replace(">\n<td","><td").replace(">\n<th","><th")
        if number=="2":
            figures={i+1:"fig-"+name[:-4] for i,name in enumerate(art)}
            def index_ref(match):
                kind,lo,hi=match.groups()
                def make(n):
                    anchor="table-"+n if kind=="表" else figures[int(n)]
                    return f'<a class="locator" href="#{anchor}">{n}</a>'
                return kind+" "+make(lo)+("–"+make(hi) if hi else "")
            table=re.sub(r"(图|表) (\d+[ab]?)(?:–(\d+[ab]?))?",index_ref,table)
        table=table.replace("<td>-</td>",'<td class="pending" aria-label="暂无完整测量">-</td>')
        data=f'<div class="tab-tools" lang="en">{source_archive(source)}</div>' if source else ""
        return (f'<div class="tabblock" id="table-{number}"><div class="scroll" tabindex="0"><table class="{tag}" '
                f'aria-describedby="tab-{number}">{table}</table></div>'+data+
                f'<p class="note" id="tab-{number}"><b>表 {number}</b>{caption}</p></div>')
    body,n=re.subn(r'<table>(.*?)</table>\s*<p><em>表 (\d+[ab]?)　(.*?)</em></p>',tab,body,flags=re.S)
    assert "<table>" not in body and n==body.count("<table ")
    body=re.sub(r' style="text-align: (?:right|left);"','',body)
    body=body.replace("<th>",'<th scope="col">')
    css=(HERE/"style.css").read_text()
    return f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="{escape(lead)}">
<meta name="color-scheme" content="light">
<title>{escape(title)} · Nexys A7</title>
<style>{css}</style>
</head><body>
<article id="top">
<header>
<div class="mast"><strong>系统工程报告</strong><span>Nexys A7-100T &nbsp; / &nbsp; RV32IMA &nbsp; / &nbsp; 75 MHz</span></div>
<h1>{heading}</h1><div class="lede" role="doc-abstract" aria-label="摘要">{intro}</div></header>
<div class="reading">
<nav aria-label="目录"><span>目录</span>{nav}</nav>
<main>{body}</main>
</div>
<footer><span>图形设计参考 <a href="https://chenyuheee.github.io/systems-figures/#/lessons">Systems Figures</a>
　·　图表数据随文附载</span><a href="#top">返回页首 ↑</a></footer>
</article>
<script>{javascript()}</script>
</body></html>
"""


def build(check):
    article=(HERE/"article.md").read_text()
    if samples.sync(article)!=article:
        raise ValueError("refresh experimental measurements with samples.py --sync")
    art=figures.build()
    for name,data in {**art, "index.html":render(art)}.items():
        path=HERE/name
        if check:
            if path.read_text()!=data:
                raise ValueError("rebuild "+name)
        else:
            path.write_text(data)
    print("Vector figures and the offline article verified." if check else "Wrote index.html and SVG figures.")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    build(cli.parse_args().check)
