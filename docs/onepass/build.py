#!/usr/bin/env python3
"""Render the A7 technical report. python -m pip install markdown==3.6 for rebuilds only."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import json
import re

import markdown
import english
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
<details><summary>{title}</summary>
<p>{description}</p>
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
<details><summary>{title}</summary>
<p>{description}</p>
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
<details><summary>{title}</summary>
<p>{description}</p>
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


MODELS = {
    "decode": (WIDGET, "计算模型　512 个输入词元的批次划分与读取量",
               "固定分区按已知的输出长度选择批宽，阶段复用仅依赖输入长度。下列数值为按容量计算的逻辑矩阵读取量。",
               "Batching and logical reads for a 512-token prompt",
               "The static partition uses the known output length to choose a batch width. Workspace reuse needs only the prompt length. Both read volumes follow from the memory budget."),
    "projection": (PAGE_MODEL, "计算模型　四项 DTLB 的循环替换",
                   "以下按填入次序替换，命中时队列不变。虚拟页号仅用于推演，结果未使用硬件事件计数。",
                   "Replacement in a four-entry DTLB",
                   "This model replaces entries in refill order. A hit leaves the queue unchanged. Page numbers are illustrative. Refill counts come from the model, without hardware event counters."),
    "prefill": (CARRY_MODEL, "计算模型　读槽容量与跨界矩阵行",
                "文件读取次数与设备请求数覆盖一步解码的所有矩阵。下图以扇区对齐的矩阵起点为例，展示前四个读槽边界两侧的行片段长度。",
                "Read slot size and split rows",
                "Counts cover every matrix in one decode step. For a sector-aligned matrix, select one of the first four slot boundaries to see the length of each row fragment."),
}


def intervals():
    with (ROOT/"results/20261226/planner/intervals.csv").open() as f:
        return [[int(r[k]) for k in ("min_output","max_output","width")]
                for r in csv.DictReader(f) if int(r["prompt"])==512]


def javascript(en=False):
    with (ROOT/"results/20261230-sector/buffer.csv").open() as f:
        slots={}
        for row in csv.DictReader(f):
            kib=int(row["slot_bytes"])//1024
            values=[int(row["calls"]),int(row["fixed_read_min_requests"])]
            assert slots.setdefault(kib,values)==values
    reader=(HERE/"reader.js").read_text()
    messages=(HERE/("workspace.en.js" if en else "workspace.zh.js")).read_text().rstrip()
    return ("const intervals="+json.dumps(intervals())+";\nconst slotCounts="+json.dumps(slots)+";\n"+
            reader.replace("    /* workspace messages */",messages))


def inline_svg(xml, *, compact=False):
    """Shorten simple attributes in HTML only. Standalone SVGs remain XML."""
    if compact:
        # Use inherited text attributes to leave room for English prose without
        # dropping any data downloads. Every label has all three attributes.
        defaults=[]
        for key in ("text-anchor", "font-weight", "font-size"):
            attrs=re.findall(fr' {key}="[^"]+"',xml)
            assert len(attrs)==xml.count("<text ")
            attr=Counter(attrs).most_common(1)[0][0]
            defaults.append(attr)
            xml=xml.replace(attr,"")
        xml=xml.replace("<svg ", "<svg"+"".join(defaults)+" ", 1)
    def tag(match):
        # A slash adjacent to an unquoted value becomes part of that value.
        return re.sub(r'="([A-Za-z0-9_#.,:/()%-]+)"(/>)?',
                      lambda m: "="+m[1]+(" />" if m[2] else ""), match[0])
    return re.sub(r"<[a-zA-Z][^<>]*>", tag, xml)


def render(art, *, en=False):
    front,body=(HERE/("article.en.md" if en else "article.md")).read_text().split("\n\n## ",1)
    lang="en" if en else "zh-CN"
    abstract_label="Abstract" if en else "摘要"
    contents="Contents" if en else "目录"
    figure_label,table_label,sep=("Figure","Table",r"\. ") if en else ("图","表","　")
    pending="No complete measurement" if en else "暂无完整测量"
    labels=english.NAV if en else [short for _,short in NAV]
    sections=list(zip((key for key,_ in NAV),labels,strict=True))
    title,*abstract=front.split("\n\n")
    title=title.removeprefix("# ")
    heading=escape(title).replace("Qwen2.5 推理优化","<span>Qwen2.5 推理优化</span>")
    if en:
        heading=heading.replace("128 MiB","128&#160;MiB")
    lead=abstract[0].removeprefix(f"**{abstract_label}**").strip()
    intro=markdown.markdown("\n\n".join(abstract)).replace("Qwen2.5-0.5B","Qwen2.5&#8209;0.5B")
    body=markdown.markdown("## "+body,extensions=["tables","fenced_code"])
    nav="".join(f'<a href="#{key}"><b>{i:02d}</b>{escape(short)}</a>' for i,(key,short) in enumerate(sections,1))
    headings=iter(enumerate(sections,1))
    def section(m):
        number,(key,_)=next(headings)
        before=""
        if key in MODELS:
            template,zh_title,zh_desc,en_title,en_desc=MODELS[key]
            before=template.format(title=en_title if en else zh_title,description=en_desc if en else zh_desc)
        return before+f'<h2 id="{key}" data-section="{number:02d}">{m[1]}</h2>'
    body=re.sub(r"<h2>(.+?)</h2>",section,body)
    assert next(headings,None) is None
    seen=[]
    def figure(m):
        alt,name,number,caption=m.groups()
        if en:
            assert name.startswith("en/")
            name=name.removeprefix("en/")
        seen.append(name)
        key=name.removesuffix(".svg")
        assert len(seen)==int(number)
        return (f'<figure id="fig-{key}" aria-labelledby="cap-{key}">'
                f'<div class="figwrap" tabindex="0" lang="en" aria-label="{alt}">'+inline_svg(art[name],compact=en)+"</div>"
                f'<figcaption id="cap-{key}" class="figline"><span class="fig-tools" lang="en">'
                '<button class="zoom-button" type="button" aria-pressed="false">Zoom</button>'
                f'<button class="vector" type="button" data-file="a7-{name}">SVG</button>'
                +source_archive(key)+f'</span><span class="caption"><b>{figure_label} {number}</b>'
                +caption+'</span></figcaption></figure>')
    body,n=re.subn(rf'<p><img alt="([^"]+)" src="([^"]+)" /></p>\s*<p><em>{figure_label} (\d+){sep}(.+?)</em></p>',figure,body)
    assert seen==list(art),seen
    def tab(m):
        table,number,caption=m.groups()
        number_key=int(number) if number.isdecimal() else number
        tags={7:"volume",10:"policies",12:"flexinfer",13:"endpoint",**samples.NAMES}
        tag=tags.get(number_key,"table-"+number)
        source=tag if tag in tabular() or tag in ("policies","flexinfer") else None
        table=re.sub(r' style="text-align: (?:right|left);"','',table)
        table=table.replace(">\n<td","><td").replace(">\n<th","><th")
        if number=="2":
            figures={i+1:"fig-"+name[:-4] for i,name in enumerate(art)}
            def index_ref(match):
                kind,lo,hi=match.groups()
                def make(n):
                    anchor="table-"+n if kind.startswith(table_label) else figures[int(n)]
                    return f'<a class="locator" href="#{anchor}">{n}</a>'
                return kind+" "+make(lo)+("–"+make(hi) if hi else "")
            kind_pattern=r"(Figures?|Tables?)" if en else r"(图|表)"
            table=re.sub(kind_pattern+r" (\d+[ab]?)(?:–(\d+[ab]?))?",index_ref,table)
        table=table.replace("<td>-</td>",f'<td class="pending" aria-label="{pending}">-</td>')
        data=f'<div class="tab-tools" lang="en">{source_archive(source)}</div>' if source else ""
        return (f'<div class="tabblock" id="table-{number}"><div class="scroll" tabindex="0"><table class="{tag}" '
                f'aria-describedby="tab-{number}">{table}</table></div>'+data+
                f'<p class="note" id="tab-{number}"><b>{table_label} {number}</b>{caption}</p></div>')
    body,n=re.subn(rf'<table>(.*?)</table>\s*<p><em>{table_label} (\d+[ab]?){sep}(.*?)</em></p>',tab,body,flags=re.S)
    assert "<table>" not in body and n==body.count("<table ")
    body=re.sub(r' style="text-align: (?:right|left);"','',body)
    body=body.replace("<th>",'<th scope="col">')
    css=(HERE/"style.css").read_text()
    if en:
        css+=(HERE/"style.en.css").read_text()
    return f"""<!doctype html>
<html lang="{lang}"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="{escape(lead)}">
<meta name="color-scheme" content="light">
<title>{escape(title)} · Nexys A7</title>
<style>{css}</style>
</head><body>
<article id="top">
<header>
<div class="mast"><strong>{"OnePass · Technical Report" if en else "系统工程报告"}</strong><span>Nexys A7-100T &nbsp; / &nbsp; RV32IMA &nbsp; / &nbsp; 75 MHz</span></div>
<h1>{heading}</h1><div class="lede" role="doc-abstract" aria-label="{abstract_label}">{intro}</div></header>
<div class="reading">
<nav aria-label="{contents}"><span>{contents}</span>{nav}</nav>
<main>{body}</main>
</div>
<footer><span>{"Figure design inspired by" if en else "图形设计参考"} <a href="https://chenyuheee.github.io/systems-figures/#/lessons">Systems Figures</a>
{" · Data included with figures and tables" if en else "　·　图表数据随文附载"}</span><a href="#top">{"Back to top ↑" if en else "返回页首 ↑"}</a></footer>
</article>
<script>{javascript(en)}</script>
</body></html>
"""


def build(check):
    art=figures.build()
    large=figures.build(large=True)
    outputs=dict(art)
    outputs.update({"en/"+key:xml for key,xml in large.items()})
    for suffix in ("", ".en"):
        en=bool(suffix)
        article=(HERE/f"article{suffix}.md").read_text()
        if samples.sync(article,en=en)!=article:
            raise ValueError("refresh experimental measurements with samples.py --sync")
        outputs[f"index{suffix}.html"]=render(large if en else art,en=en)
    for name,data in outputs.items():
        path=HERE/name
        if check:
            if path.read_text()!=data:
                raise ValueError("rebuild "+name)
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(data)
    print("Verified figures and both offline editions." if check else "Wrote both HTML editions and SVG figures.")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    build(cli.parse_args().check)
