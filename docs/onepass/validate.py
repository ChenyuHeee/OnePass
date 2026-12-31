#!/usr/bin/env python3
"""Check the measurements, data downloads, and calculators in both editions."""
from collections import Counter
from html.parser import HTMLParser
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from xml.etree import ElementTree
from base64 import b64decode
from io import BytesIO
from zipfile import ZipFile
import csv
import re
from downloads import inputs
import json
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"onepass"))
import bounds
import english
import figures
from replay import account, check


class Outline(HTMLParser):
    def __init__(self):
        super().__init__()
        self.bundles={}
        self.ids=set()
        self.targets=[]
        self.references=[]
        self.tables={}
        self.in_table=False
        self.taking=False

    def handle_starttag(self,tag,attrs):
        attr=dict(attrs)
        check("src" not in attr and tag not in ("iframe","link"),"external runtime asset")
        if "id" in attr:
            check(attr["id"] not in self.ids,"duplicate ID")
            self.ids.add(attr["id"])
        if tag=="a" and attr.get("href","").startswith("#"):
            dest=self.references if attr.get("class")=="locator" else self.targets
            dest.append(attr["href"][1:])
        if tag=="a" and "download" in attr:
            name=attr["download"].removeprefix("a7-").removesuffix("-data.zip")
            check(name not in self.bundles and attr["href"].startswith("data:application/zip;base64,"),"data link")
            self.bundles[name]=b64decode(attr["href"].split(",",1)[1],validate=True)
        if tag=="table":
            self.in_table=attr["class"]
            check(self.in_table not in self.tables,"duplicate data table")
            self.tables[self.in_table]=[]
        if self.in_table and tag=="tr":
            self.tables[self.in_table].append([])
        if self.in_table and tag=="td":
            self.taking=True

    def handle_endtag(self,tag):
        if tag=="td": self.taking=False
        if tag=="table": self.in_table=False

    def handle_data(self,data):
        if self.taking: self.tables[self.in_table][-1].append(data)


def fixed(value, places=2):
    rounded = D(value).quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{rounded:,.{places}f}"


def verify_coverage(tables):
    """Derive the expected empty cells from the SD receipts, independently of CSVs."""
    from evidence import captured
    mapped=captured("final","initial")
    endpoints=sum((captured("twin","combined"),captured("final","single")))
    check(endpoints<=int(mapped),"wrong baseline or competing endpoints")
    b,e=captured("handoff","cut"),captured("lanes","longer")
    check(not e or b,"length comparison before its baseline")
    def entries(values, ready):
        check(all((v!="-")==bool(ready) for v in values),"pending cell disagrees with receipt")
    for row,ready in zip(tables["long-story"],(b,e),strict=True):
        entries(row[1:],ready)
    for row in tables["matched-b0"]:
        entries(row[1:2],mapped)
        entries(row[2:],endpoints)
    # The two-way reader decision chose direct I/O. Zero failures still need a denominator.
    entries(tables["slot-locations"][-1][2:],endpoints)


def verify_tables(tables, *, en=False):
    """Compare the numbers visible in HTML to exact values before rounding."""
    from evidence import endpoints, traces
    from vector import rows
    sep=", " if en else "、"
    check(tables["table-1"] == [
        ["Q"+sep+"O", "896 × 896", "2", "903,168"],
        ["K"+sep+"V", "128 × 896", "2", "129,024"],
        ["Gate"+sep+"Up", "4,864 × 896", "2", "4,902,912"],
        ["Down", "896 × 4,864", "1", "2,451,456"]], "matrix shapes")
    expected = []
    for s in rows("20261226/medians.csv"):
        if re.fullmatch("B[0-6]",s["tag"]):
            check(s["n"]=="3","policy replicates")
            expected.append([s["tag"]]+[fixed(s[k]) for k in
                            ("first_s","decode_s","total_s","peak_rss_mib","mmc_mib")])
    check(expected == [[r[0].split()[0],*r[1:]] for r in tables["policies"]], "policy medians")
    data=rows("20261226/flexinfer/medians.csv")
    expected=[]
    for suite in ("smol360-low","smol360-high","smol-low","smol-high","qwen-652"):
        tests=[r for r in data if r["suite"]==suite]
        cap,={s["cap_mib"] for s in tests}
        check(all(s["n"]=="6" for s in tests) and len(tests)==3, "external replicates")
        med={s["mode"]:fixed(s["decode_ms"]) for s in tests}
        expected.append([cap,med["mmap"],med["sync"],med["prefetch"]])
    check(expected==[r[1:] for r in tables["flexinfer"]], "external medians")
    import samples
    check(len(tables)==21 and len(tables["table-2"])==12,"experimental coverage")
    verify_coverage(tables)
    for number,md in samples.all_tables().items():
        if en:
            md=english.table(md)
        values=[[x.strip() for x in line.split("|")[1:-1]] for line in md.splitlines()[2:]]
        check(tables[samples.NAMES[number]]==values, "incorrect or pending cells "+str(number))
    a,b,_,_=endpoints()
    metrics=("first_s","total_s","decode_s","matrix_bytes","mmc_mib","peak_rss_mib")
    for item,key in zip(tables["endpoint"],metrics,strict=True):
        u,v=D(a[key]),D(b[key])
        step=100*(v-u)/u
        sign="+" if step>0 else "−" if step<0 else ""
        decimals=2 if key=="peak_rss_mib" else 3
        scale=(1<<20) if key=="matrix_bytes" else 1
        check(item[1:]==[fixed(u/scale,decimals),fixed(v/scale,decimals),
                        sign+fixed(abs(step))+"%"], "comparison "+key)


def verify_edition(*, en):
    assets=figures.build(large=en)
    folder=HERE/"en" if en else HERE
    for name in assets:
        ElementTree.parse(folder/name)
    filename="index.en.html" if en else "index.html"
    content=(HERE/filename).read_text()
    if en:
        check(not re.search(r"[\u3400-\u9fff]",content),"untranslated text")
    check(len(content.encode("utf-8"))<=512*1024, "offline HTML exceeds 512 KiB")
    outline=Outline()
    outline.feed(content)
    abstract=re.search(r'<div class="lede"[^>]*>(.*?)</div>',content,re.S)
    label="Abstract" if en else "摘要"
    check(abstract and abstract[1].count("<p>")==3 and f"<strong>{label}</strong>" in abstract[1],
          "three-paragraph abstract")
    check(content.count('data-section="')==12, "report section count")
    check(len(outline.targets)==content.count('data-section="')+1 and
          len(set(outline.targets))==len(outline.targets) and all(k in outline.ids for k in outline.targets),"sections")
    check(outline.references and all(k in outline.ids for k in outline.references),"index links")
    check({"table-2a","table-6a","table-6b","table-8a","table-9a","table-10a","table-12a"}.issubset(outline.references), "supporting tables")
    check(content.count('class="pending"')==sum(row.count("-") for block in outline.tables.values()
          for row in block),"missing data markers")
    check({"comparison","page-model","carry"}.issubset(outline.ids),"interactive controls")
    check(content.count("<figure ")==len(assets)==15,"missing figure")
    sets=inputs()
    check(sets.keys()==outline.bundles.keys(),"data completeness")
    for key,blob in outline.bundles.items():
        with ZipFile(BytesIO(blob)) as z:
            check(z.namelist()==["results/"+rel for rel in sets[key]],"wrong sources "+key)
            for item in z.namelist():
                check(z.read(item)==(ROOT/item).read_bytes(),"raw bytes "+item)
    check(not re.search(r"[我？；]",content.split("<script>")[0]),"unfinished draft")
    check(re.search(r'<h2 id="architecture"[^>]*>[^<]+</h2>\s*<figure id="fig-system"',content),"system figure placement")
    with (bounds.DATA/"examples.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if "Linux" in r["source"]]
    want=[[f"{int(r['prompt']):,} / {r['outputs']}"]+[f"{int(r[k])/2**20:,.3f}" for k in
           ("b6_first","static_reads","onepass","lower_bound")] for r in rows]
    tables={k:v[1:] for k,v in outline.tables.items()}
    check(want==tables["volume"],"published bytes")
    verify_tables(tables,en=en)
    js=content.split("<script>",1)[1].split("</script>",1)[0]
    js+="\nfor(let g=1;g<=513;g++){console.log(JSON.stringify(explainLength(g)));}"
    cases=subprocess.check_output(["node","-"],input=js,text=True).splitlines()
    check(len(cases)==513,"missing calculator positions")
    for g,line in enumerate(cases,1):
        r=json.loads(line)
        k=512 if g<=16 else 256 if g<=239 else 239
        expected,_=account(512,g)
        check(r["g"]==g and r["width"]==k and r["old"]==bounds.contract(512,k,g)
              and sum(r["parts"])==512 and len(r["parts"])==(511//k+1) and
              r["next"]==expected["planned"] and r["lower"]==bounds.bound(512,g),"calculator")
    demo=content.split("<script>",1)[1].split("</script>",1)[0]
    demo+="""
for (let n of [3,4,5]) for (let i=0;i<5;++i) console.log(JSON.stringify(explainPages(n,i)));
for (let k of [64,128,256,512]) for (let w of [504,2736]) {
  for (let i=1;i<=4;++i) console.log(JSON.stringify(explainCarry(w,i,k)));
}
"""
    states=[json.loads(s) for s in subprocess.check_output(["node","-"],input=demo,text=True).splitlines()]
    check(len(states)==47,"examples")
    for j,item in enumerate(states[:15]):
        pages=3+j//5
        step=j%5
        addresses=[min(i,pages-1) for i in range(5)]
        check(item["visits"]==addresses and item["page"]==addresses[step] and item["hit"]==(pages<=4)
            and item["refills"]==(160 if pages==5 else 0),"four-entry cache")
        if pages==5:
            check(item["replaced"]==addresses[(step+1)%5] and item["after"]==item["before"][1:]+[step],
                  "wrong refill")
    for j,item in enumerate(states[15:]):
        stride=504 if j%8<4 else 2736
        off=(1+j%4)*65536*(2**(j//8))
        check(item["calls"]==[3257,1641,845,435][j//8] and item["requests"]==3258,"slot counts")
        check(item["row"]*stride+item["head"]==item["offset"]==off and
              item["head"]+item["tail"]==stride and 0<item["head"]<stride,"read boundary")
    print(filename+": verified measurements, 513 lengths, 15 page visits and 32 row boundaries.")
    return outline


def main():
    zh=verify_edition(en=False)
    en=verify_edition(en=True)
    check(zh.ids==en.ids and zh.targets==en.targets and zh.references==en.references,
          "edition links differ")
    check(zh.bundles==en.bundles, "editions embed different evidence")
    check(zh.tables.keys()==en.tables.keys(), "table IDs differ")
    for key, rows in zh.tables.items():
        for left,right in zip(rows,en.tables[key],strict=True):
            for a,b in zip(left,right,strict=True):
                if re.fullmatch(r"[\d−,.%+ /×-]+",a):
                    check(a==b,"numeric cell mismatch in "+key)
    def percentages(name):
        return Counter(re.findall(r"\d+(?:\.\d+)?%",(HERE/name).read_text()))
    check(percentages("article.md")==percentages("article.en.md"),"reported percentages differ")
    print("Both editions agree on numeric cells, percentages, links and data archives.")


if __name__=="__main__":
    main()
