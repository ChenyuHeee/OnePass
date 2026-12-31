#!/usr/bin/env python3
"""Check the interactive reports and typeset one edition offline.

Requires Playwright with Chrome or Chromium, Poppler and a local sans serif
font. The English report also needs latexmk, pdfLaTeX and the acmart class.
"""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED
import re
import subprocess

from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
# In viewBox units, use the text's ink width and allow 1 px at the line box ends.
CHECK="""() => {
    const collisions=[], small=[];
    for (const svg of document.querySelectorAll('figure svg')) {
        const name=svg.closest('figure').id;
        const frame=svg.getBoundingClientRect();
        const labels=[...svg.querySelectorAll('text')];
        const ratio=frame.width/svg.viewBox.baseVal.width;
        const boxes=labels.map(n=>n.getBoundingClientRect());
        for (let i=0;i<boxes.length;++i) {
            const box=boxes[i];
            const word=labels[i].textContent;
            if (box.left<frame.left-.2 || box.right>frame.right+.2 ||
                box.top<frame.top-.2 || box.bottom>frame.bottom+.2)
                collisions.push([name,word,'outside',box.left-frame.left,frame.right-box.right,box.top-frame.top,frame.bottom-box.bottom]);
            const minSize=document.documentElement.lang==='en'?9:7.75;
            if (parseFloat(getComputedStyle(labels[i]).fontSize)*174/25.4*72/1000<minSize)
                small.push([name,word]);
            for (let j=0;j<i;++j) {
                const b=boxes[j];
                const dx=Math.min(box.right,b.right)-Math.max(box.left,b.left);
                const dy=Math.min(box.bottom,b.bottom)-Math.max(box.top,b.top);
                if (dx>1*ratio && dy>3*ratio)
                    collisions.push([name,word,labels[j].textContent,+dx.toFixed(2),+dy.toFixed(2)]);
            }
        }
    }
    return {collisions,small};
}"""


def proof(page):
    page.evaluate("document.fonts.ready")
    stats=page.evaluate(CHECK)
    if stats["collisions"] or stats["small"]:
        raise ValueError(stats)
    if not page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"):
        raise ValueError("Horizontal document overflow")


def verify_ui(page,dest,download):
    proof(page)
    for summary in page.locator("details summary").all():
        summary.click()
    for n in [16,17,239,240,513,1,17]:
        page.locator(f'[data-g="{n}"]').click()
        assert page.locator("#selected").inner_text()==str(n)
        assert page.locator("#static").inner_text()==("512" if n<17 else "256 + 256" if n<240 else "34 + 239 + 239")
    assert "143.058" in page.locator("#delta").inner_text()
    for n in (3,4,5):
        page.locator(f'[data-pages="{n}"]').click()
        assert page.locator("#refill-count").inner_text()==("160 / 160" if n==5 else "0 / 160")
        for i in range(5):
            page.locator(f'[data-visit="{i}"]').click()
            assert ("miss." in page.locator("#refill-why").inner_text())==(n==5)
    page.locator("#refill-next").click()
    assert page.locator('[data-visit="0"]').get_attribute("aria-pressed")=="true"
    for size,calls in ((64,"3,257"),(128,"1,641"),(256,"845"),(512,"435")):
        page.locator(f'[data-kib="{size}"]').click()
        assert page.locator("#file-calls").inner_text()==calls
        assert page.locator("#card-requests").inner_text()=="3,258"
        for stride in (504,2736):
            page.locator(f'[data-stride="{stride}"]').click()
            for i in range(1,5):
                page.locator(f'[data-cut="{i}"]').click()
                n=i*size*1024%stride
                assert page.locator("#prefix-label").inner_text()==f"Carry {n:,} B"
                assert page.locator("#suffix-label").inner_text()==f"Read {stride-n:,} B"
    assert page.locator("button").evaluate_all("bs=>bs.every(e=>e.scrollWidth<=e.clientWidth+1)")
    for btn in page.locator(".zoom-button").all():
        btn.click()
        assert page.locator(".figwrap.zoom").evaluate("e=>e.scrollWidth>e.clientWidth")
        btn.click()
    if download:
        with page.expect_download() as item:
            page.locator("#fig-system .vector").click()
        result=item.value
        assert result.suggested_filename=="a7-system.svg"
        ET.parse(result.path())
        with page.expect_download() as item:
            page.locator("#fig-board a[download]").click()
        with ZipFile(item.value.path()) as archive:
            assert archive.testzip() is None and any("pair-b6" in n for n in archive.namelist())
    proof(page)
    for summary in page.locator("details summary").all():
        summary.click()


def report(page,dest):
    page.emulate_media(media="print")
    page.pdf(path=dest/"a7-report.pdf",format="A4",prefer_css_page_size=True,
        display_header_footer=True,print_background=True,outline=True,tagged=True,
        header_template="<div></div>",
        footer_template="""<div style="margin:0 16mm;width:100%;display:flex;justify-content:space-between;
            font:9px Arial;color:#465868;border-top:1px solid #c5d0d3;padding-top:5px">
            <span>NEXYS A7 · RV32 INFERENCE</span><span><span class="pageNumber"></span>
            / <span class="totalPages"></span></span></div>""")
    page.emulate_media(media="screen")


def vectors(page,dest, *, en=False):
    # Export at 174 mm. The acmart figure* environment scales to the full text width.
    raw=page.locator("figure").evaluate_all(
        """elements=>elements.map(e=>[e.id.slice(4),e.querySelector("svg").getAttribute("viewBox")])""")
    assets=HERE/"en" if en else HERE
    bundle="a7-figures.en.zip" if en else "a7-figures.zip"
    with ZipFile(dest/bundle,"w",ZIP_DEFLATED) as out, TemporaryDirectory() as tmp:
        for i,(key,vb) in enumerate(raw,1):
            _,_,w,h=map(float,vb.split())
            name=f"fig-{i:02d}-{key}"
            art=(assets/(key+".svg")).read_text()
            out.writestr(name+".svg",art)
            title=escape(ET.fromstring(art).findtext("{*}title") or key)
            page.set_content(f"""<!DOCTYPE html><title>OnePass · Figure {i} · {title}</title><style>
              @page {{margin:0;size:174mm {174*h/w:.6f}mm}}
              body {{margin:0}} svg {{width:174mm;display:block}}
              </style>{art}""")
            pdf=Path(tmp)/(name+".pdf")
            page.pdf(path=pdf,prefer_css_page_size=True,print_background=True)
            meta=subprocess.check_output(["pdfinfo",pdf],text=True)
            assert re.search(r"^Pages:\s+1$",meta,re.M),name
            out.write(pdf,pdf.name)
    return dest/bundle


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=ROOT/"out/output/pdf",type=Path)
    parser.add_argument("--channel",default="chrome",choices=["chrome","chromium"])
    parser.add_argument("--lang",default="zh",choices=["zh","en"],help="which edition to print and test")
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--figures",action="store_true")
    args=parser.parse_args()
    dest=args.output
    dest.mkdir(exist_ok=True,parents=True)
    en=args.lang=="en"
    src=(HERE/("index.en.html" if en else "index.html")).read_text()
    with sync_playwright() as tool:
        browser=tool.chromium.launch(channel=args.channel,headless=True,chromium_sandbox=True,
            args=["--disable-background-networking","--disable-component-update","--disable-sync"])
        ctx=browser.new_context(offline=True)
        errors=[]
        for width in ([320,390,768,1210] if args.test else [390,1210]):
            page=ctx.new_page()
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.set_viewport_size({"width":width,"height":900})
            page.set_content(src)
            if args.test:
                verify_ui(page,dest,width==1210)
            else:
                proof(page)
            print("Checked labels and viewport width",width,flush=True)
        if not en:
            report(page,dest)
        if args.figures or en:
            bundle=vectors(page,dest,en=en)
        assert not errors,errors
        browser.close()
    if en:
        from acm.prepare import typeset
        typeset(dest,bundle)


if __name__=="__main__":
    main()
