"""SVG primitives for the figures. Coordinates in points of a 1000-unit text column.
Keep labels editable, group related paths and give each figure its own marker IDs.
"""
from html import escape
from pathlib import Path
import csv
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"


def rows(path):
    with (RES / path).open() as f:
        return list(csv.DictReader(f))


INK = "#16212d"
SECOND = "#455467"
LINE = "#26374a"
PALE = "#c5ccd3"
GRID = "#dbe1e6"
PAPER = "#ffffff"
GRAY = "#f1f3f5"
ICE = "#e2edff"
BLUE = "#235598"
SKY = "#b9d4fa"
MINT = "#dff1e3"
GREEN = "#096d58"
LEAF = "#a6d9bf"
SAND = "#fff0cd"
GOLD = "#f7ce79"
RUST = "#ac4519"
PEACH = "#ffe1ce"
FONT = "Helvetica Neue,Arial,Liberation Sans,sans-serif"


def num(x):
    return f"{x:.3f}".rstrip("0").rstrip(".")


class Fig:
    def __init__(self, key, width, height, title, desc):
        self.key = key
        self.w, self.h = width, height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
                      f'role="img" aria-labelledby="{key}-title {key}-desc" font-family="{FONT}">',
                      f'<title id="{key}-title">{escape(title)}</title>',
                      f'<desc id="{key}-desc">{escape(desc)}</desc>']
        self.ids = set()
        self.defs = {}
        self.box(0, 0, width, height, PAPER, "none")

    def begin(self, name):
        assert name not in self.ids and re.fullmatch("[a-z0-9-]+", name)
        self.ids.add(name)
        self.parts.append(f'<g id="{self.key}-{name}">')

    def end(self):
        self.parts.append("</g>")

    def box(self, x, y, w, h, fill=PAPER, edge=LINE, sw=1.6, dash=None, rx=0):
        assert w>0 and h>0
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" '
                          f'fill="{fill}" stroke="{edge}" stroke-width="{num(sw)}"{d} rx="{rx}"/>')

    def text(self, x, y, label, size=19, weight=400, color=INK, at="middle", italic=False, angle=0):
        extra = ' font-style="italic"' if italic else ""
        if angle:
            extra += f' transform="rotate({angle} {num(x)} {num(y)})"'
        self.parts.append(f'<text x="{num(x)}" y="{num(y)}" text-anchor="{at}" font-size="{size}" '
                          f'font-weight="{weight}" fill="{color}"{extra}>{escape(str(label))}</text>')

    def circle(self, x, y, r, fill=INK, edge="none", sw=1.5):
        self.parts.append(f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}" fill="{fill}" '
                          f'stroke="{edge}" stroke-width="{num(sw)}"/>')

    def badge(self, x, y, n, color=INK, r=13):
        self.circle(x,y,r,color)
        self.text(x,y+r*.47,n,r*1.32,700,PAPER)

    def path(self, d, color=LINE, sw=1.6, fill="none", dash=None, end=False, start=False):
        opts = f' stroke-dasharray="{dash}"' if dash else ""
        if end or start:
            a = f"{self.key}-tip-{color[1:]}"
            self.defs[a] = (f'<marker id="{a}" markerWidth="10" markerHeight="10" refX="9" refY="5" '
                            'orient="auto-start-reverse" markerUnits="userSpaceOnUse">'
                            f'<path d="M0,0 L10,5 0,10Z" fill="{color}"/></marker>')
            if end:
                opts += f' marker-end="url(#{a})"'
            if start:
                opts += f' marker-start="url(#{a})"'
        self.parts.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{num(sw)}"'
                          f' stroke-linejoin="round"{opts}/>')

    def line(self, x, y, u, v, color=LINE, sw=1.6, dash=None):
        self.path(f"M{num(x)} {num(y)} L{num(u)} {num(v)}", color, sw, dash=dash)

    def arrow(self, x, y, u, v, color=INK, sw=2.1, dash=None, both=False):
        self.path(f"M{num(x)} {num(y)} L{num(u)} {num(v)}", color, sw, dash=dash, end=True, start=both)

    def block(self,x,y,w,h,lines,fill=PAPER,edge=LINE,size=19,bold=False,sw=1.6):
        self.box(x,y,w,h,fill,edge,sw)
        lines = [lines] if isinstance(lines, str) else lines
        for i, s in enumerate(lines):
            self.text(x+w/2, y+h/2+size*.34+(i-(len(lines)-1)/2)*size*1.27,
                      s,size,650 if bold and i==0 else 400)

    def hatch(self, bg, fg=PAPER, kind="stripe", pitch=10):
        label = f"{self.key}-p-{kind}-{bg[1:]}-{fg[1:]}-{pitch}"
        a = pitch
        glyph = (f'<circle cx="{a/2}" cy="{a/2}" r="1.7" fill="{fg}"/>' if kind=="dots" else
                 f'<path d="M0,{a} L{a},0 M-1,1 L1,-1 M{a-1},{a+1} L{a+1},{a-1}" stroke="{fg}" stroke-width="2"/>')
        self.defs[label] = (f'<pattern id="{label}" width="{a}" height="{a}" patternUnits="userSpaceOnUse">'
                            f'<rect width="{a}" height="{a}" fill="{bg}"/>{glyph}</pattern>')
        return f"url(#{label})"

    def brace(self,x,u,y,label,color=SECOND,below=True,size=18):
        a = 1 if below else -1
        mid=(x+u)/2
        self.path(f"M{x} {y} v{a*6} H{mid-5} l5 {a*5} 5 {-a*5} H{u} v{-a*6}", color,1.5)
        self.text(mid,y+(size+15 if below else -17),label,size,500,color)

    def svg(self):
        assert self.parts.count("</g>")==len(self.ids)
        return "\n".join(self.parts[:3]+["<defs>",*self.defs.values(),"</defs>"]+self.parts[3:]+["</svg>",""])
