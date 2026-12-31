"""Build a self-contained acmart source tree from the verified English edition.

The numbered Markdown captions are the publication IDs, including supplementary
tables such as 6a and 6b. They must match the HTML and the archived measurements.
"""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile
import re
import subprocess

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
REPO = "https://github.com/ChenyuHeee/OnePass"
MANUSCRIPT = DOCS / "article.en.md"

ESCAPE = str.maketrans({
    "&": r"\&", "_": r"\_", "#": r"\#", "%": r"\%", "’": "'",
    "×": r"\(\times\)", "−": r"\(-\)", "–": "--", "·": r"\(\cdot\)",
    "₁": r"\textsubscript{1}", "₂": r"\textsubscript{2}",
    **{c: rf"\markstep{{{n}}}" for n, c in enumerate("①②③④", 1)},
})

# Keep multi-token mathematical expressions separate from literal program names.
MATH = {
    "4 × 14 × 140 + 14 × 36 = 8,344 B": r"4\times14\times140+14\times36=8{,}344\,\mathrm{B}",
    "24 / 96": "24/96",
    "j = 0, 1, 2, 3": "j=0,1,2,3",
    "3 × 140 + 128 = 548 B": r"3\times140+128=548\,\mathrm{B}",
    "2,736 + 32 = 2,768 B": r"2{,}736+32=2{,}768\,\mathrm{B}",
    "2 × 2 × 64 × 4 = 1,024 B": r"2\times2\times64\times4=1{,}024\,\mathrm{B}",
    "504q ≡ offset (mod 2,048)": r"504q\equiv\mathit{offset}\pmod{2{,}048}",
    "M = 277,853,184 B": r"M=277{,}853{,}184\,\mathrm{B}",
    "M − 64 MiB + 24,576n": r"M-64\,\mathrm{MiB}+24{,}576n",
    "P + G − 1 ≤ 1,024": r"P+G-1\leq1{,}024",
    "60 / 16": "60/16",
    "P(P + 1)/2": "P(P+1)/2",
    "241 × (241 − 64) / 2 = 21,328.5": r"241\times(241-64)/2=21{,}328.5",
    "17 × 201,277,440 + 2 × 76,575,744 = 3,574,867,968 B":
        r"17\times201{,}277{,}440+2\times76{,}575{,}744=3{,}574{,}867{,}968\,\mathrm{B}",
}

DISPLAYS = {
    "24 × (11,776 × 14 + 896 × 76) × (64 / 4) = 89,456,640\n89,456,640 / 65,536 = 1,365":
        r"""\[
\begin{aligned}
N &= 24 (11{,}776\times14 + 896\times76)\times (64/4)\\
  &= 89{,}456{,}640,\\
N/65{,}536 &= 1{,}365.
\end{aligned}
\]""",
    "W = (word >> (4 × j)) & 0x000F000F\nX = (x[j] << 16) | x[j+4]\n"
    "(W × X) [31:16] = w[j] × x[j] + w[j+4] × x[j+4]":
        r"""\[
\begin{aligned}
W &= (\mathit{word}\gg 4j)\mathbin{\&}\mathtt{0x000F000F},\\
X &= (x_j\ll 16)\mathbin{|}x_{j+4},\\
(W\times X)_{31:16} &= w_j x_j + w_{j+4} x_{j+4}.
\end{aligned}
\]""",
}


def literal(s):
    s = s.translate(ESCAPE)
    s = re.sub(r"(?<=\d) (?=(?:[KMGT]iB|B|MHz|s|ms|ns|KiB/s|MiB/s|ms/token)\b)", "~", s)
    s = re.sub(r"\b(Figure|Table|Section)(s?) (\d+[ab]?)(?:--(\d+[ab]?))?",
               reference, s)
    for phrase, math in (("P + G \\(-\\) 2", "P+G-2"), ("G \\(-\\) 1", "G-1"),
                         ("j + 4", "j+4"), ("24,576n", "24{,}576n")):
        s = s.replace(phrase, r"\(" + math + r"\)")
    return s


def reference(m):
    kind, plural, lo, hi = m.groups()
    label = {"Figure": "fig", "Table": "tab", "Section": "sec"}[kind]
    def link(n):
        return rf"\ref{{{label}:{n}}}"
    return kind + plural + "~" + link(lo) + ("--" + link(hi) if hi else "")


def inline(s):
    parts = re.split(r"(`[^`]+`|\*\*[^*]+\*\*|\[[^]]+\]\(https://[^)]+\))", s)
    result = []
    for i, part in enumerate(parts):
        if not i % 2:
            result.append(literal(part))
        elif part.startswith("**"):
            result.append(r"\textbf{" + literal(part[2:-2]) + "}")
        elif part.startswith("["):
            title, url = part[1:-1].split("](")
            result.append(r"\href{" + url + "}{" + literal(title) + "}")
        else:
            token = part[1:-1]
            if token in MATH:
                result.append(r"\(" + MATH[token] + r"\)")
            elif token.startswith("["):
                result.append(r"\texttt{" + token.replace("][", r"]\allowbreak[") + "}")
            elif "_" in token:
                result.append(r"\nolinkurl{" + token + "}")
            else:
                result.append(r"\texttt{" + literal(token) + "}")
    return "".join(result)


# Compact headings for single-column tables. Data cells remain unchanged.
HEADS = {
    "1": ("Matrix", "Shape (out × in)", "Count", "Total bytes"),
    "2a": ("Host build", "ID", "Top 5", "Checksum", "Mismatch steps"),
    "4": ("Kernel D", "Order", "896 (s)", "4,864 (s)", "Saved"),
    "5": ("Width", "Order", "Single (s)", "Dual (s)", "Saved"),
    "7": ("In / out", "B6", "Static", "Reuse", "Bound"),
    "12a": ("Model", "Sync|calls", "Prefetch|calls", "Sync|MiB", "Prefetch|MiB", "Lock|MiB"),
}
RULES = {"3": (2, 4, 5, 7), "4": (2, 4), "5": (2,), "6": (2,), "6a": (3,),
         "6b": (1, 7), "8a": (2,), "9": (6,), "9a": (2, 6), "10a": (2, 4),
         "11": (2, 6, 9, 11), "12": (2, 4), "14": (3, 6)}


def table(number, md, caption):
    rows = [[v.strip() for v in row.split("|")[1:-1]] for row in md.splitlines()]
    first, alignment, *data = rows
    heads = HEADS.get(number, first)
    assert len(first) == len(heads) and all(len(row) == len(first) for row in data)
    env = "table" if number in HEADS else "table*"
    spec = "".join("r" if v.endswith(":") else "l" for v in alignment)
    def heading(s):
        return r"\colhead{\thead{" + r"\\".join(inline(i) for i in s.split("|")) + "}}"
    lines = [
        rf"\begin{{{env}}}[!htbp]",
        rf"\renewcommand{{\thetable}}{{{number}}}",
        r"\caption{" + inline(caption) + "}",
        rf"\label{{tab:{number}}}",
        r"\centering\small" if number in HEADS else r"\centering\normalsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + "@{}}",
        r"\toprule",
        " & ".join(map(heading, heads)) + r" \\",
        r"\midrule",
    ]
    for index, row in enumerate(data):
        if index in RULES.get(number, ()):
            lines.append(r"\addlinespace[2.5pt]")
        lines.append(" & ".join(map(inline, row)) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular*}", rf"\end{{{env}}}"))
    return "\n".join(lines)


def figure(number, name, caption):
    root = ET.parse(DOCS / name).getroot()
    desc = root.find("{*}desc").text
    return "\n".join((
        r"\begin{figure*}[tp]" if number == "15" else r"\begin{figure*}[!tbp]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{Path(name).stem}.pdf}}",
        r"\caption{" + inline(caption) + "}",
        rf"\label{{fig:{number}}}",
        r"\Description{" + literal(desc) + "}",
        r"\end{figure*}",
    ))


def prepare(out, bundle):
    """Generate editable LaTeX. Never import browser-rendered report pages."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    blocks = MANUSCRIPT.read_text().strip().split("\n\n")
    title, *abstract = blocks[:4]
    master = (HERE / "onepass.tex").read_text()
    assert title.removeprefix("# ") in master and abstract[0].startswith("**Abstract** ")
    copyfile(HERE / "onepass.tex", out / "onepass.tex")
    copyfile(HERE / "README.md", out / "README.md")
    for filename in ("LICENSE", "NOTICE", "THIRD_PARTY.md"):
        src = DOCS.parents[1] / ("THIRD_PARTY.en.md" if filename == "THIRD_PARTY.md" else filename)
        if src.is_file():
            copyfile(src, out / filename)
    abstract[0] = abstract[0].removeprefix("**Abstract** ")
    (out / "abstract.tex").write_text("\n\n".join(map(inline, abstract)) + "\n")
    sections, subheads, displays = 0, 0, 0
    tables, files, body = [], [], []
    blocks = iter(blocks[4:])
    for block in blocks:
        if block.startswith("## "):
            sections += 1
            if sections == 8:
                # The remaining tables are mostly long runs of numeric rows.
                body.append(r"\renewcommand{\arraystretch}{1.12}")
            body.append(r"\section{" + literal(block[3:]) + rf"}}\label{{sec:{sections}}}")
        elif block.startswith("### "):
            subheads += 1
            body.append(r"\subsection{" + literal(block[4:]) + "}")
        elif block.startswith("| "):
            n, caption = re.fullmatch(r"\*Table (\d+[ab]?)\. (.+)\*", next(blocks)).groups()
            tables.append(n)
            body.append(table(n, block, caption))
            if n == "13":
                body.append(r"\FloatBarrier")
        elif block.startswith("!["):
            name = re.fullmatch(r"!\[[^]]+\]\((en/[a-z]+\.svg)\)", block)[1]
            n, caption = re.fullmatch(r"\*Figure (\d+)\. (.+)\*", next(blocks)).groups()
            files.append(name)
            assert int(n) == len(files)
            body.append(figure(n, name, caption))
        elif block.startswith("~~~text\n"):
            displays += 1
            body.append(DISPLAYS[block.removeprefix("~~~text\n").removesuffix("\n~~~")])
        elif block.startswith('<p class="note"'):
            msg = block.split("</b>")[1].removesuffix("</p>")
            body.append(r"\par\nobreak\noindent{\small\textit{Note.} " + inline(msg) + r"\par}")
        else:
            assert not block.startswith(("*Table", "*Figure", "#", "<", "~~~"))
            if block.startswith("During B0, the system"):
                # Start the final interpretation below the full-width comparison.
                body.append(r"\FloatBarrier")
            elif sections == 12 and block.startswith("On this single core,"):
                # In two-column mode this keeps the conclusion in its own column.
                body.append(r"\newpage")
            para = inline(block)
            if block.startswith("Time to first token (TTFT)"):
                para += (r"\footnote{The \href{" + REPO + r"}{OnePass repository} includes the "
                         r"engine, experiment scripts, raw measurements, and an "
                         r"\href{" + REPO + r"/blob/main/docs/onepass/index.en.html}{offline interactive report}.}")
            body.append(para)
    assert (sections, subheads, displays, len(files), len(set(tables))) == (12, 25, 2, 15, 21)
    (out / "body.tex").write_text("\n\n".join(body) + "\n")
    with ZipFile(bundle) as archive:
        for n, name in enumerate(files, 1):
            stem = Path(name).stem
            asset = f"fig-{n:02d}-{stem}"
            if archive.read(asset + ".svg") != (DOCS / name).read_bytes():
                raise ValueError("Rebuild the English vector figures before typesetting")
            (out / "figures" / (stem + ".pdf")).write_bytes(archive.read(asset + ".pdf"))


def typeset(dest, bundle):
    """Package the exact LaTeX inputs and compile the report in a clean directory."""
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "onepass"
        prepare(src, bundle)
        inputs = sorted(f for f in src.rglob("*") if f.is_file())
        command = ["latexmk", "-norc", "-pdf", "-halt-on-error", "-interaction=nonstopmode",
                   "-file-line-error", "onepass.tex"]
        run = subprocess.run(command, cwd=src, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace")
        if run.returncode:
            raise RuntimeError("LaTeX compilation failed\n" + run.stdout[-4000:])
        log = (src / "onepass.log").read_text(errors="replace")
        problems = [line for line in log.splitlines()
                    if re.search(r"undefined references|undefined on input|multiply defined|"
                                 r"Missing character|Overfull \\hbox", line)]
        if problems:
            raise ValueError("\n".join(problems))
        with ZipFile(dest / "onepass-acm-source.zip", "w", ZIP_DEFLATED) as package:
            for path in inputs:
                package.write(path, path.relative_to(tmp))
        copyfile(src / "onepass.pdf", dest / "a7-report.en.pdf")
        print("Wrote a7-report.en.pdf and onepass-acm-source.zip", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("bundle", type=Path)
    args = cli.parse_args()
    prepare(args.out, args.bundle)
