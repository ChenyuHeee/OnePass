# OnePass technical report

**Chenyu He** · Zhejiang University · [hechenyu@zju.edu.cn](mailto:hechenyu@zju.edu.cn)

The English edition uses the two-column `sigconf` layout of `acmart`. The `nonacm` option identifies this as an independent technical report. The figures span both columns. Their labels remain selectable in the PDF.

## Compile the source archive

Extract `onepass-acm-source.zip` and run the following commands with a full TeX Live installation. The archive contains all 15 vector figures. Compilation requires no browser, network access, Python, or experimental data.

~~~sh
cd onepass
latexmk -norc -pdf -halt-on-error -interaction=nonstopmode -file-line-error onepass.tex
~~~

The result is `onepass.pdf`. The main file sets the title, affiliation, email, and page layout. The abstract and the twelve sections are in `abstract.tex` and `body.tex`. Edit those files to work directly in LaTeX. For a hosted LaTeX editor, select `onepass.tex` as the main file and pdfLaTeX as the compiler.

## Rebuild from the repository

The [English manuscript](https://github.com/ChenyuHeee/OnePass/blob/main/docs/onepass/article.en.md) supplies both the interactive edition and the LaTeX body. The repository keeps the manuscript, figure sources, master file, and generator together. To regenerate the PDF and the complete source archive, run these commands from the repository root.

~~~sh
python3 -B docs/onepass/build.py --check
python3 -B docs/onepass/validate.py
python3 -B docs/onepass/publish.py --lang en --test
~~~

This path uses Python 3.10 or later, Python-Markdown 3.6, Node.js, Playwright with Chrome or Chromium, Poppler, and TeX Live. Install Arial or Liberation Sans locally. With Playwright's Chromium, pass `--channel chromium`. The default output directory is `out/output/pdf/`. The browser exports individual vector graphics. pdfLaTeX typesets the article, equations, tables, references, and captions.

To create an editable directory without running the browser again, use the matching English figure archive from the same revision.

~~~sh
python3 -B docs/onepass/acm/prepare.py out/paper out/output/pdf/a7-figures.en.zip
~~~

The generator checks each SVG against the manuscript revision before importing its vector PDF. Use a fresh directory to preserve any local edits.
