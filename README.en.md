# OnePass

[中文版](README.md) · [Technical report](docs/onepass/article.en.md) · [Offline interactive edition](docs/onepass/index.en.html) · [Two-column LaTeX edition](docs/onepass/acm/)

OnePass runs Qwen2.5-0.5B on a single 75 MHz RV32IMA core on the Nexys A7-100T. The board has 128 MiB of DDR2. The quantized matrices occupy 264.98 MiB. During prefill, OnePass streams weights from microSD one layer at a time and applies each tile to every prompt position. Decoding reuses resident weights and the cached keys and values.

Read the [English manuscript](docs/onepass/article.en.md) on GitHub or download [index.en.html](docs/onepass/index.en.html) and open it locally. Table 2 links each experiment to its results. The interactive edition includes three calculators, editable SVGs, and the data behind the plots and tables. It works offline.

## Build and check

Use macOS or Linux with Python 3.10 or later, GNU Make, a C11 compiler with POSIX threads, and `patch`. The following checks run without a board or model weights.

~~~sh
make OUT=build all check
python3 -B tools/check_onepass.py
~~~

The first command builds the weight tools and baseline engine with policies B0 through B6. The second builds and tests the dual-row, four-way OnePass engine in a temporary directory. To retain that build and inspect a request with 64 input tokens and two outputs, choose a new directory and run

~~~sh
python3 -B tools/check_onepass.py --keep build/twin
build/twin/out/onepass/a7-qwen-onepass --plan 64 2
~~~

`--plan` computes the memory layout and logical read volume. A direct build under [onepass/](onepass/) produces the earlier single-row, four-way implementation. Model conversion and token input are covered in the [run guide](docs/run.md) in Chinese.

## Code and evidence

| Entry point | Contents |
| --- | --- |
| [run.c](run.c) and [stream.c](stream.c) | Baseline inference and streaming weight reads |
| [onepass/](onepass/) and [bench/twin/](bench/twin/) | Single-pass implementation and dual-row build |
| [plan.py](plan.py), [pack.c](pack.c), and [repack.c](repack.c) | Model layout and weight conversion |
| [bench/](bench/) and [results/](results/) | Experiment scripts, raw measurements, and independent checks |
| [B0–B6](bench/memory/), [on-board protocol](bench/onboard/), and [FlexInfer](bench/external/flexinfer/) | Reproduction notes in Chinese. The FlexInfer measurements were collected on an ARM64 host. |

Run `python3 -B bench/recheck.py` to recompute the archived results. Add `--article` to check both reports with Python-Markdown 3.6 and Node.js. The [LaTeX instructions](docs/onepass/acm/) cover the PDF, source archive, and vector graphics. The [archive notes](docs/public/) describe the differences between the experimental archive and the public copy.

## License

Original work is licensed under [Apache-2.0](LICENSE). See [third-party materials](THIRD_PARTY.en.md) for external models and implementations.
