"""Create fixed, non-private prompts. The measurement also accepts the archived IDs."""
from argparse import ArgumentParser
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CASES = {"story": 64, "ledger": 248, "register": 1016, "voyage": 1016}
DECODE = 8


def budgets(name):
    """r/k pairs for independent rows and shared blocks. Include both 2k and 4k."""
    if name == "story":
        return [(8, 4), (16, 4), (16, 8), (32, 8)]
    mult = 1 if name == "ledger" else 4
    return [(r*mult, k*mult) for r, k in
            [(16, 4), (16, 8), (32, 8), (32, 16), (64, 16), (64, 32), (128, 32)]]


def prompts(tokenizer):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    source = (HERE.parent/"memory"/"deep.sh").read_text()
    story = list(map(int, re.search("prompt='([0-9 \\n]+)'", source).group(1).split()))
    yield "story", story

    # Fixed, generated records. A query at the end refers to an earlier entry.
    cities = "Oakport Millbay Grayrock Pinehill Eastbank Seaside Leafgate Sunfield".split()
    goods = "stamps baskets lanterns journals plates blankets clocks books cups".split()
    rows = ["Shipping ledger. Read the entries, then complete the summary.\n"]
    for i in range(1, 90):
        town, item, amount = cities[i*5%8], goods[(i*7+3)%9], 12+i*43%87
        rows.append(f"Record {i}: {town} received {amount} {item} on day {1+i*17%28}.\n")
    def fit(text, end, n):
        tail = encode(end)
        prefix = encode(text)
        if not 0 < n-len(tail) <= len(prefix):
            raise ValueError("prompt length")
        return prefix[:n-len(tail)] + tail
    for name in ("ledger", "register"):
        end = "\nSummary of record 5. On the stated day the town of"
        yield name, fit("".join(rows), end, CASES[name])
    locations = "南堤 西桥 灯塔 北湾 芦苇荡 东港 船厂 石坝 青沙洲 栈桥".split()
    tools = "温度计 水尺 测深仪 照相机 风向标 望远镜 盐度计".split()
    weather = "小雨 晴天 薄雾 多云 阵雨 大风".split()
    events = ["沿河观测日记。调查组分段记录水情，试着从中寻找一周内的变化。\n"]
    for i in range(1, 60):
        site, tool = locations[i*3%10], tools[i*5%7]
        desc = [
            f"今天是{weather[i%6]}，我们在{site}停船，给{tool}换了电池。水面上有{1+i%8}只白鹭。",
            f"经过{site}时，队员发现浮标向下游移动了{1+i*19%16}米，便带着{tool}上岸复查。",
            f"下午到达{site}，水温比早晨高{i%4+1}度。船长把备用的{tool}交给了小林。",
            f"清晨的{site}很安静。技术员用{tool}做完检查，在岸边做了编号为{i*13}的标记。",
        ][i%4]
        events.append(f"第{i}天，{desc}\n")
    yield "voyage", fit("".join(events), "\n回顾前几天的记录，我们发现了一个值得注意的现象，那就是", CASES["voyage"])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    for name, ids in prompts(args.tokenizer):
        if len(ids) != CASES[name]:
            raise ValueError(name)
        (args.dest/(name+".txt")).write_text(" ".join(map(str, ids))+"\n")
        print(name, len(ids))


if __name__ == "__main__":
    main()
