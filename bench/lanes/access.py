"""Verify the machine loop and compute set/page sequences. No inferred events are PMU counts."""
from pathlib import Path
from hashlib import sha256
import re

RTL = "6106583d7feb38620ae1becbc920b860d9e55fcbd4f7f74961ad95026e9ef6e0"
TIMES = 65536
GROUPS = 24*(11776*14 + 896*76)*(64//4)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_rtl(rtl):
    require(sha256(rtl.read_bytes()).hexdigest() == RTL, "different netlist")
    text = rtl.read_text()
    for token in ("tagsReadCmd_payload = io_cpu_execute_address[11 : 6]",
                  "MmuPlugin_ports_1_cacheHitsCalc = {((MmuPlugin_ports_1_cache_3_valid",
                  "DBusCachedPlugin_mmuBus_cmd_0_virtualAddress[21 : 12]",
                  "MmuPlugin_ports_1_entryToReplace_valueNext = (MmuPlugin_ports_1_entryToReplace_value +",
                  "MmuPlugin_ports_1_entryToReplace_willIncrement = 1'b1"):
        require(token in text, "missing " + token)
    for i in range(4):
        require(f"MmuPlugin_ports_1_entryToReplace_value == 2'b{i:02b}" in text, "entry selection")
    require("MmuPlugin_ports_1_cache_4_valid" not in text, "unexpected extra entry")


def loop(path):
    asm = re.findall(r"^\s*([0-9a-f]+):\s+[0-9a-f]{8}\s+(\w+)\s+(\S+)", path.read_text(), re.M)
    start = next(i for i, row in enumerate(asm) if row[1] == "lbu")
    end = next(i for i, row in enumerate(asm) if row[1] == "bnez")
    body = asm[start:end+1]
    require(body[-1][2] == "a2," + body[0][0] and body[-2][1:] == ("addi", "a2,a2,-1"),
            "repeat counter")
    require(all(int(pc,16) == int(body[0][0],16) + 4*i for i,(pc,_,_) in enumerate(body)), "PC continuity")
    require(set(op for _,op,_ in body) == {"lbu","lw","slli","srli","or","and","mul","add","addi","bnez"},
            "unexpected instruction")
    loads = []
    for _, op, args in body:
        if op in ("lbu", "lw"):
            match = re.fullmatch(r"\w+,(\d+)\((a\d)\)", args)
            require(match, "load argument")
            loads.append((op, match[2], int(match[1])))
    expected = []
    for j in range(32):
        expected.append(("lbu", "a0", 4+j))
        expected.extend(("lw", reg, 4*j) for reg in ("a1", "a4", "a5", "a6"))
    require(loads == expected and sum(t[1] == "mul" for t in body) == 128, "inner loop")
    return loads


def address_sets(assembly):
    loads = loop(assembly)
    out, common = [], None
    for pages in (3,4,5):
        base = {"a0": 0}
        for t, reg in enumerate(("a1", "a4", "a5", "a6")):
            base[reg] = 4096*min(t+1, pages-1) + 256*(t+1)
        stream = [base[r]+offset for op,r,offset in loads]
        offsets = [p % 4096 for p in stream]
        if common is None:
            common = offsets
        require(offsets == common and len({p//64 for p in stream}) == 9, "changed L1 stream")
        require(len({p//4096 for p in stream}) == pages, "page count")
        # Model four fully associative translations with circular replacement
        # on refill. Deliberately exclude pointer setup, output and OS activity.
        tlb = []
        def misses():
            count = 0
            for address in stream:
                page = address // 4096
                if page not in tlb:
                    if len(tlb) == 4:
                        tlb.pop(0)
                    tlb.append(page)
                    count += 1
            return count
        cold, hot = misses(), misses()
        require(hot == (160 if pages == 5 else 0), "steady trace")
        out.append(dict(pages=pages, group_loads=len(loads), l1_lines=9,
                        model_first_refills=cold, model_next_refills=hot))
    require(GROUPS == 1365*TIMES, "request multiplier")
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        verify_rtl(Path(sys.argv[2]))
        print("Verified the configured 4-entry DTLB against the data port in the local RTL.")
    for row in address_sets(Path(sys.argv[1])):
        print(row)
