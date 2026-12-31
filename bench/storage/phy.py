"""Re-run the read and write data phases only against a pinned, generated LiteX Verilog file. No board I/O."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import io
import json
import re
import subprocess
import os
import sys

from hardware import DATA, design, require

HERE = Path(__file__).resolve().parent
GATE = json.loads((DATA/"raw/design.txt").read_text())["evidence"]["top"]
SYS = design()["sys_hz"]
# Inclusive lines in *one exact synthesis input*. No RTL or vendor files are modified.
COMB = ((12290,12298), (12305,12307), (12310,12311), (12315,12317), (12327,12333),
        (12335,12345), (12977,14748), (14750,14777), (14787,16588),
        (18348,18348), (20362,20362))
SYNC = ((22927,22938), (23031,23335), (23345,23562), (25091,25091))
RAM = ((28165,28172), (28180,28191), (28199,28206), (28214,28225))
PADS = ((28957,28966), (29336,29443), (29448,29519))
WRITES = ((128,0,0), (4,0,0), (4,8192,0))
CASES = ((128,0,0), (4,0,0), (4,4096,0), (4,4722,0), (4,4723,0), (4,8192,0), (4,0,1))


def slice_rtl(root):
    require(GATE["sha256"]=="4925c8c6418f1eb8c5d9b30126a2cb4e2162fa9aa55045ced307db08801f197f",
            "wrong hardware record")
    net=(root/GATE["source"]).read_bytes()
    require(sha256(net).hexdigest()==GATE["sha256"], "other Verilog input")
    lines=net.decode().splitlines(keepends=True)
    def extract(ranges):
        return "".join("".join(lines[a-1:b]) for a,b in ranges)
    tb = (HERE/"stream_tb.v").read_text()
    tb = tb.replace("// TRANSMIT_CHECKS",(HERE/"write_tb.v").read_text().rstrip())
    body = (extract(COMB)+"always @(posedge sys_clk) begin\n"+extract(SYNC)+"end\n"+
            extract(RAM)+extract(PADS))
    # Include the original declarations, including the initialized reset values.
    names=set(re.findall(r"\b\w+\b",body+tb))
    declarations=[]
    for s in lines[:6450]:
        m=re.match(r"^(?:wire|reg)\s+(?:\[\d+:\d+\]\s+)?(\w+)(?:\s*=.*)?;\s*$",s)
        if m and m[1] in names and m[1] not in ("sys_clk","sdcard_clk"):
            declarations.append(s)
    require("reg [13:0] storage_16[0:63];" in body and "reg [9:0] storage_17[0:511];" in body
            and "reg [33:0] storage_18[0:15];" in body and "reg [9:0] storage_19[0:511];" in body
            and len(declarations)>400 and tb.count("// EXTRACTED")==1, "receiver topology")
    return tb.replace("// EXTRACTED", "".join(declarations)+body)


def stimulus(n,fault):
    # Test data, independent of the model. One CRC-16 for each of the four wires.
    cells=[]
    expected=[]
    for block in range(n):
        data=bytes((block*79 + i*37 + (i>>3)*13 + 91) & 255 for i in range(512))
        expected.extend(f"{int.from_bytes(data[j:j+4],'little'):08x}" for j in range(0,512,4))
        cells.extend([15]*8+[0])
        sums=[0]*4
        for value in data:
            for nibble in (value>>4, value & 15):
                cells.append(nibble)
                for lane in range(4):
                    bit=(nibble>>lane & 1)^(sums[lane]>>15)
                    sums[lane]=((sums[lane]<<1)&65535)^(0x1021 if bit else 0)
        for shift in range(15,-1,-1):
            value=sum(((sums[i]>>shift)&1)<<i for i in range(4))
            if fault and not block and shift==10:
                value ^= 1
            cells.append(value)
        cells.append(15)
    require(len(cells)==n*1050 and len(expected)==n*128, "stimulus length")
    return "".join("%x\n"%x for x in cells),"\n".join(expected)+"\n"


def simulate(root,trace=False):
    code=slice_rtl(root)
    if trace:
        split=code.rindex("endmodule")
        code=code[:split]+(HERE/"trace_tb.v").read_text()+code[split:]
    with TemporaryDirectory() as d:
        dest=Path(d)
        (dest/"tb.v").write_text(code)
        env=dict(os.environ)
        if sys.platform=="darwin":
            env.setdefault("SDKROOT",subprocess.check_output(
                ["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip())
        def run(*args):
            out=subprocess.run(args,cwd=dest,env=env,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,text=True,timeout=90)
            if out.returncode:
                raise RuntimeError(out.stdout[-1200:])
            return out.stdout
        report=run("verilator","--binary","--timing","--top-module","testbench","-j","1",
            "-Wno-WIDTHEXPAND","-Wno-WIDTHTRUNC","-Wno-CASEINCOMPLETE","-Wno-fatal","tb.v")
        warnings=[s for s in report.splitlines() if s.startswith("%Warning")]
        require(all(s.startswith("%Warning-UNOPTFLAT:") and "dataw_sink_ready" in s for s in warnings),warnings)
        text=run("verilator","--version").splitlines()[0]+"\n"
        text+="synthesis_input="+GATE["sha256"]+"\n"
        text+="harness="+sha256(code.encode()).hexdigest()+"\n"
        text+="combination="+("UNOPTFLAT_dataw_sink_ready" if warnings else "no_warning")+"\n"
        for send,blocks,stall,fault in [(i,*t) for i,grp in enumerate([CASES,WRITES]) for t in grp]:
            if trace and (send,blocks,stall,fault)!=(0,4,8192,0):
                continue
            data,expected=stimulus(blocks,fault)
            (dest/"card.hex").write_text(data)
            (dest/"words.hex").write_text(expected)
            log=run("obj_dir/Vtestbench",f"+blocks={blocks}",f"+stall={stall}",f"+fault={fault}",f"+send={send}")
            rows=[s for s in log.splitlines() if s.startswith(("stream ","transmit "))]
            require(len(rows)==1,"missing simulation record")
            if trace:
                require(rows[0] in (DATA/"raw/rtl.txt").read_text().splitlines(),"monitor changed execution")
                return "cycle,rx,dma,held,request,ack,clk\n"+"".join(s[5:]+"\n" for s in log.splitlines() if s.startswith("edge "))
            text+=rows[0]+"\n"
        return text


def replay(log):
    lines=log.splitlines()
    require(lines[0].startswith("Verilator ") and lines[1]=="synthesis_input="+GATE["sha256"] and
            re.fullmatch("harness=[a-f0-9]{64}",lines[2]) and
            lines[3] in ("combination=UNOPTFLAT_dataw_sink_ready","combination=no_warning"), "metadata")
    expected=[(label,*case) for label,group in [("stream",CASES),("transmit",WRITES)] for case in group]
    require(len(lines)==len(expected)+4, "coverage")
    out=[]
    for line,(direction,count,stall,fault) in zip(lines[4:],expected,strict=True):
        label,*values=line.split()
        info={key:int(v) for key,v in (pair.split("=") for pair in values)}
        require(label==direction and len(info)==len(values) and
                (info["blocks"],info["stall"],info["fault"])==(count,stall,fault), "different stimulus")
        require(info["words"]==128*count and info["bytes"]==512*count and info["crc_bytes"]==8*count
                and info["crc_error"]==fault, "data and CRC")
        rx=label=="stream"
        first=info["rx_peak" if rx else "word_peak"]
        require(0<first<=(64 if rx else 16) and 0<info["dma_peak"]<=512, "FIFO capacity")
        require(0<=info["held"]<=stall and info["max_period"]==4+info["held"], "single clock stop")
        if rx:
            # Eight idle nibbles, start, 1,024 payload nibbles, sixteen CRC, stop.
            cycles=count*4*(8+1+1024+16+1)+3
            require(info["sys_cycles"]==cycles+info["held"] and info["first_ack"]==77+stall and
                    info["first_ack"]<info["last_ack"]<info["sys_cycles"],"receive timeline")
            require(info["held"]==max(0,stall-4722), "observed stop boundary")
            if stall>=4722:
                require(first==64 and info["dma_peak"]==512, "backpressure chain")
        else:
            require(info["accepts"]==count and info["sys_cycles"]>count*1042*4 and
                    bool(stall)==bool(info["held"]), "transmit timeline")
        require((0<info["cycles_to_hold"]<=info["sys_cycles"]) if info["held"] else
                info["cycles_to_hold"]==-1,"stop instant")
        out.append(dict(direction="read" if rx else "write", sectors=count, programmed_stall=stall,
                     fixture_crc_error=fault, checked_words=info["words"], checked_crc_bytes=info["crc_bytes"],
                     flagged=info["crc_error"], cycles=info["sys_cycles"], stopped_cycles=info["held"],
                     max_sd_period_sys_cycles=info["max_period"], rx_entries=first if rx else "",
                     tx_words=first if not rx else "", dma_bytes=info["dma_peak"],
                     scaled_us=f"{info['sys_cycles']*1e6/SYS:.4f}",
                     simulated_mib_s=f"{info['bytes']*SYS/2**20/info['sys_cycles']:.6f}" if not fault else ""))
    dst=io.StringIO()
    writer=csv.DictWriter(dst,list(out[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    return dst.getvalue()


def trace_check(text):
    trace=[tuple(map(int,r.values())) for r in csv.DictReader(io.StringIO(text))]
    require(len(trace)==20273 and all(i==n and 0<=rx<=64 and 0<=dma<=512 and
                0<=held<=1 and 0<=ack<=bus<=1 and clk in (0,1)
                for n,(i,rx,dma,held,bus,ack,clk) in enumerate(trace,1)), "sampled range")
    requests=[t for t,rx,dma,held,bus,ack,clk in trace if bus]
    acked=[t for t,rx,dma,held,bus,ack,clk in trace if ack]
    held=[t for t,rx,dma,stopped,bus,ack,clk in trace if stopped]
    rises=[b[0] for a,b in zip(trace,trace[1:]) if b[-1] and not a[-1]]
    periods=[b-a for a,b in zip(rises,rises[1:])]
    require(len(requests)==8192+512 and len(acked)==512 and acked[0]-requests[0]==8192 and
            acked[-1]==20211 and requests[0]==77, "memory backpressure")
    require(len(held)==3470 and held==list(range(requests[0]+4724,acked[0]+2)), "hold duration")
    require(len(rises)==4200 and periods.count(4)==4198 and periods.count(3474)==1, "clock edge trace")
    full_dma=next(t for t,r,d,*_ in trace if d==512)
    full_rx=next(t for t,r,d,*_ in trace if r==64)
    require(requests[0]<full_dma<full_rx<held[0] and
            all(rx==64 and dma==512 for t,rx,dma,*_ in trace if full_rx<=t<=acked[0]),"fill order")
    return (requests[0],full_dma,full_rx,held[0],acked[0],held[-1]+1)


def check_files():
    trace_check((DATA/"raw/pressure.csv").read_text())
    body=replay((DATA/"raw/rtl.txt").read_text())
    require((DATA/"phy.csv").read_bytes()==body.encode(),"simulation table")
    return body


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,help="board source tree, only required to rerun Verilator")
    p.add_argument("--emit",action="store_true",help="archive first successful reproduction, never overwrite")
    p.add_argument("--trace",action="store_true",help="also verify the 4-block pressure waveform")
    o=p.parse_args()
    if o.emit and not o.project:
        p.error("--emit requires --project")
    if o.project:
        raw=simulate(o.project)
        body=replay(raw)
        if o.emit:
            for target,data in ((DATA/"raw/rtl.txt",raw),(DATA/"phy.csv",body)):
                if not target.exists():
                    with target.open("x") as f:
                        f.write(data)
        initial=(DATA/"raw/rtl.txt").read_text().splitlines()
        again=raw.splitlines()
        # Compiler version and diagnostic wording may differ between machines.
        require(again[1:3]==initial[1:3] and again[4:]==initial[4:],"different simulation")
        if o.trace or o.emit:
            recorded=simulate(o.project,trace=True)
            trace_check(recorded)
            saved=DATA/"raw/pressure.csv"
            if o.emit and not saved.exists():
                with saved.open("x") as f:
                    f.write(recorded)
            require(saved.read_bytes()==recorded.encode(),"changed waveform")
    print(check_files(),end="")
