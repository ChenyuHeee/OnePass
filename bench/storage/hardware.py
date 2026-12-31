#!/usr/bin/env python3
"""Build a non-identifying ledger from generated RTL, constraints, driver patches and board sources."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results/20261230-sd"
SOURCES = {
    "soc": "out/fpga/software/include/generated/soc.h",
    "phy": "out/fpga/software/include/generated/sdram_phy.h",
    "top": "out/fpga/gateware/nexys_a7_ssh.v",
    "cpu": "out/fpga/gateware/VexRiscvLitexSmpCluster_Cc1_Iw64Is8192Iy2_Dw64Ds8192Dy2_ITs4DTs4_Ldw64_Ood.v",
    "xdc": "out/fpga/gateware/nexys_a7_ssh.xdc",
    "tree": "out/boot/rv32.dts",
    "log": "out/fpga/litex.log",
    "design": "firmware/fpga/gateware.py",
    "clock": "firmware/linux/litesdcard-startup.patch",
    "req": "firmware/linux/litesdcard-bigreq.patch",
    "driver_input": ".work/sdcard/litex_mmc.before.c",
    "dma": ".work/litesdcard/litesdcard/frontend/dma.py",
    "litex": ".work/litex/litex/soc/integration/soc.py",
    "board": ".work/litex-boards/litex_boards/targets/digilent_nexys4ddr.py",
    "ddr2": ".work/litedram/litedram/modules.py",
}
PINS={"clk":"B1","cmd":"C1","data[0]":"C2","data[1]":"E1","data[2]":"F1","data[3]":"D2","cd":"A1","rst":"E2"}


def require(test, name):
    if not test:
        raise ValueError(name)


def collect(root):
    records, raw = {}, {}
    for key, source in SOURCES.items():
        content=(root / source).read_bytes()
        records[key]={"source":source, "sha256":sha256(content).hexdigest(), "lines":{}}
        raw[key]=content.decode()

    def prove(key, name, fragment):
        text=raw[key]
        require(fragment in text, (key, name))
        records[key]["lines"][name]=1+text.count("\n",0,text.index(fragment))

    for k,v in PINS.items():
        prove("xdc",k,"set_property LOC "+v+" [get_ports {sdcard_"+k+"}]")
        prove("xdc",k+"_voltage","set_property IOSTANDARD LVCMOS33 [get_ports {sdcard_"+k+"}]")
    for k in range(4):
        prove("top","data_"+str(k),f".IO (sdcard_data[{k}])")
    prove("top","clk_pad",".Q   (sdcard_clk)")
    prove("top","half","assign clocker_half = ((clocker_storage + 1'd1) >>> 1'd1);")
    prove("top","stop","assign clocker_stop = (dataw_stop | datar_stop);")
    prove("top","toggle","if ((clocker_count <= 1'd1)) begin\n            clocker_clk1 <= (~clocker_clk1);")
    prove("top","reload","clocker_count <= clocker_half;")
    prove("top","dec","clocker_count <= (clocker_count - 1'd1);")
    prove("cpu","page_offset","DBusCachedPlugin_mmuBus_cmd_1_virtualAddress[11 : 0]};")
    prove("cpu","word","assign _zz_outputCmd_payload_addr = (cmdFork_payload_fragment_address >>> 3);")
    prove("top","native","assign basesoc_litedramnativeport1_cmd_payload_addr = basesoc_dbus_cmd_payload_addr;")
    prove("top","bank","basesoc_litedramnativeport1_cmd_payload_addr[10:8] == ")
    prove("top","row_col","{basesoc_litedramnativeport1_cmd_payload_addr[23:11], basesoc_litedramnativeport1_cmd_payload_addr[7:0]}")
    prove("top","row_hit","basesoc_bankmachine0_row == basesoc_bankmachine0_source_source_payload_addr[20:8]")
    prove("board","device",'MT47H64M16(sys_clk_freq, "1:2")')
    prove("ddr2","organization","class MT47H64M16(DDR2Module):\n    # geometry\n    nbanks = 8\n    nrows  = 8192\n    ncols  = 1024")
    prove("phy","x16","#define SDRAM_PHY_DATABITS 16")
    prove("phy","phases","#define SDRAM_PHY_PHASES 2")
    prove("design","l2","l2_size=0,")
    prove("design","sd","soc.add_sdcard()")
    for macro,value in {"CLOCK_FREQUENCY":75000000,"CPU_DCACHE_SIZE":8192,"CPU_DCACHE_WAYS":2,
                        "CPU_DCACHE_BLOCK_SIZE":64,"CPU_DTLB_SIZE":4,"CPU_DTLB_WAYS":4}.items():
        match=re.search("^#define CONFIG_"+macro+r" (\S+)$",raw["soc"],re.M)
        require(match and int(match[1],0)==value,macro)
        prove("soc",macro,match[0])
    prove("soc","four","#define SDCARD_PHY_SUPPORT_4X 1")
    prove("tree","clock","clock-frequency  = <75000000>;")
    tree=raw["tree"].split("mmc0: mmc@",1)[1].split("};",1)[0]
    require('compatible = "litex,mmc";' in tree and "clocks = <&sys_clk>;" in tree and
            "bus-width = <0x04>;" in tree and "max-frequency" not in tree,"sd tree")
    prove("tree","sd","mmc0: mmc@")
    prove("clock","width","LITEX_PHY_SETTINGS, LITEX_PHY_WIDTH_4")
    prove("clock","max","mmc->f_max = 25000000;")
    prove("clock","ceiling","DIV_ROUND_UP(host->ref_clk, freq)")
    prove("clock","limit","clamp(div, 2U, SD_MAX_DIVIDER)")
    prove("req","blocks","mmc->max_blk_count = 128;")
    prove("req","segments","mmc->max_segs      = 32;")
    prove("req","bytes","mmc->max_req_size  = mmc->max_blk_size * mmc->max_blk_count;")
    prove("driver_input","bounce","host->buf_size = mmc->max_req_size * 2;")
    prove("driver_input","direct","if (sg_count == 1) {")
    prove("driver_input","to","sg_copy_to_buffer(")
    prove("driver_input","from","sg_copy_from_buffer(")
    prove("log","wishbone","32-bit wishbone Bus")
    for n,cls in (("block2mem","SDBlock2MemDMA"), ("mem2block","SDMem2BlockDMA")):
        prove("log",n,"sdcard_"+n+" added as Bus Master.")
        prove("litex",n,cls+"(bus=bus, endianness=soc.cpu.endianness)")
        fragment=raw["dma"].split("class "+cls+"(",1)[1].split("class ",1)[0]
        require("fifo_depth=512" in fragment and 'stream.SyncFIFO([("data", 8)], fifo_depth' in fragment,cls)
        prove("dma",n,"class "+cls+"(")
    return {"evidence":records,"design":design()}


def design():
    # Configuration ceiling. Neither a scope trace nor a claim about real card clock selection.
    freq=75_000_000
    requested=25_000_000
    div=(freq+requested-1)//requested
    period=2*((div+1)//2)
    rate=freq//period
    return dict(pins=PINS, sys_hz=freq, driver_limit_hz=requested, divider_at_limit=div, period=period,
                ungated_hz_at_limit=rate, wires=4, raw_bytes_per_s=rate*4//8,
                block_bytes=512, request_bytes=128*512, max_sg=32, bounce_allocation=2*128*512,
                fifo_bytes_per_direction=512, ddr_row_bytes=1024*16//8, ddr_banks=8, ddr_rows=8192,
                bank_bits=[13,11], physical_page_offset_bits=[11,0], cache_bytes=8192, cache_ways=2,
                cache_line=64, dtlb=4)


def check(data):
    require(data["design"]==design(),"geometry")
    require(set(data["evidence"])==set(SOURCES),"artifacts")
    for key, item in data["evidence"].items():
        require(item["source"]==SOURCES[key] and re.fullmatch("[0-9a-f]{64}",item["sha256"]) and
                item["lines"] and all(isinstance(x,int) and x>0 for x in item["lines"].values()),key)


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--project",type=Path,help="optional board project root with generated RTL")
    cli.add_argument("--emit",action="store_true")
    args=cli.parse_args()
    path=DATA/"raw/design.txt"
    if args.project:
        current=collect(args.project)
        check(current)
        if args.emit:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("x") as f:
                json.dump(current,f,indent=2,sort_keys=True)
                f.write("\n")
        require(current==json.loads(path.read_text()),"build mismatch")
    elif args.emit:
        cli.error("--project is required when recording a build")
    check(json.loads(path.read_text()))
    print("Built path: 4 wires at up to 18.75 MHz, 9,375,000 raw B/s; 2 KiB DDR bank row.")
