#!/usr/bin/env python3
"""Audit a QEMU user-mode execution with one guest instruction per translation block."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from hashlib import sha256
import bz2
import csv
import io
import struct

KERNELS=(("single_four","after_one"),("together_four","after_four"))


def need(value,msg):
    if not value:
        raise ValueError(msg)


def text_segment(executable):
    b=executable.read_bytes()
    need(b[:6]==b"\x7fELF\x01\x01" and struct.unpack_from("<H",b,18)[0]==243, "ELF32 RISC-V required")
    phoff=struct.unpack_from("<I",b,28)[0]
    size,num=struct.unpack_from("<HH",b,42)
    for i in range(num):
        kind,off,va,_,length,_,flags,_=struct.unpack_from("<8I",b,phoff+size*i)
        if kind==1 and flags&1:
            return va,b[off:off+length]
    raise ValueError("missing text segment")


def ranges(stream):
    """Lossless human-readable runs of consecutive four-byte guest PCs."""
    out = io.StringIO()
    out.write("pc,count\n")
    first = count = 0
    for line in stream.splitlines():
        pc = int(line,16)
        if count and pc != first + 4*count:
            out.write(f"{first:08x},{count}\n")
            count=0
        if not count:
            first=pc
        count+=1
    if count:
        out.write(f"{first:08x},{count}\n")
    return out.getvalue()


def expand(table):
    for row in csv.DictReader(io.StringIO(table)):
        start,count=int(row["pc"],16),int(row["count"])
        need(0<count<65536 and start%4==0 and 0<=start<1<<32,"RV32 PC run")
        yield from range(start,start+4*count,4)


def load_pcs(folder, width):
    source = folder/f"rv32-{width}.pc.bz2"
    table = folder/f"rv32-{width}.csv"
    if table.is_file():
        xs = list(expand(table.read_text()))
        if source.is_file():
            need(bz2.decompress(source.read_bytes()) == original(xs), "run table differs from raw PC stream")
        return xs
    with bz2.open(source) as pcs:
        return [int(pc,16) for pc in pcs]


def original(xs):
    return "".join(f"{pc:016x}\n" for pc in xs).encode("ascii")


def convert(folder):
    for width in (14,76):
        packed = (folder/f"rv32-{width}.pc.bz2").read_bytes()
        data = bz2.decompress(packed)
        table = ranges(data)
        need(original(expand(table))==data,"PC conversion")
        with (folder/f"rv32-{width}.csv").open("x") as f:
            f.write(table)
        with (folder/f"rv32-{width}.sha256").open("x") as f:
            f.write(f"{sha256(data).hexdigest()}  rv32-{width}.pc\n")
            f.write(f"{sha256(packed).hexdigest()}  rv32-{width}.pc.bz2\n")


def trace(folder, width):
    symbols={name:int(addr,16) for addr,kind,name in
             (l.split() for l in (folder/"symbols.txt").read_text().splitlines()) if kind=="T"}
    need(f"groups={width} bits=" in (folder/f"count-{width}.txt").read_text() and
         (folder/f"count-{width}.txt").read_text().endswith(" identical\n"),"kernel mismatch")
    xs=load_pcs(folder,width)
    for label,marker in KERNELS:
        start=symbols[label]
        need(xs.count(start)==1 and xs.count(symbols[marker])==1,"non-unique symbol")
        a=xs.index(start)
        # The uncompressed ISA has 4-byte instructions. The next instruction
        # after returning to main calls the noinline boundary marker.
        b=xs.index(xs[a-1]+4,a)
        need(b>a and xs[b+1]==symbols[marker],"missing return boundary")
        yield label,xs[a-1],xs[a:b]


def classify(words):
    c=Counter()
    for word in words:
        need(word & 3 == 3,"compressed instruction")
        op=word&127
        f=(word>>12)&7
        sp=((word>>15)&31)==2
        if op==3:
            c["loads"]+=1
            c["sp_loads"]+=int(sp)
            c["lbu"]+=int(f==4)
        if op==0x23:
            c["stores"]+=1
            c["sp_stores"]+=int(sp)
        if op==0x33 and (word>>25)==1 and f<=3:
            c["multiplies"]+=1
        if op==0x13 and f==1 and (word>>20)==12:
            c["left12"]+=1
    return c


def verify(folder, binary=None, write=False):
    records=[(g,*row) for g in (14,76) for row in trace(folder,g)]
    addresses=sorted({pc for _,_,caller,seq in records for pc in (caller,*seq)})
    path=folder/"opcodes.csv"
    if binary:
        expected=sha256(binary.read_bytes()).hexdigest()+"  /out/bin/count"
        need(expected in (folder/"build.txt").read_text().splitlines(),"counter executable identity")
        va,segment=text_segment(binary)
        need(all(va<=pc<=va+len(segment)-4 and not pc%4 for pc in addresses),"address out of bounds")
        content="address,word\n"+"".join(f"{pc:08x},{struct.unpack_from('<I',segment,pc-va)[0]:08x}\n"
                                        for pc in addresses)
        if write:
            with path.open("x") as f:
                f.write(content)
        need(path.read_text()==content,"word map does not match binary")
    with path.open() as f:
        code={int(r["address"],16):int(r["word"],16) for r in csv.DictReader(f)}
    need(sorted(code)==addresses,"opcode coverage")
    out=io.StringIO()
    fields="groups,kernel,instructions,loads,stores,sp_loads,sp_stores,lbu,left12,multiplies".split(",")
    w=csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
    w.writeheader()
    for g,name,caller,seq in records:
        need(code[caller]&0xfff==0xe7 and code[seq[-1]]==0x8067, "jalr and ret required")
        counts=classify(code[pc] for pc in seq)
        w.writerow(dict(groups=g,kernel=name,instructions=len(seq),**{k:counts[k] for k in fields[3:]}))
    path=folder/"counts.csv"
    if write:
        with path.open("x") as f:
            f.write(out.getvalue())
    need(path.read_text()==out.getvalue(),"instruction summary")
    return out.getvalue()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("record",type=Path)
    p.add_argument("--binary",type=Path)
    p.add_argument("--create",action="store_true")
    p.add_argument("--ranges",action="store_true",help="also store ordered PC runs as CSV")
    a=p.parse_args()
    if a.create and not a.binary:
        p.error("--create needs --binary")
    if a.ranges:
        convert(a.record)
    print(verify(a.record,a.binary,a.create),end="")
