"""Paper-style charts with zero-based bar axes, raw replicates and explicit units."""
import csv
import math
import re

from vector import (
    Fig, RES, INK, SECOND, LINE, PALE, GRID, PAPER, GRAY, ICE, BLUE, SKY, MINT,
    GREEN, LEAF, SAND, GOLD, RUST, PEACH, rows, num,
)

TEAL = "#006e66"
WARM = "#bd4b16"
DARK = "#183341"
LIGHT = "#c0ddd5"
TICK = "#536d79"
GUIDE = "#dbe5e6"


def panel(d,x,y,lbl):
    d.text(x,y,lbl,20,650,DARK,"start")


def axes(d, x, y, w, h, high, ticks, ylabel, gap=57, scale=18, tick_format=str):
    def at(n):
        return y+h-h*n/high
    for n in ticks:
        d.line(x,at(n),x+w,at(n),GUIDE,1.25)
        d.line(x-6,at(n),x,at(n),TICK,1.4)
        d.text(x-12,at(n)+scale*.34,tick_format(n),scale,400,DARK,"end")
    d.path(f"M{x} {y} v{h} h{w}",TICK,1.55)
    d.text(x-gap,y+h/2,ylabel,scale+1,500,DARK,angle=-90)
    return at


def tick(d,x,y,label,size=18):
    d.line(x,y,x,y+6,TICK,1.5)
    d.text(x,y+size+10,label,size,400,DARK)


def key(d,x,y,fill,label,size=18):
    d.box(x,y-14,24,14,fill,"none")
    d.text(x+33,y,label,size,400,DARK,"start")


def bar(d,x,w,lo,hi,fill,sw=1.2,edge=PAPER):
    if lo>hi:
        d.box(x-w/2,hi,w,lo-hi,fill,edge,sw)


def polyline(d,points,color=TEAL,sw=3,dash=None):
    d.path("M"+" L".join(f"{num(x)} {num(y)}" for x,y in points),color,sw,dash=dash)


def locality(*, large=False):
    raw=(RES/"20261230-sd/raw/legacy/board-micro.txt").read_text()
    cache=[(int(x),float(y)) for x,y in re.findall(r"^cache (\d+) KiB: ([\d.]+) ns/load",raw,re.M)]
    assert [x for x,y in cache]==[2,3,4,5,6,8,10,12,16,32,64]
    rounds=rows("20261230-lanes/prediction.csv")
    assert len(rounds)==2
    d=Fig("locality",1000,367,"Cache capacity and page locality on the A7",
          "The load latency rises from 128 ns to 318 ns between 8 and 10 KiB. "
          "With nine cache lines, moving from four to five pages triples loop time.")
    d.begin("pointer-chase")
    panel(d,14,27,"(a)  Pointer chasing")
    y=axes(d,83,64,391,230,870,range(0,801,200),"Time per load (ns)",59)
    def at(k):
        return 92+74*math.log2(k/2)
    for i in (2,4,8,16,32,64):
        tick(d,at(i),294,i)
    d.text(276,355,"Working set (KiB, log₂)",19,500,DARK)
    d.line(at(8),59,at(8),294,WARM,2,"7 5")
    d.text(at(8)-10,102,"L1D size",18,600,WARM,"end")
    points=[(at(k),y(v)) for k,v in cache]
    polyline(d,points)
    for k,v in cache:
        d.circle(at(k),y(v),4.9,TEAL,PAPER,1)
    d.text(at(8)-8,y(cache[5][1])-16,"128",17,500,TEAL,"end")
    d.text(at(10)+16,y(cache[6][1])+9,"318",17,500,TEAL,"start")
    d.end()
    d.begin("page-count")
    panel(d,519,27,"(b)  Four-way dot")
    fills=[TEAL,d.hatch(WARM)]
    key(d,720 if large else 752,26,fills[0],"3 → 4 → 5",17)
    key(d,858 if large else 874,26,fills[1],"5 → 4 → 3",17)
    y=axes(d,583,64,402,230,3.05,[0,1,2,3],"Loop time (s)",45)
    for i,name in enumerate(["three_s","four_s","five_s"]):
        x=651+i*133
        vs=[float(run[name]) for run in rounds]
        for j,v in enumerate(vs):
            bar(d,x-21+42*j,42,y(0),y(v),fills[j])
        tick(d,x,294,i+3)
        assert len({f"{v:.2f}" for v in vs})==1
        d.text(x,y(max(vs))-10,f"{max(vs):.2f}",18,500,DARK)
    d.text(784,355,"Virtual pages in the inner loop",19,500,DARK)
    d.end()
    return d.svg()


def pressure(*, large=False):
    points=[tuple(map(int,r.values())) for r in rows("20261230-sd/raw/pressure.csv")]
    start=next(t[0] for t in points if t[4])
    holds=[t[0] for t in points if t[3]]
    begin,end=holds[0],holds[-1]+1
    assert len(holds)==end-begin==3470 and start==77 and (begin,end)==(4801,8271)
    limit=140*75
    samples=points[start-1:start+limit]
    d=Fig("pressure",1000,523,"SD data paths and a synthetic memory stall",
          "The read path fills the DMA FIFO and then the RX FIFO. A simulated 8192-cycle "
          "memory stall holds the SD clock for 3470 cycles. Reads and writes share four pins.")
    d.begin("directions")
    panel(d,12,25,"(a)  LiteSDCard data paths")
    d.text(986,25,"FIFO capacities exclude sideband bits",17,400,SECOND,"end")
    d.block(13,51,119,140,["SD PHY","4-bit"],SAND,size=19,bold=True)
    d.block(861,51,126,140,["Wishbone","32-bit"],SAND,size=19,bold=True)
    for j,(a,b,c) in enumerate([( "RX FIFO","64 × 8 b","DMA FIFO"),("TX FIFO","512 × 8 b","Prefetch")]):
        y=57+j*79
        c1,c2=(LIGHT,MINT) if not j else (GRAY,ICE)
        d.block(247,y,142,51,[a,b],c1,size=17.5,bold=True)
        d.block(428,y,139,51,["CRC / pack" if not j else "Unpack"],PAPER,size=17.5)
        d.block(606,y,142,51,[c,"512 × 8 b" if not j else "16 × 32 b"],c2,size=17.5,bold=True)
        for x,u in [(133,246),(390,427),(568,605),(749,860)]:
            d.arrow(u if j else x,y+25,x if j else u,y+25,DARK if j else TEAL,2.6)
        d.text(189,y+14,"Write" if j else "Read",18,550,DARK if j else TEAL)
    d.end()
    d.begin("trace")
    panel(d,12,230,"(b)  First memory write delayed by 8,192 cycles")
    d.text(987,230,"RTL simulation  ·  75 MHz",18,500,SECOND,"end")
    at=lambda cycle: 162+811*(cycle-start)/limit
    left,right=at(begin),at(end)
    d.box(left,278,right-left,167,PEACH,"none")
    for x,l in ((left,"63.0 µs"),(right,"109.3 µs")):
        d.line(x,276,x,451,WARM,1.7,"6 4")
        d.text(x,267,l,17,600,WARM)
    d.arrow(left+4,290,right-4,290,WARM,1.9,both=True)
    half=74 if large else 66
    d.box((left+right)/2-half,279,2*half,25,PEACH,"none")
    d.text((left+right)/2,297,"SD clock held",17,600,WARM)
    for i,(column,upper,name) in enumerate(((2,512,"DMA"),(1,64,"RX"))):
        base=361+84*i
        d.text(13,base-34,name+" FIFO",18,600,DARK,"start")
        d.text(13,base-10,"(bytes)",17,400,SECOND,"start")
        d.line(162,base,973,base,TICK,1.3)
        d.line(162,base-51,973,base-51,TICK,1.15,"5 5")
        d.line(162,base-51,162,base,TICK,1.5)
        d.text(150,base-45,upper,16.5,400,DARK,"end")
        d.text(150,base+6,0,16.5,400,DARK,"end")
        # Retain every transition. Encode differences of the rounded coordinates,
        # resetting the absolute position every 32 steps to limit renderer drift.
        from decimal import Decimal as D
        x,y=D(162),D(base)
        part=[f"M{x} {y}"]
        old=0
        for t in samples:
            if t[column]!=old:
                old=t[column]
                xx,yy=D(num(at(t[0]))),D(num(base-old*51/upper))
                if len(part)%32:
                    part.append(f"h{num(xx-x)}v{num(yy-y)}")
                else:
                    part.append(f"H{xx}V{yy}")
                x,y=xx,yy
        part.append("H973")
        d.path("".join(part),TEAL if not i else DARK,2.6)
    for us in range(0,141,20):
        tick(d,at(start+us*75),445,us,17)
    d.text(565,507,"Time since first DMA write request (µs)",19,500,DARK)
    d.end()
    return d.svg()


def datapath(*, large=False):
    d=Fig("datapath",1000,386,"Partial rows and request counts",
          "An aligned UP matrix splits a row 128 bytes into a 504-byte record. "
          "A larger slot reduces system calls without changing the device-request floor.")
    d.begin("carry")
    panel(d,12,26,"(a)  Carrying a split Q4 row")
    d.text(12,68,"UP projection · 504 B per row",18,450,SECOND,"start")
    d.text(427,68,"512 KiB",17,600,RUST)
    d.box(14,90,413,51,ICE)
    d.box(321,90,106,51,GOLD)
    d.line(427,77,427,150,RUST,2,"5 3")
    d.text(165,122,"1,040 full rows",19,550)
    d.text(374,122,"128 B",18,550)
    d.text(16,173,"Slot 0",18,550,INK,"start")
    d.path("M374 142 V183 H151 V221",RUST,2.2,end=True)
    d.text(256,172,"copy once",17,500,RUST)
    d.block(14,222,84,51,"···",GRAY)
    d.block(98,222,106,51,"128 B",GOLD,size=18,bold=True)
    d.block(204,222,146,51,"376 B",SKY,size=18,bold=True)
    d.block(350,222,126,51,"next rows",ICE,size=17.5)
    d.line(204,204,204,281,BLUE,2,"5 4")
    d.text(216,213,"aligned read",17,500,BLUE,"start")
    d.text(16,307,"Slot 1",18,550,INK,"start")
    d.brace(98,350,281,"Complete row",INK,size=17.5)
    d.text(14,360,"128 B + 376 B = 504 B",19,550,INK,"start")
    d.text(475,360,"Schematic",16.5,400,SECOND,"end",italic=True)
    d.end()
    d.begin("bounds")
    panel(d,518,26,"(b)  One decode step")
    buf=[r for r in rows("20261230-sector/buffer.csv") if r["pos"]=="2"]
    grouped={}
    for r in buf:
        k=int(r["slot_bytes"])//1024
        z=int(r["calls"]),int(r["fixed_read_min_requests"])
        assert grouped.setdefault(k,z)==z
    assert list(grouped)==[64,128,256,512,1024] and {v[1] for v in grouped.values()}=={3258}
    y=axes(d,601,67,382,216,3740,[0,1000,2000,3000],"Count",74 if large else 66,tick_format=lambda v:f"{v:,}")
    d.line(601,y(3258),983,y(3258),WARM,2.6,"8 4")
    d.text(980,y(3258)-11,"3,258 device requests (min.)",17.5,550,WARM,"end")
    pts=[]
    for i,(k,(calls,_)) in enumerate(grouped.items()):
        x=620+84*i
        tick(d,x,283,f"{k:,}",17.5)
        pts.append((x,y(calls)))
        d.text(x+(11 if large else 6,30,12,3,3)[i],
               y(calls)+(66 if large else 49,-26,-14,-14,-14)[i],f"{calls:,}",17,550,TEAL)
    polyline(d,pts)
    for x,v in pts:
        d.circle(x,v,5.4,TEAL,PAPER,1)
    d.text(922,161,"File reads",18,550,TEAL)
    d.line(819,155,860,155,TEAL,2.9)
    d.circle(840,155,5.4,TEAL,PAPER,1)
    d.text(789,359,"Read slot (KiB)",19,500,DARK)
    d.end()
    return d.svg()


def media(*, large=False):
    d=Fig("media",1000,346,"SD throughput and CPU cost",
          "The raw SD ceiling and simulated data phases have different denominators from file reads. "
          "The second original read failed four row checks and is excluded.")
    active=rows("20261230-sd/read.csv")
    assert len(active)==5 and len([r for r in active if r["design"]=="stock"])==1
    sim=rows("20261230-sd/phy.csv")
    lo=next(float(r["simulated_mib_s"]) for r in sim if r["sectors"]=="128" and r["direction"]=="read")
    hi=next(float(r["simulated_mib_s"]) for r in sim if r["sectors"]=="128" and r["direction"]=="write")
    d.begin("measured")
    panel(d,11,25,"(a)  Read bandwidth")
    y=axes(d,69,59,409,219,10,[0,2,4,6,8,10],"Payload (MiB/s)",49)
    d.line(69,y(9375000/2**20),478,y(9375000/2**20),WARM,2.1,"7 4")
    d.text(477,y(9375000/2**20)-10,"Raw link (8.94)",17,550,WARM,"end")
    d.line(69,y(lo),280,y(lo),SECOND,1.9,"3 4")
    d.text(81 if large else 71,y(lo)+(35 if large else 22),f"RTL read ({lo:.2f})",17,500,SECOND,"start")
    d.end()
    d.begin("cost")
    panel(d,523,25,"(b)  CPU time in read calls")
    at=axes(d,592,59,391,219,4,[0,1,2,3,4],"CPU time (s)",46)
    for i,(left,a,key_name) in enumerate([(144,y,"payload_mib_s"),(666,at,"cpu_s")]):
        for j,(mode,label) in enumerate([("stock","Whole rows"),("aligned","Aligned"),("direct","Direct")]):
            x=left+j*128
            rr=[r for r in active if r["design"]==mode]
            for v in rr:
                val=float(v[key_name])
                sec=v["turn"]=="2"
                fill=d.hatch(DARK) if sec else TEAL
                bar(d,x+(20 if sec else -20),40,a(0),a(val),fill)
                d.text(x+(24 if sec else -24),a(val)-9,f"{val:.2f}",16.5,500,DARK)
            if len(rr)==1:
                d.text(x+21,a(0)-16,"×",25,650,WARM)
            tick(d,x,278,label,17.5)
    key(d,137,337,TEAL,"Forward order",17.5)
    key(d,366,337,d.hatch(DARK),"Reverse order",17.5)
    d.text(596,337,"×",22,650,WARM)
    d.text(612,337,"4 invalid rows, run excluded",17.5,400,DARK,"start")
    d.end()
    assert 8.6<hi<lo<8.95
    return d.svg()


def kernel():
    cases=[("rv32","4 scalar calls","single_four"),("portable/rv32","4-way C","together_four"),
           ("packed","Two passes","together_four"),("separate","Helper call","together_four"),
           ("rv32","4-way RV32","together_four")]
    data=[next(r for r in rows("onepass/"+path+"/counts.csv") if r["kernel"]==kind and r["groups"]=="76")
          for path,name,kind in cases]
    d=Fig("kernel",1000,326,"Dynamic instructions and stack stores on RV32",
          "A 4864-column row and four inputs. Stack stores use sp as the base register. "
          "Counts are taken from instruction traces, excluding quantization and file reads.")
    for k,(metric,title,x,maximum,step) in enumerate([
        ("instructions","(a)  Instructions",155,90000,30000),
        ("sp_stores","(b)  Stack stores",626,3600,1200)]):
        d.begin("op"+str(k))
        panel(d,x,26,title)
        w=288
        for v in range(0,maximum+1,step):
            u=x+w*v/maximum
            d.line(u,48,u,278,TICK if not v else GUIDE,1.4)
            tick(d,u,278,f"{v:,}",17)
        d.line(x,278,x+w,278,TICK,1.4)
        for j,((_,name,_),rr) in enumerate(zip(cases,data,strict=True)):
            v=int(rr[metric])
            y=72+46*j
            if not k:
                d.text(137,y+6,name,18,550 if j==4 else 400,DARK,"end")
            length=w*v/maximum
            shade=TEAL if j==4 else (DARK if not j else d.hatch(LIGHT,fg=PAPER))
            d.box(x,y-12,length,24,shade,"none")
            d.text(x+length+10,y+6,f"{v:,}",18,550 if j in (0,4) else 400,
                   TEAL if j==4 else DARK,"start")
        d.end()
    return d.svg()


def board(*, large=False):
    from evidence import traces
    samples=traces()
    d=Fig("board",1000,392,"Prefill latency by implementation on the A7",
          "Same 64-token prompt. The left plot shows all complete runs. The right plot "
          "shows each layer in the first run with the eight B6 batches added for each layer.")
    groups=[("A","B6",DARK),("B","Token-major",WARM),("C","Scalar","#5d6692"),("E","Interleaved",TEAL)]
    d.begin("first-token")
    panel(d,8,24,"(a)  Time to first token")
    left=99 if large else 91
    y=axes(d,left,66,477-left,232,6400,[0,1500,3000,4500,6000],"TTFT (s)",
           74 if large else 63,tick_format=lambda v:f"{v:,}")
    d.end()
    d.begin("layer-times")
    panel(d,522,24,"(b)  Per-layer cost · first runs")
    at=lambda v:298-(v-100)*232/163
    for n in [100,150,200,250]:
        d.line(597,at(n),932,at(n),GUIDE,1.25)
        d.line(591,at(n),597,at(n),TICK,1.5)
        d.text(586,at(n)+6,n,17,400,DARK,"end")
    d.path("M597 66 V298 H932",TICK,1.5)
    d.text(530,182,"Prefill time (s)",19,500,DARK,angle=-90)
    layer=lambda i:600+(i-1)*14.25
    for i in (1,4,8,12,16,20,24):
        tick(d,layer(i),298,i)
    d.text(769,376,"Decoder layer",19,500,DARK)
    d.end()
    for i,(letter,label,col) in enumerate(groups):
        d.begin("variant-"+letter.lower())
        runs=[s for s in samples if s["run"].endswith("-"+letter)]
        x=146+i*94 if large else 138+i*96
        assert len(runs) in (1,2)
        for j,run in enumerate(runs):
            v=float(run["first_s"])
            bx=x if len(runs)==1 else x-18+36*j
            bar(d,bx,53 if len(runs)==1 else 36,y(0),y(v),col if not j else d.hatch(col))
        tick(d,x,298,letter)
        d.text(x,350,label,16.5,500,col)
        first=runs[0]
        pts=[(layer(j+1),at(v)) for j,v in enumerate(first["series"])]
        polyline(d,pts,col,2.4,[None,"9 3","4 3",None][i])
        for j,(px,py) in enumerate(pts):
            if j%4==0 or j==23:
                if i%2:
                    d.box(px-3.4,py-3.4,6.8,6.8,col,"none")
                else:
                    d.circle(px,py,3.7,col)
        end=[at(161),at(238),at(140),at(120)][i]
        d.line(934,pts[-1][1],955,end,col,1.6)
        d.text(970,end+6,letter,20,650,col)
        d.end()
    if len(samples)>4:
        key(d,260,25,DARK,"Run 1",17)
        key(d,369,25,d.hatch(DARK),"Run 2",17)
    return d.svg()


def endpoint():
    from evidence import endpoints
    base,final,source,target=endpoints()
    d=Fig("endpoint",1000,370,"Matched end-to-end comparison",
          "Same input and output IDs. Each bar is relative to the corresponding baseline. "
          "Lower values mean less latency, fewer reads or a smaller resident set.")
    d.begin("key")
    key(d,16,29,DARK,source)
    key(d,360,29,TEAL,target)
    d.text(984,29,"Lower is better",18,450,SECOND,"end",italic=True)
    d.end()
    d.begin("baseline")
    scale=5.6
    left=231
    limit=125
    for u in range(0,limit+1,25):
        x=left+scale*u
        d.line(x,51,x,298,TICK if u==0 else GUIDE,1.3)
        tick(d,x,298,str(u)+"%",17)
    d.line(left,298,left+scale*limit,298,TICK,1.5)
    d.text(582,359,"Normalized to "+source,19,500,DARK)
    for i,(metric,label) in enumerate([("first_s","Time to first token"),("total_s","Request latency"),
            ("decode_s","One decode step"),("mmc_mib","Device reads"),("peak_rss_mib","Peak RSS")]):
        y=76+i*49
        d.text(211,y+6,label,19,400,DARK,"end")
        share=100*float(final[metric])/float(base[metric])
        assert 0<share<=limit
        d.box(left,y-17,100*scale,13,DARK,"none")
        d.box(left,y+1,share*scale,13,TEAL,"none")
        d.text(left+share*scale+9,y+15,f"{share:.1f}%",17,550,TEAL,"start")
    d.end()
    return d.svg()


def phase_comparison(base, final, phases, baseline="B0", optimized="OnePass", *, large=False):
    """Separate the two output steps; keep real batch widths on both axes."""
    from decimal import Decimal as D
    d=Fig("integrated",1000,260,"Request latency and device reads on the same 64-token prompt",
          "A thin divider marks each prefill batch. The last segment covers one more generated token.")
    d.begin("legend")
    key(d,147,22,DARK,"Through first token")
    key(d,384,22,TEAL,"After first token")
    d.box(610,8,28,14,DARK,"none")
    d.line(624,8,624,22,PAPER,2)
    d.text(647,22,"Prefill batch boundary",18,400,DARK,"start")
    d.end()
    for j,title in enumerate(("(a)  Request time (s)","(b)  Device reads (MiB)")):
        d.begin("time" if j==0 else "reads")
        offset=j*506
        panel(d,offset+9,64,title)
        cols=("total_s","first_s","init_and_profile_s","elapsed_s") if not j else (
              "mmc_sectors","first_sectors","init_sectors","mmc_sectors")
        total,first,start,step=cols
        unit=2048 if j else 1
        peak=max(float(r[total])/unit for r in (base,final))
        magnitude=10**math.floor(math.log10(peak/4))
        interval=next(u*magnitude for u in (1,1.25,1.5,2,2.5,3,4,5,6,8,10) if u*magnitude>=peak/5)
        count=math.ceil(peak/interval)
        limit=count*interval
        left=offset+(106 if large else 93)
        at=lambda x:left+(312 if large else 325)*float(x)/limit
        for i in range(count+1):
            x=at(i*interval)
            d.line(x,82,x,210,TICK if i==0 else GUIDE,1.3)
            tick(d,x,210,f"{i*interval:,.0f}",17)
        d.line(left,210,at(limit),210,TICK,1.4)
        for y,r,name in ((113,base,baseline),(174,final,optimized)):
            subset=[p for p in phases if p["run"]==r["run"]]
            pre=[p for p in subset if p["phase"]=="prefill"]
            assert len(pre)+1==len(subset) and sum(int(p["inputs"]) for p in pre)==64
            assert subset[-1]["phase"]=="decode" and subset[-1]["inputs"]=="1"
            value=D(r[total])/unit
            cut=D(r[first])/unit
            assert 0<cut<value
            d.text(left-12,y+6,name,18,550,DARK,"end")
            d.box(left,y-14,at(cut)-left,28,DARK,"none")
            d.box(at(cut),y-14,at(value)-at(cut),28,TEAL,"none")
            d.line(at(cut),y-14,at(cut),y+14,PAPER,1.8)
            d.text(at(value)+8,y+6,f"{value:,.1f}",17,550,DARK,"start")
            pos=D(r[start])/unit
            for p in pre:
                pos+=D(p[step])/unit
                if p!=pre[-1]:
                    assert 0<pos<cut
                    d.line(at(pos),y-14,at(pos),y+14,PAPER,1.35)
            assert pos==cut
        d.end()
    return d.svg()


def integrated(*, large=False):
    from samples import endpoints,data
    base,final=endpoints()
    assert base and final
    return phase_comparison(base,final,data("final","phases.csv"),large=large)
