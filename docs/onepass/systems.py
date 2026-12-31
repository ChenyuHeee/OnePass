"""System, layout and timing diagrams. Drawn directly in SVG, without bitmap assets."""
import json
from vector import (
    Fig, RES, INK, SECOND, LINE, PALE, GRID, PAPER, GRAY, ICE, BLUE, SKY, MINT,
    GREEN, LEAF, SAND, GOLD, RUST, PEACH,
)

CARD = RES / "20261230-sd"


def slot(d,x,y,n,fill,active):
    d.box(x,y,86,39,fill,LINE,1.4)
    d.text(x+21,y+26,n,18,600)
    for i in range(4):
        d.box(x+37+10*i,y+9,10,21,active if i in (1,2) else PAPER,LINE,1)


def medium(d, x, y, width, height, title, sub):
    # The clipped corner is the contact side of a microSD card.
    u = x+width
    d.path(f"M{x} {y} H{u-22} L{u} {y+22} V{y+height} H{x}Z", INK,1.9,GRAY)
    for i in range(8):
        d.box(x+9+i*(width-31)/8,y+7,(width-42)/8,16 if i not in (2,5) else 20,GOLD,LINE,1)
    d.text(x+width/2,y+height*.59,title,20,650)
    d.text(x+width/2,y+height*.84,sub,17)


def system():
    d=Fig("system",1000,570,"Layer-wise streaming inference on a single RV32 core",
          "Two read buffers and a resident prefix feed a checked row stream. The CPU executes "
          "24 decoder layers, commits each layer’s KV and feeds the next token back to the model.")
    d.begin("legend")
    for x,col,style,label in [(13,BLUE,None,"Weights"),(198,INK,None,"Activations"),
                              (411,GREEN,None,"KV cache"),(591,RUST,"7 5","Recovery")]:
        d.arrow(x,19,x+45,19,col,2.6,style)
        d.text(x+55,25,label,18,500,INK,"start")
    d.text(984,25,"Single-core RV32",18,500,SECOND,"end")
    d.end()
    d.begin("io")
    d.box(199,53,419,155,SAND)
    d.badge(222,75,1)
    d.text(245,82,"I/O thread",20,650,INK,"start")
    d.text(603,82,"2 × 512 KiB",17,500,SECOND,"end")
    medium(d,14,78,125,109,"microSD","Q4 model")
    d.arrow(140,136,218,136,BLUE,2.6)
    d.text(170,123,"read",17,500,BLUE)
    d.block(219,101,115,76,["Weight","prefetch"],PAPER,size=18)
    d.path("M335 139 H367 V117 H405",BLUE,2.5,end=True)
    d.path("M367 139 V174 H405",BLUE,2.5,end=True)
    d.circle(367,139,3.6,BLUE)
    d.box(406,98,190,39,PAPER,LINE,1.4)
    slot(d,406,98,0,ICE,SKY)
    slot(d,510,98,1,PAPER,GRAY)
    d.text(501,123,"/",18,400,SECOND)
    d.block(406,155,190,38,"Resident prefix",MINT,size=18)
    d.path("M597 117 H645 V138 H680",BLUE,2.5,end=True)
    d.path("M597 174 H645 V138",BLUE,2.5)
    d.circle(645,138,3.6,BLUE)
    d.end()
    d.begin("verification")
    d.block(681,99,124,78,["Verify","row sums"],ICE,size=18,bold=True)
    d.badge(681,99,2)
    d.block(865,99,120,78,["Retry /","fallback"],PEACH,size=18)
    d.arrow(806,123,864,123,RUST,2,"6 4")
    d.arrow(864,153,806,153,RUST,2,"6 4")
    d.text(835,110,"error",16,500,RUST)
    d.end()
    d.begin("executor")
    d.box(14,257,972,177,ICE)
    d.badge(37,281,3)
    d.text(60,288,"Compute",20,650,INK,"start")
    d.path("M743 178 V229",BLUE,2.6)
    d.line(278,229,844,229,BLUE,2.6)
    d.text(262,235,"Verified weights",18,600,BLUE,"end")
    for x in (278,559,689,844):
        d.circle(x,229,3.8,BLUE)
    d.circle(743,229,3.8,BLUE)
    # Three outlines indicate repetition of decoder layers, not concurrent workers.
    for t in (14,7,0):
        d.box(205+t,301-t,542,94,PAPER if not t else GRAY,LINE,1.4)
    for x in (278,559,689,844):
        d.arrow(x,229,x,321,BLUE,2.5)
    d.text(416,281,"Decoder layer × 24",20,600)
    d.text(40,355,"ID",19,550)
    d.arrow(57,348,90,348)
    d.block(91,322,81,52,"Embed",PAPER,size=19)
    d.arrow(173,348,222,348)
    d.block(223,322,110,52,"Q / K / V",SKY,size=19,bold=True)
    d.block(368,322,113,52,"Attention",MINT,size=18)
    d.block(516,322,86,52,"O",SKY,size=19,bold=True)
    d.block(637,322,92,52,"FFN",SKY,size=19,bold=True)
    d.block(790,322,108,52,"LM head",SKY,size=18,bold=True)
    for x,u in [(334,367),(482,515),(603,636),(730,789),(899,953)]:
        d.arrow(x,348,u,348)
    d.text(938,330,"argmax",16,500)
    d.text(968,355,"ID",19,550)
    d.path("M965 366 V419 H40 V366",INK,1.9,end=True)
    d.box(578,405,134,26,ICE,"none")
    d.text(645,425,"Next token",18,500)
    d.end()
    d.begin("arena")
    d.box(14,468,972,89,MINT)
    d.badge(37,493,4)
    d.text(61,500,"Shared arena",20,650,INK,"start")
    d.text(61,531,"72 MiB limit",18,400,INK,"start")
    d.block(210,487,178,50,"Weight prefix",PAPER,size=18)
    d.block(388,487,101,50,"FP32 KV",LEAF,size=18)
    d.text(520,519,"× 24",19,600)
    d.block(570,487,150,50,"Scratch",PAPER,size=18)
    d.block(797,487,171,50,"LM head cache",PAPER,size=18)
    d.arrow(721,512,796,512,SECOND,2,"5 4")
    d.text(759,500,"reuse",16,500,SECOND)
    d.path("M405 375 V486",PAPER,7)
    d.path("M445 375 V486",PAPER,7)
    d.arrow(405,375,405,486,GREEN,2.6)
    d.arrow(445,486,445,375,GREEN,2.6)
    d.text(390,457,"commit",17,500,GREEN,"end")
    d.text(460,457,"history",17,500,GREEN,"start")
    d.end()
    return d.svg()


def hardware(*, large=False):
    design=json.loads((CARD/"raw/design.txt").read_text())["design"]
    assert (design["bank_bits"],design["ddr_row_bytes"],design["ddr_banks"],
            design["cache_bytes"],design["dtlb"],design["period"])==([13,11],2048,8,8192,4,4)
    pin=design["pins"]
    d=Fig("hardware",1000,470,"Nexys A7-100T compute and memory paths",
          "The SD controller and CPU both access LiteDRAM. Physical address bits 13 through 11 "
          "select one of eight banks in the external DDR2 chip.")
    d.begin("soc")
    d.box(222,27,545,249,GRAY,LINE,1.6,"7 4")
    d.box(239,13,181,26,PAPER,"none")
    d.text(247,33,"Artix-7  ·  75 MHz",21,650,INK,"start")
    d.box(243,56,313,92,ICE)
    d.text(256,82,"VexRiscv  ·  RV32IMA",19,600,INK,"start")
    boundary=397 if large else 370
    d.block(255,96,boundary-255,39,"4-entry DTLB",PAPER,size=16.5)
    d.block(boundary+12,96,532-boundary,39,"L1D  ·  8 KiB",PAPER,size=18)
    d.block(634,56,111,196,["LiteDRAM","memory","controller"],SAND,size=19,bold=True)
    d.arrow(557,107,633,107,INK,2.2,both=True)
    d.text(595,94,"64-bit",16,500)
    d.box(243,173,313,79,MINT)
    d.text(255,202,"LiteSDCard",19,650,INK,"start")
    d.text(255,231,"4-bit PHY",17,400,INK,"start")
    d.arrow(373,212,435,212,GREEN,2.4,both=True)
    d.block(436,187,107,51,"DMA",PAPER,size=19,bold=True)
    d.arrow(557,212,633,212,GREEN,2.4,both=True)
    d.text(595,199,"32-bit",16,500,GREEN)
    d.text(595,237,"WB",16,500,GREEN)
    d.end()
    d.begin("card-pins")
    medium(d,13,135,113,120,"microSD","exFAT")
    d.text(10,52,"SD pins",19,650,INK,"start")
    for i,key in enumerate(("clk","cmd","cd","rst")):
        x=10+103*(i%2)
        y=83+26*(i//2)
        d.text(x,y,key.upper(),17,400,INK,"start")
        d.text(x+54,y,pin[key],17,550,GREEN,"start")
    for i in range(4):
        y=179+23*i
        d.line(127,y,242,y,GREEN,2)
        d.box(147,y-10,67,21,PAPER,"none")
        d.text(164,y+6,"D"+str(i),16.5,400,INK)
        d.text(199,y+6,pin[f"data[{i}]"],16.5,550,GREEN)
    d.end()
    d.begin("ddr-chip")
    d.arrow(746,155,821,155,INK,2.2,both=True)
    d.text(793,141,"×16",17,550)
    d.box(822,26,165,250,SAND)
    d.text(904,56,"DDR2",21,650)
    d.text(904,81,"128 MiB",18)
    for i in range(8):
        x,y=836+70*(i%2),96+35*(i//2)
        d.block(x,y,66,31,"B"+str(i),LEAF if i in (2,3) else PAPER,size=17,sw=1.2)
    d.text(904,260,"8 banks",18,500)
    d.end()
    d.begin("address")
    d.line(10,301,988,301,PALE,1.3)
    d.text(13,333,"DDR2 byte address",20,650,INK,"start")
    d.text(986,333,"8,192 rows per bank    ·    1,024 × 16 bits per row",18,400,SECOND,"end")
    for x,w,num,label,fc in [(14,424,"26–14","Row",GRAY),(438,104,"13–12","Bank",MINT),
                             (542,50,"11","b₀",LEAF),(592,342,"10–1","Column",GRAY),(934,52,"0","B",PAPER)]:
        d.text(x+w/2,365,num,17,500,SECOND)
        d.block(x,375,w,44,label,fc,size=19,bold=True)
    d.brace(544,985,427,"Page offset (4 KiB)",GREEN,size=18)
    d.text(14,456,"Bank 01x → B2 or B3, selected by bit 11",17,400,SECOND,"start")
    d.end()
    return d.svg()


def passes():
    d=Fig("passes",1000,407,"Loop order for a 64-token prompt",
          "B0 completes all 24 layers for each of 16 microbatches. The layer-major schedule "
          "visits each matrix once, reusing a tile for all input tokens. Both score just the last hidden state.")
    d.begin("baseline")
    for i,(name,label) in enumerate([("Batch-major · B0","4 tokens / batch"),("Layer-major","64 tokens / pass")]):
        x=14+506*i
        d.text(x,26,"("+chr(97+i)+")  "+name,21,650,INK,"start")
        d.text(x+463,26,label,17,400,SECOND,"end")
        d.text(x+47,71,"Pos.",17,550,SECOND,"end")
        for j in range(6):
            d.text(x+88+j*56,71,["L1","L2","L3","···","L23","L24"][j],17,500)
        d.text(x+431,71,"Head",17,550)
        if not i:
            for j,ids in enumerate(("1–4","5–8","9–12","···","57–60","61–64")):
                y=87+j*37
                d.text(x+46,y+20,ids,16,450,SECOND,"end")
                if j==3:
                    for s in range(6):
                        d.text(x+88+s*56,y+21,"⋮",21,500)
                    continue
                for k in range(6):
                    d.box(x+62+k*56,y,52,28,SKY if k==1 else ICE,LINE,1.25)
                d.arrow(x+74,y+14,x+381,y+14,INK,1.9)
            d.brace(x+61,x+392,314,"16 decoder sweeps",BLUE)
        else:
            for j in range(6):
                d.text(x+47,108+j*37,["1–4","5–8","9–12","···","57–60","61–64"][j],16,450,SECOND,"end")
                h=213
                a=x+62+j*56
                d.box(a,87,52,h,LEAF if j==1 else MINT,LINE,1.25)
                for k in (1,2,3,4,5):
                    d.line(a,85+37*k,a+52,85+37*k,"#8bafa5",1.1,"4 3")
                d.arrow(a+26,98,a+26,290,GREEN,2.5)
            d.brace(x+61,x+392,314,"1 decoder sweep",GREEN)
        d.arrow(x+396,286,x+410,286)
        d.block(x+412,272,44,28,"×1",SAND,size=17)
        d.end()
        if not i:
            d.begin("single-pass")
    d.line(498,8,498,350,PALE,1.3)
    d.begin("decode")
    d.line(15,367,985,367,PALE,1.3)
    d.text(23,394,"Decode",18,650,INK,"start")
    for i,item in enumerate(("Previous ID","24 decoder layers","LM head","Next ID")):
        x=(207,481,727,937)[i]
        d.text(x,394,item,18,500)
    for x,u in ((281,385),(582,666),(795,885)):
        d.arrow(x,388,u,388,INK,1.9)
    d.end()
    return d.svg()


def lanes():
    d=Fig("lanes",1000,389,"Token-major and interleaved activation layouts",
          "Four lanes access the same group. A token-major stride of 10640 bytes becomes "
          "140 bytes when the four lanes are stored together. The arithmetic stays the same.")
    d.begin("token-major")
    labels=("t0","t1","t2","t3")
    d.text(13,25,"(a)  Token-major",20,650,INK,"start")
    d.text(985,25,"76 groups × 140 B per input",18,400,SECOND,"end")
    for i in range(4):
        x=14+244*i
        d.text(x+111,62,"Token "+str(i),18,500)
        for j,g in enumerate(("g0","g1","g2","···","g75")):
            d.block(x+45*j,74,45,37,g,PEACH if j==1 else GRAY,size=17.5,sw=1.25)
        a=x+67.5
        d.line(a,112,a,149,RUST,1.6)
        if i<3:
            d.arrow(a+1,135,a+243,135,RUST,1.8,both=True)
            d.text(a+122,165,"10,640 B",18,550,RUST)
    d.end()
    d.line(13,189,987,189,PALE,1.5)
    d.begin("group-major")
    d.text(13,221,"(b)  Group-major",20,650,INK,"start")
    d.text(985,221,"4 lanes × 140 B per group",18,400,SECOND,"end")
    for i,g in enumerate(["Group 0","Group 1","Group 2","Group 75"]):
        x=(14,258,502,762)[i]
        d.text(x+111,258,g,18,600 if i==1 else 500,GREEN if i==1 else INK)
        for j,t in enumerate(labels):
            d.block(x+56*j,270,56,38,t,LEAF if i==1 else GRAY,size=17.5,sw=1.25)
        if i==2:
            d.text(744,296,"···",20,600)
    d.line(370,309,370,337,GREEN,1.7)
    d.line(426,309,426,337,GREEN,1.7)
    d.arrow(371,326,425,326,GREEN,1.8,both=True)
    d.text(398,357,"140 B",18,600,GREEN)
    d.text(14,358,"4 inputs",18,500,GREEN,"start")
    d.path("M106 352 H222 L280 310",GREEN,1.7,end=True)
    d.text(984,357,"560 B total · at most two 4 KiB pages",18,500,SECOND,"end")
    d.end()
    return d.svg()


def twin():
    d=Fig("twin",1000,351,"Packed multiplication and two-row reuse",
          "Weight indices zero and four are separated by 16 bits in a packed weight word. "
          "The same activation word is used once per row, for each of four input lanes.")
    d.begin("bit-pairs")
    d.text(12,27,"(a)  Packing one pair",20,650,INK,"start")
    d.text(16,67,"Q4 weights",18,550,INK,"start")
    d.text(454,67,"LSB first",17,400,SECOND,"end")
    for i in range(8):
        d.block(16+55*i,81,55,41,"w"+str(i),GOLD if i in (0,4) else GRAY,size=18,sw=1.35)
    d.path("M43 123 V155 H68 V187",RUST,2,end=True)
    d.path("M263 123 V187",RUST,2,end=True)
    d.text(144,159,"bitwise AND",17,500,SECOND)
    d.text(430,159,"0x000F000F",18,500,INK,"end")
    for i,(name,p,q,fc) in enumerate([("W","w0","w4",GOLD),("X","x4","x0",SKY)]):
        y=188+49*i
        d.text(16,y+25,name,19,600,INK,"start",italic=True)
        for j in (0,1):
            x=44+j*195
            w=49 if i==0 else 98
            d.block(x,y,w,37,(p,q)[j],fc,size=17.5,sw=1.4)
            d.block(x+w,y,195-w,37,"0",PAPER,size=17,sw=1.4)
    d.text(15,317,"(W × X) [31:16] = w0 × x0 + w4 × x4",19,550,INK,"start")
    d.end()
    d.line(484,7,484,333,PALE,1.4)
    d.begin("reuse")
    d.text(508,27,"(b)  Two rows × four inputs",20,650,INK,"start")
    d.text(794,66,"Shared activation words",18,500,BLUE)
    for i in range(4):
        x=640+102*i
        d.block(x-35,81,70,41,"X"+str(i),SKY,size=18.5,bold=True)
        d.arrow(x,123,x,160,BLUE,2.3)
        d.arrow(x,200,x,239,BLUE,2.3)
    for i in range(2):
        y=181+79*i
        d.block(507,y-20,66,40,"W"+str(i),GOLD,size=18.5,bold=True)
        for j in range(4):
            x=640+102*j
            d.arrow(x-(66 if j==0 else 69),y,x-34,y,INK,1.8)
            d.block(x-33,y-19,66,38,"s"+str(i)+str(j),MINT,size=18.5)
    d.text(745,317,"8 register accumulators",19,550,GREEN)
    d.end()
    return d.svg()


def kv():
    d=Fig("kv",1000,410,"KV placement in the row-aligned attention variant",
          "Historical records grow downward in address. A pair fits in one aligned 2048-byte region. "
          "The two KV heads each serve seven query heads. The Linux page remains four KiB.")
    d.begin("history")
    d.text(13,27,"(a)  Committed history · layer 24",20,650,INK,"start")
    d.text(982,27,"Increasing address",17,500,SECOND,"end")
    d.arrow(650,20,818,20,SECOND,1.5)
    d.block(15,70,343,47,"Resident weight rows",SAND,size=19)
    d.block(358,70,96,47,"···",GRAY,size=19)
    for j in range(4):
        d.block(454+j*132,70,132,47,"KV ["+str(3-j)+"]",LEAF if j>1 else MINT,size=18,bold=True)
    d.brace(455,981,62,"One 4 KiB page",GREEN,False,17)
    d.text(518,144,"2 KiB",17,500,SECOND)
    d.text(849,146,"2 KiB",17,600,GREEN)
    d.arrow(365,138,180,138,RUST,2)
    d.text(377,144,"append",17,500,RUST,"start")
    d.path("M718 118 L483 184",GREEN,1.55,dash="6 4")
    d.path("M982 118 V184",GREEN,1.55,dash="6 4")
    d.end()
    d.begin("record")
    d.text(13,208,"(b)  Two records per DDR2 row",20,650,INK,"start")
    for t in range(2):
        x=484+249*t
        d.block(x,185,249,35,"Token "+str(1-t)+" · 1 KiB",MINT,size=17.5)
        for i,label in enumerate(("K0","K1","V0","V1")):
            d.block(x+i*62.25,220,62.25,36,label,SKY if i%2==0 else SAND,size=18)
    d.text(14,248,"FP32 · 64 values per head · 256 B",18,400,SECOND,"start")
    for j in range(2):
        x=484+249*j
        d.text(x+124.5,285,f"K{j}, V{j}",17,500,BLUE if not j else RUST)
        d.block(x,299,249,40,"KV head "+str(j),SKY if not j else SAND,size=18,bold=True)
        for i in range(7):
            d.block(x+i*(249/7),339,249/7,37,str(i+7*j),PAPER,size=16.5,sw=1.1)
    d.text(13,318,"(c)  Grouped-query attention",20,650,INK,"start")
    d.text(13,364,"14 query heads · 7 per KV head",18,400,SECOND,"start")
    d.end()
    return d.svg()


def handoff(*, large=False):
    from vector import rows
    data=next(r for r in rows("onepass/examples.csv") if (r["prompt"],r["outputs"])==("512","17"))
    work,head=512*34964/2**20,int(data["head_bytes"])/2**20
    body=64-head
    assert int(data["head_bytes"])==19*524160 and int(data["arena"])==int((body+work)*2**20)
    d=Fig("handoff",1000,345,"Reusing the prefill workspace after layer 24",
          "A 512-token prompt leaves the first 54.50 MiB of the arena in place. "
          "The retired workspace then holds 19 output tiles and one decode workspace.")
    x0=131
    scale=11.8
    addr=lambda n:x0+scale*n
    d.begin("memory")
    d.text(12,27,"512-token prompt",20,650,INK,"start")
    for x,label,fill in [(251,"Weights",SKY),(405,"FP32 KV",LEAF),(558,"Scratch",GRAY),(719,"LM head cache",GOLD)]:
        d.box(x,11,24,17,fill,LINE,1.2)
        d.text(x+33,26,label,18,450,INK,"start")
    for i,y in enumerate((86,229)):
        d.text(12,y+34,("Prefill","Decode")[i],20,600,INK,"start")
        for j in range(24):
            u=addr(j*body/24)
            w=scale*body/24
            d.box(u,y,w-0.5*scale,54,SKY,LINE,1.1)
            d.box(u+w-0.5*scale,y,0.5*scale,54,LEAF,LINE,1.1)
        d.box(addr(body),y,scale*(72-body),54,PAPER,LINE,1.1)
    d.brace(x0,addr(body),77,"24 layer slabs",SECOND,False)
    d.block(addr(body),86,work*scale,54,f"{work:.2f} MiB",GRAY,size=18,sw=1.2)
    d.block(addr(body),229,head*scale,54,"19 tiles",GOLD,size=17.5,sw=1.2)
    d.box(addr(64),229,scale*34964/2**20,54,GRAY,LINE,1)
    for t in (body,64):
        d.line(addr(t),140,addr(t),229,RUST,1.6,"5 4")
    d.text((addr(body)+x0)/2,178,"Unchanged layer slabs",20,550,INK)
    d.text((addr(body)+x0)/2,208,"Copy the last hidden state (3,584 B)",18,400,SECOND)
    d.text(addr((body+64)/2),172,f"{head:.2f} MiB",17.5,550,RUST)
    d.arrow(addr((body+64)/2),185,addr((body+64)/2),218,RUST)
    d.text(addr(68),262,"Slack",17,450,SECOND)
    d.text(addr(68),177 if large else 182,"34.1 KiB",16.5,500,SECOND)
    d.text(addr(68),202,"scratch",16,400,SECOND)
    d.arrow(addr(67),208,addr(64)+1,228,SECOND,1.5)
    d.end()
    d.begin("scale")
    for a,label,at in [(0,"0","start"),(body,f"{body:.2f}","middle"),(64,"64","middle"),(72,"72","end")]:
        d.line(addr(a),283,addr(a),294,LINE,1.5)
        d.text(addr(a),316,label,17,450,INK,at)
    d.text(450,319,"Arena offset (MiB)",18.5,500,SECOND)
    d.end()
    return d.svg()
