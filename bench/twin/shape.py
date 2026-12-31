"""Audit the two assembly loops, bound the live page set and count genuine and repeated row pairs."""
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"sector"))
import estimate
from replay import check, account
from bounds import as_csv
g=estimate.g


def span(rows,stride,group=32):
    """Exact page set for the accessed bytes of each row, for every aligned first offset."""
    check(rows>0 and 0<group<=4096 and 0<stride,"shape")
    maximum,witness=0,None
    for base in range(0,4096,4):
        pages=set()
        for r in range(rows):
            first=base+r*stride
            pages.update((first//4096,(first+group-1)//4096))
        if len(pages)>maximum:
            maximum,witness=len(pages),base
    return maximum,witness


def pages():
    # 4x128 bytes, 12 bytes of metadata between adjacent lanes of one group.
    inputs,x=span(4,140,128)
    out=[]
    for width in (896,4864):
        for n in (1,2,3):
            stride=width//64*36
            w,where=span(n,stride)
            out.append(dict(width=width,rows=n,weight_span=(n-1)*stride+32,weight_pages=w,
                        x_span=3*140+128,x_pages=inputs,max_total=w+inputs,
                        x_offset=x,w_first_data_offset=where))
    check([p["max_total"] for p in out]==[4,4,4,4,4,5],"page envelope")
    return out


def group(path,twin):
    items=re.findall(r"^\s*([a-f0-9]+):\s+([0-9a-f]{8})\s+(\w+)\s+(\S+)",path.read_text(),re.M)
    begin=next(i for i,(_,_,op,arg) in enumerate(items) if arg.endswith(",4(a0)") and op in ("lbu","lw"))
    end=next(i for i,(_,_,op,_) in enumerate(items) if op=="bnez")
    body=items[begin:end+1]
    check([int(pc,16) for pc,*_ in body]==list(range(int(body[0][0],16),int(body[0][0],16)+len(body)*4,4))
          and body[-1][3]==("a3," if twin else "a2,")+body[0][0],"loop extent")
    loads=[]
    stores=[]
    for _,_,op,arg in body:
        check(op in ("lw","lbu","sw","mul","srli","slli","and","add","or","addi","bnez") and
              all(clean not in arg for clean in ("sp","gp","tp")),"unexpected register or instruction")
        if op in ("lw","lbu","sw"):
            m=re.fullmatch(r"\w+,(\d+)\((a\d)\)",arg)
            check(m,"non-base memory operation")
            (stores if op=="sw" else loads).append((op,m[2],int(m[1])))
    wanted=[]
    for j in range(32):
        if twin:
            if not j%4:
                wanted.extend(("lw",r,4+j) for r in ("a0","a1"))
            wanted.extend(("lw","a2",t*140+j*4) for t in range(4))
        else:
            wanted.append(("lbu","a0",4+j))
            wanted.extend(("lw",r,4*j) for r in ("a1","a4","a5","a6"))
    dots=8 if twin else 4
    check(loads==wanted and stores==[("sw","a4" if twin else "a3",j*4) for j in range(dots)]
          and sum(op=="mul" for _,_,op,_ in body)==32*dots,"weight and activation trace")
    check(max(i for i,row in enumerate(body) if row[2] in ("lbu","lw"))<
          min(i for i,row in enumerate(body) if row[2]=="sw"),"written before consuming inputs")
    return dict(kernel="twin" if twin else "single",dots=dots,instructions=len(body),
                bytes=len(body)*4,loads=len(loads),x_loads=128,weight_loads=len(loads)-128,
                stores=len(stores),multiplies=dots*32)


def planned(p,loops):
    plan,steps=account(p,2)
    tiles=list(g.read_ranges(plan,steps[0]))
    out=[]
    for group_size in (14,76):
        counts=[]
        for t in g.tensors():
            if not t["layer"] or t["row_bytes"]!=group_size*36:
                continue
            a=t["file_offset"]
            parts=[n for x,n in tiles if a<=x<a+t["bytes"]]
            check(sum(parts)==t["bytes"] and all(n%t["row_bytes"]==0 for n in parts),"tile coverage")
            counts.extend(n//t["row_bytes"] for n in parts)
        batches=p//4
        rows=sum(counts)
        calls=sum(g.ceil(n,2) for n in counts)
        old=rows*group_size*batches
        new=calls*group_size*batches
        check(rows==24*(11776 if group_size==14 else 896),"rows")
        out.append(dict(prompt=p,scalar_tail=p%4,width=64*group_size,rows=rows,tiles=len(counts),
                        singleton_tiles=2*calls-rows,single_groups=old,twin_groups=new,
                        single_loads=old*loops[0]["loads"],twin_loads=new*loops[1]["loads"],
                        single_loop_instructions=old*loops[0]["instructions"],
                        twin_loop_instructions=new*loops[1]["instructions"]))
    check(sum(row["single_groups"] for row in out)==5591040*(p//4),"four-input group count")
    return out


def tables(directory):
    loops=[group(directory/"single.asm",False),group(directory/"twin.asm",True)]
    return {"pages.csv":as_csv(pages()),"loop.csv":as_csv(loops),
            "request-model.csv":as_csv([r for p in (64,241) for r in planned(p,loops)])}


if __name__=="__main__":
    folder=Path(sys.argv[1]) if len(sys.argv)==2 else HERE.parents[1]/"results/20261230-twin/raw/validation"
    for table in tables(folder).values():
        print(table,end="")
